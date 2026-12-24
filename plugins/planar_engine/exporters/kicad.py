"""Pure-Python KiCad 8/9/10 footprint (.kicad_mod) & board snippet (.kicad_pcb) generator + kicad-cli DRC check."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from ..models.geometry import PCBStackup, InterleavedPlanarTransformer, PlanarSpiralInductor
from ..physics.vias import (
    MIN_CORE_EDGE_CLEARANCE_M,
    ViaDesignError,
    audit_spiral_vias,
    audit_transformer_vias,
    effective_via_pad_m,
    min_via_pitch_m,
)


def _uid() -> str:
    return str(uuid.uuid4())


def _kicad_cu_layer_names(num_layers: int) -> List[str]:
    if num_layers == 1:
        return ["F.Cu"]
    if num_layers == 2:
        return ["F.Cu", "B.Cu"]
    return ["F.Cu"] + [f"In{i}.Cu" for i in range(1, num_layers - 1)] + ["B.Cu"]


def _kicad_board_layer_count(num_layers: int) -> int:
    """Copper layer count declared on an exported KiCad board.

    KiCad only accepts 1 or even copper layer counts (2, 4, ... 32), so odd multi-layer
    designs (>= 3, e.g. a 3-layer ["P", "SHIELD", "S"] shielded transformer) are padded with
    one unused inner copper layer to the next even count. The padding layer is inserted
    directly above B.Cu, so physical layer i keeps its KiCad name: layers 0..n-2 stay on
    F.Cu/In1..In(n-2) and the last physical layer stays on B.Cu.
    """
    n = max(int(num_layers), 1)
    if n >= 3 and n % 2 == 1:
        return n + 1
    return n


def _kicad_board_cu_layer_names(num_layers: int) -> List[str]:
    """Declared board copper layers (even count for multi-layer boards)."""
    return _kicad_cu_layer_names(max(_kicad_board_layer_count(num_layers), 2))


def _physical_layer_index(board_idx: int, num_layers: int) -> Optional[int]:
    """Physical stackup layer drawn on declared board layer board_idx (top = 0), or None if padding."""
    n_board = len(_kicad_board_cu_layer_names(num_layers))
    if board_idx == n_board - 1 and num_layers >= 2:
        return num_layers - 1  # B.Cu always carries the last physical layer
    if board_idx < num_layers:
        return board_idx
    return None


def _sanitize_name(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "_-") else "_" for c in name)


def _linear_via_coords(
    cx_mm: float,
    cy_mm: float,
    n_vias: int,
    pitch_mm: float,
    axis: str = "x",
) -> List[Tuple[float, float]]:
    """Return n_vias centered coordinates along 'x' or 'y' with guaranteed non-overlapping pitch."""
    if n_vias <= 0:
        return []
    if n_vias == 1:
        return [(cx_mm, cy_mm)]
    start = -0.5 * (n_vias - 1) * pitch_mm
    coords: List[Tuple[float, float]] = []
    for k in range(n_vias):
        off = start + k * pitch_mm
        if axis == "x":
            coords.append((cx_mm + off, cy_mm))
        else:
            coords.append((cx_mm, cy_mm + off))
    return coords


def _dedup_via_coords(
    coords: List[Tuple[float, float]],
    seen: Set[Tuple[int, int]],
) -> List[Tuple[float, float]]:
    """Prevent duplicate/overlapping vias at identical (x, y) coordinates (1 um grid)."""
    out: List[Tuple[float, float]] = []
    for x, y in coords:
        key = (int(round(x * 1000.0)), int(round(y * 1000.0)))
        if key not in seen:
            seen.add(key)
            out.append((x, y))
    return out


def _terminal_pad_footprint(
    name: str,
    x_mm: float,
    y_mm: float,
    pad_sz_mm: float,
    layer: str,
    net_id: int,
    net_name: str,
) -> str:
    """Minimal KiCad SMD terminal pad footprint so board tracks terminate cleanly (0 track_dangling)."""
    mask_layer = "F.Mask" if layer == "F.Cu" else ("B.Mask" if layer == "B.Cu" else None)
    layers_str = f'"{layer}" "{mask_layer}"' if mask_layer else f'"{layer}"'
    return "\n".join([
        f'  (footprint "{name}" (layer "{layer}") (at {x_mm:.4f} {y_mm:.4f}) (uuid "{_uid()}")',
        '    (attr board_only exclude_from_pos_files exclude_from_bom)',
        f'    (pad "1" smd roundrect (at 0 0) (size {pad_sz_mm:.4f} {pad_sz_mm:.4f}) (layers {layers_str}) (roundrect_rratio 0.25) (net {net_id} "{net_name}") (uuid "{_uid()}"))',
        '  )',
    ])


def export_spiral_kicad_mod(spiral: PlanarSpiralInductor, strict: bool = True) -> str:
    """Generate a valid KiCad 8/9/10 .kicad_mod footprint for a multi-layer PlanarSpiralInductor."""
    audit = audit_spiral_vias(spiral, freq_hz=1.0e6, i_rms_a=0.0)
    if strict and not audit.feasible:
        raise ViaDesignError(audit, prefix="Cannot export spiral .kicad_mod")

    fp_name = _sanitize_name(spiral.name)
    cu_layers = _kicad_cu_layer_names(spiral.stackup.num_layers)
    w_mm = spiral.trace_width_m * 1e3
    half_x = 0.5 * spiral.outer_diameter_m * 1e3
    half_y = 0.5 * spiral.effective_outer_height_m * 1e3
    crtyd_x = half_x + 1.0
    crtyd_y = half_y + 1.0
    drill_mm = spiral.stackup.via_drill_m * 1e3
    via_pad_mm = effective_via_pad_m(spiral.stackup) * 1e3
    pitch_mm = min_via_pitch_m(spiral.stackup) * 1e3
    n_vias = max(spiral.stackup.vias_per_transition, 0) if len(cu_layers) > 1 else 0

    lines = [
        f'(footprint "{fp_name}"',
        '  (version 20240108)',
        '  (generator "planar_engine")',
        '  (generator_version "0.2.0")',
        '  (layer "F.Cu")',
        f'  (descr "Planar spiral inductor: {spiral.shape}, {spiral.stackup.num_layers}L x {spiral.turns_per_layer}T, OD={spiral.outer_diameter_m*1e3:.2f}mm")',
        '  (tags "planar inductor spiral magnetics")',
        f'  (property "Reference" "L1" (at 0 {-crtyd_y - 1.5:.3f} 0) (layer "F.SilkS") (uuid "{_uid()}") (effects (font (size 1 1) (thickness 0.15))))',
        f'  (property "Value" "{fp_name}" (at 0 {crtyd_y + 1.5:.3f} 0) (layer "F.Fab") (uuid "{_uid()}") (effects (font (size 1 1) (thickness 0.15))))',
        '  (attr smd)',
    ]

    # Courtyard rectangle on F.CrtYd
    lines.append(
        f'  (fp_rect (start {-crtyd_x:.4f} {-crtyd_y:.4f}) (end {crtyd_x:.4f} {crtyd_y:.4f}) '
        f'(stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd") (uuid "{_uid()}"))'
    )
    # Silkscreen outline
    lines.append(
        f'  (fp_rect (start {-half_x-0.4:.4f} {-half_y-0.4:.4f}) (end {half_x+0.4:.4f} {half_y+0.4:.4f}) '
        f'(stroke (width 0.12) (type solid)) (fill none) (layer "F.SilkS") (uuid "{_uid()}"))'
    )

    # Copper spiral segments on each layer
    endpoints: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for li, lname in enumerate(cu_layers):
        segs = spiral.centerline_segments_2d(li)
        for (x0, y0), (x1, y1) in segs:
            lines.append(
                f'  (fp_line (start {x0*1e3:.4f} {y0*1e3:.4f}) (end {x1*1e3:.4f} {y1*1e3:.4f}) '
                f'(stroke (width {w_mm:.4f}) (type solid)) (layer "{lname}") (uuid "{_uid()}"))'
            )
        endpoints.append(((segs[0][0][0] * 1e3, segs[0][0][1] * 1e3), (segs[-1][1][0] * 1e3, segs[-1][1][1] * 1e3)))

    # Terminal pads 1 (start of layer 0) and 2 (end of last layer)
    p1 = endpoints[0][0]
    p2 = endpoints[-1][1] if (spiral.layers_in_series and len(endpoints) >= 2) else endpoints[0][1]
    pad_sz = max(w_mm * 1.3, 0.8)
    lines.append(
        f'  (pad "1" smd roundrect (at {p1[0]:.4f} {p1[1]:.4f}) (size {pad_sz:.4f} {pad_sz:.4f}) '
        f'(layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.25) (uuid "{_uid()}"))'
    )
    p2_layer = '"B.Cu" "B.Paste" "B.Mask"' if (spiral.layers_in_series and len(endpoints) >= 2) else '"F.Cu" "F.Paste" "F.Mask"'
    lines.append(
        f'  (pad "2" smd roundrect (at {p2[0]:.4f} {p2[1]:.4f}) (size {pad_sz:.4f} {pad_sz:.4f}) '
        f'(layers {p2_layer}) (roundrect_rratio 0.25) (uuid "{_uid()}"))'
    )

    # Multi-layer stitching via arrays with aligned bridges
    seen_vias: Set[Tuple[int, int]] = set()
    pad_idx = 3
    if len(endpoints) >= 2 and n_vias > 0:
        if spiral.layers_in_series:
            n_inner_banks = len(endpoints) // 2
            for bank_idx in range(n_inner_banks):
                la = 2 * bank_idx
                lb = la + 1
                y_off = (bank_idx - 0.5 * (n_inner_banks - 1)) * pitch_mm
                coords = _dedup_via_coords(_linear_via_coords(0.0, y_off, n_vias, pitch_mm, axis="x"), seen_vias)
                if coords:
                    # Bridge L_a inner end -> via bank -> L_b inner start
                    a_end = endpoints[la][1]
                    b_start = endpoints[lb][0]
                    lines.append(
                        f'  (fp_line (start {a_end[0]:.4f} {a_end[1]:.4f}) (end {coords[0][0]:.4f} {coords[0][1]:.4f}) '
                        f'(stroke (width {w_mm:.4f}) (type solid)) (layer "{cu_layers[la]}") (uuid "{_uid()}"))'
                    )
                    lines.append(
                        f'  (fp_line (start {coords[-1][0]:.4f} {coords[-1][1]:.4f}) (end {b_start[0]:.4f} {b_start[1]:.4f}) '
                        f'(stroke (width {w_mm:.4f}) (type solid)) (layer "{cu_layers[lb]}") (uuid "{_uid()}"))'
                    )
                    if len(coords) > 1:
                        for lname in (cu_layers[la], cu_layers[lb]):
                            lines.append(
                                f'  (fp_line (start {coords[0][0]:.4f} {coords[0][1]:.4f}) (end {coords[-1][0]:.4f} {coords[-1][1]:.4f}) '
                                f'(stroke (width {w_mm:.4f}) (type solid)) (layer "{lname}") (uuid "{_uid()}"))'
                            )
                    for vx, vy in coords:
                        lines.append(
                            f'  (pad "{pad_idx}" thru_hole circle (at {vx:.4f} {vy:.4f}) (size {via_pad_mm:.4f} {via_pad_mm:.4f}) '
                            f'(drill {drill_mm:.4f}) (layers "*.Cu" "*.Mask") (uuid "{_uid()}"))'
                        )
                        pad_idx += 1
        else:
            # Parallel layers: stitch at both terminals
            for term in (p1, p2):
                coords = _dedup_via_coords(_linear_via_coords(term[0], term[1], n_vias, pitch_mm, axis="x"), seen_vias)
                for vx, vy in coords:
                    lines.append(
                        f'  (pad "{pad_idx}" thru_hole circle (at {vx:.4f} {vy:.4f}) (size {via_pad_mm:.4f} {via_pad_mm:.4f}) '
                        f'(drill {drill_mm:.4f}) (layers "*.Cu" "*.Mask") (uuid "{_uid()}"))'
                    )
                    pad_idx += 1

    lines.append(")")
    return "\n".join(lines) + "\n"


def export_transformer_kicad_mod(xfmr: InterleavedPlanarTransformer, strict: bool = True) -> str:
    """Generate a valid KiCad 8/9/10 .kicad_mod footprint for an InterleavedPlanarTransformer.

    Includes multi-layer interleaved copper turns, segregated Primary/Secondary via arrays,
    center-leg & outer-leg core slot cutouts on Edge.Cuts, courtyard, and silkscreen.
    """
    audit = audit_transformer_vias(xfmr, freq_hz=1.0e6, i_pri_rms_a=0.0)
    if strict and not audit.feasible:
        raise ViaDesignError(audit, prefix="Cannot export transformer .kicad_mod")

    fp_name = _sanitize_name(xfmr.name)
    cu_layers = _kicad_cu_layer_names(xfmr.stackup.num_layers)
    a_mm = xfmr.core.a_m * 1e3
    c_mm = xfmr.core.c_m * 1e3
    cx_mm = xfmr.core.center_leg_w_m * 1e3
    cy_mm = xfmr.core.center_leg_d_m * 1e3
    bw_mm = xfmr.core.window_w_m * 1e3
    clr_mm = xfmr.edge_clearance_m * 1e3

    drill_mm = xfmr.stackup.via_drill_m * 1e3
    via_pad_mm = effective_via_pad_m(xfmr.stackup) * 1e3
    pitch_mm = min_via_pitch_m(xfmr.stackup) * 1e3
    n_vias = max(xfmr.stackup.vias_per_transition, 0)

    half_x = 0.5 * a_mm + 1.5
    half_y = 0.5 * c_mm + bw_mm + 3.0

    lines = [
        f'(footprint "{fp_name}"',
        '  (version 20240108)',
        '  (generator "planar_engine")',
        '  (generator_version "0.2.0")',
        '  (layer "F.Cu")',
        f'  (descr "Interleaved planar transformer: {xfmr.core.name}/{xfmr.material.name}, {xfmr.n_primary_total}:{xfmr.n_secondary_total}, {xfmr.stackup.num_layers}L")',
        '  (tags "planar transformer magnetics pcb")',
        f'  (property "Reference" "T1" (at 0 {-half_y - 1.5:.3f} 0) (layer "F.SilkS") (uuid "{_uid()}") (effects (font (size 1 1) (thickness 0.15))))',
        f'  (property "Value" "{fp_name}" (at 0 {half_y + 1.5:.3f} 0) (layer "F.Fab") (uuid "{_uid()}") (effects (font (size 1 1) (thickness 0.15))))',
        '  (attr through_hole)',
    ]

    # Courtyard
    lines.append(
        f'  (fp_rect (start {-half_x:.4f} {-half_y:.4f}) (end {half_x:.4f} {half_y:.4f}) '
        f'(stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd") (uuid "{_uid()}"))'
    )
    # Core outline on SilkS
    lines.append(
        f'  (fp_rect (start {-0.5*a_mm:.4f} {-0.5*c_mm:.4f}) (end {0.5*a_mm:.4f} {0.5*c_mm:.4f}) '
        f'(stroke (width 0.15) (type solid)) (fill none) (layer "F.SilkS") (uuid "{_uid()}"))'
    )

    # Center-leg core slot cutout on Edge.Cuts
    slot_x = 0.5 * xfmr.core.slot_clearance_x_m * 1e3
    slot_y = 0.5 * xfmr.core.slot_clearance_y_m * 1e3
    lines.append(
        f'  (fp_rect (start {-slot_x:.4f} {-slot_y:.4f}) (end {slot_x:.4f} {slot_y:.4f}) '
        f'(stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts") (uuid "{_uid()}"))'
    )
    # Left & right outer-leg core slot cutouts on Edge.Cuts
    outer_leg_w = max(0.5 * (a_mm - cx_mm - 2.0 * bw_mm), 1.5)
    for sign in (-1.0, 1.0):
        ox0 = sign * (0.5 * cx_mm + bw_mm + 0.15)
        ox1 = sign * (0.5 * cx_mm + bw_mm + outer_leg_w + 0.4)
        lx, rx = min(ox0, ox1), max(ox0, ox1)
        lines.append(
            f'  (fp_rect (start {lx:.4f} {-slot_y:.4f}) (end {rx:.4f} {slot_y:.4f}) '
            f'(stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts") (uuid "{_uid()}"))'
        )

    # Copper winding turns on each layer
    for idx, (lyr, lname) in enumerate(zip(xfmr.layers, cu_layers)):
        if lyr.role == "SHIELD":
            continue
        w_mm = xfmr.effective_trace_width_m(lyr) * 1e3
        s_mm = lyr.trace_spacing_m * 1e3
        for t in range(lyr.turns):
            off = clr_mm + 0.5 * w_mm + t * (w_mm + s_mm)
            rx = 0.5 * cx_mm + off
            ry = 0.5 * cy_mm + off
            segs = [
                ((-rx, -ry), (rx, -ry)),
                ((rx, -ry), (rx, ry)),
                ((rx, ry), (-rx, ry)),
                ((-rx, ry), (-rx, -ry)),
            ]
            for (x0, y0), (x1, y1) in segs:
                lines.append(
                    f'  (fp_line (start {x0:.4f} {y0:.4f}) (end {x1:.4f} {y1:.4f}) '
                    f'(stroke (width {w_mm:.4f}) (type solid)) (layer "{lname}") (uuid "{_uid()}"))'
                )

    # Segregated Primary (-y) and Secondary (+y) PTH termination & stitching via banks
    seen_vias: Set[Tuple[int, int]] = set()
    pad_y = 0.5 * cy_mm + bw_mm + 1.5
    pad_x = 0.5 * cx_mm + 0.5 * bw_mm
    term_drill = max(drill_mm, 0.3)
    term_sz = max(via_pad_mm, term_drill + 0.4)
    for pid, px, py in [("1", -pad_x, -pad_y), ("2", pad_x, -pad_y), ("3", -pad_x, pad_y), ("4", pad_x, pad_y)]:
        seen_vias.add((int(round(px * 1000.0)), int(round(py * 1000.0))))
        lines.append(
            f'  (pad "{pid}" thru_hole circle (at {px:.4f} {py:.4f}) (size {term_sz:.4f} {term_sz:.4f}) '
            f'(drill {term_drill:.4f}) (layers "*.Cu" "*.Mask") (uuid "{_uid()}"))'
        )

    # Stitching via banks for multi-layer Primary (-y center) and Secondary (+y center)
    pri_count = sum(1 for l in xfmr.layers if l.role == "P")
    sec_count = sum(1 for l in xfmr.layers if l.role == "S")
    pad_num = 5
    if pri_count > 1 and n_vias > 0:
        for vx, vy in _dedup_via_coords(_linear_via_coords(0.0, -pad_y, n_vias, pitch_mm, axis="x"), seen_vias):
            lines.append(
                f'  (pad "{pad_num}" thru_hole circle (at {vx:.4f} {vy:.4f}) (size {via_pad_mm:.4f} {via_pad_mm:.4f}) '
                f'(drill {drill_mm:.4f}) (layers "*.Cu" "*.Mask") (uuid "{_uid()}"))'
            )
            pad_num += 1
    if sec_count > 1 and n_vias > 0:
        for vx, vy in _dedup_via_coords(_linear_via_coords(0.0, pad_y, n_vias, pitch_mm, axis="x"), seen_vias):
            lines.append(
                f'  (pad "{pad_num}" thru_hole circle (at {vx:.4f} {vy:.4f}) (size {via_pad_mm:.4f} {via_pad_mm:.4f}) '
                f'(drill {drill_mm:.4f}) (layers "*.Cu" "*.Mask") (uuid "{_uid()}"))'
            )
            pad_num += 1

    lines.append(")")
    return "\n".join(lines) + "\n"


def kicad_stackup_block(stackup: PCBStackup, indent: str = "    ") -> List[str]:
    """KiCad 8/9/10 (stackup ...) lines listing every copper layer thickness and dielectric layer
    thickness + epsilon_r, so downstream tools read the real copper weight (e.g. 2 oz = 0.070 mm)."""
    n_phys = stackup.num_layers
    cu_names = _kicad_board_cu_layer_names(n_phys)
    padded = len(cu_names) > max(n_phys, 2)
    lines = [f"{indent}(stackup"]
    inner = indent + "  "
    er = float(stackup.dielectric_er)
    for idx, lname in enumerate(cu_names):
        phys = _physical_layer_index(idx, n_phys)
        # Unused padding copper keeps the nominal copper weight of the design
        t_mm = (stackup.layer_thickness_m(phys) if phys is not None else stackup.copper_oz * 35.0e-6) * 1e3
        lines.append(f'{inner}(layer "{lname}" (type "copper") (thickness {t_mm:.6f}))')
        if idx < len(cu_names) - 1:
            if padded and idx >= len(cu_names) - 3:
                # Last physical dielectric (between physical n-2 and n-1) is split around the
                # padding layer so the declared board thickness matches the physical stackup
                d_last = stackup.dielectric_between_m(n_phys - 2) if n_phys >= 2 else stackup.dielectric_thickness_m
                t_pad = stackup.copper_oz * 35.0e-6
                d_gap = 0.5 * max(d_last - t_pad, 0.05 * d_last) * 1e3
            elif idx < n_phys - 1:
                d_gap = stackup.dielectric_between_m(idx) * 1e3
            else:
                d_gap = stackup.dielectric_thickness_m * 1e3
            d_mm = d_gap if d_gap > 0 else 1.5
            mat_name = stackup.dielectric_material or "FR4"
            loss_tan = float(stackup.dielectric_loss_tangent)
            lines.append(
                f'{inner}(layer "dielectric {idx + 1}" (type "core") (thickness {d_mm:.6f}) '
                f'(material "{mat_name}") (epsilon_r {er:.3f}) (loss_tangent {loss_tan:.4g}))'
            )
    lines.append(f"{indent})")
    return lines


def _wrap_kicad_pcb(
    board_w_mm: float,
    board_h_mm: float,
    num_layers: int,
    tracks: List[str],
    vias: List[str],
    cutouts: List[str],
    footprints: Optional[List[str]] = None,
    thickness_mm: float = 1.6,
    stackup: Optional[PCBStackup] = None,
) -> str:
    """Wrap copper tracks, vias, footprints, and Edge.Cuts into a clean standalone KiCad 8/9/10 .kicad_pcb."""
    cu_names = _kicad_board_cu_layer_names(num_layers)
    layer_defs = []
    for idx, lname in enumerate(cu_names):
        lnum = 0 if lname == "F.Cu" else (31 if lname == "B.Cu" else idx)
        layer_defs.append(f'    ({lnum} "{lname}" signal)')
    layer_defs.extend([
        '    (36 "B.SilkS" user "B.Silkscreen")',
        '    (37 "F.SilkS" user "F.Silkscreen")',
        '    (38 "B.Mask" user)',
        '    (39 "F.Mask" user)',
        '    (44 "Edge.Cuts" user)',
        '    (46 "B.CrtYd" user "B.Courtyard")',
        '    (47 "F.CrtYd" user "F.Courtyard")',
    ])
    ox, oy = 100.0, 100.0
    hx, hy = 0.5 * board_w_mm, 0.5 * board_h_mm

    lines = [
        '(kicad_pcb',
        '  (version 20240108)',
        '  (generator "planar_engine")',
        '  (generator_version "0.2.0")',
        f'  (general (thickness {thickness_mm:.3f}) (legacy_teardrops no))',
        '  (paper "A4")',
        '  (layers',
        *layer_defs,
        '  )',
        '  (setup',
        *(kicad_stackup_block(stackup) if stackup is not None else []),
        '    (pad_to_mask_clearance 0)',
        '    (allow_soldermask_bridges_in_footprints no)',
        '    (pcbplotparams (layerselection 0x00010fc_ffffffff) (plot_on_all_layers_selection 0x0000000_00000000))',
        '  )',
        '  (net 0 "")',
        '  (net 1 "PRI")',
        '  (net 2 "SEC")',
        '  (net 3 "SHIELD")',
        f'  (gr_rect (start {ox-hx:.4f} {oy-hy:.4f}) (end {ox+hx:.4f} {oy+hy:.4f}) '
        f'(stroke (width 0.15) (type solid)) (fill none) (layer "Edge.Cuts") (uuid "{_uid()}"))',
        *(footprints or []),
        *cutouts,
        *tracks,
        *vias,
        ')',
    ]
    return "\n".join(lines) + "\n"


def export_spiral_kicad_pcb(spiral: PlanarSpiralInductor, strict: bool = True) -> str:
    """Generate a DRC-clean standalone KiCad .kicad_pcb board with aligned multi-layer spiral tracks & via arrays."""
    audit = audit_spiral_vias(spiral, freq_hz=1.0e6, i_rms_a=0.0)
    if strict and not audit.feasible:
        raise ViaDesignError(audit, prefix="Cannot export spiral .kicad_pcb")

    ox, oy = 100.0, 100.0
    cu_names = _kicad_cu_layer_names(spiral.stackup.num_layers)
    w_mm = spiral.trace_width_m * 1e3
    drill_mm = spiral.stackup.via_drill_m * 1e3
    via_pad_mm = effective_via_pad_m(spiral.stackup) * 1e3
    pitch_mm = min_via_pitch_m(spiral.stackup) * 1e3
    n_vias = max(spiral.stackup.vias_per_transition, 0) if len(cu_names) > 1 else 0

    tracks: List[str] = []
    vias: List[str] = []
    footprints: List[str] = []
    seen_vias: Set[Tuple[int, int]] = set()
    endpoints: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

    for li, lname in enumerate(cu_names):
        segs = spiral.centerline_segments_2d(li)
        for (x0, y0), (x1, y1) in segs:
            tracks.append(
                f'  (segment (start {ox+x0*1e3:.4f} {oy+y0*1e3:.4f}) (end {ox+x1*1e3:.4f} {oy+y1*1e3:.4f}) '
                f'(width {w_mm:.4f}) (layer "{lname}") (net 1) (uuid "{_uid()}"))'
            )
        endpoints.append(((segs[0][0][0] * 1e3, segs[0][0][1] * 1e3), (segs[-1][1][0] * 1e3, segs[-1][1][1] * 1e3)))

    # Add multi-layer transition vias & aligned connecting bridges
    outer_pad_extra = 0.0
    if len(cu_names) >= 2 and n_vias > 0:
        if spiral.layers_in_series:
            # Inner transitions: (0->1), (2->3), ...
            n_inner_banks = len(cu_names) // 2
            for bank_idx in range(n_inner_banks):
                la = 2 * bank_idx
                lb = la + 1
                y_off = (bank_idx - 0.5 * (n_inner_banks - 1)) * pitch_mm
                coords = _dedup_via_coords(_linear_via_coords(0.0, y_off, n_vias, pitch_mm, axis="x"), seen_vias)
                if coords:
                    a_end = endpoints[la][1]
                    b_start = endpoints[lb][0]
                    tracks.append(
                        f'  (segment (start {ox+a_end[0]:.4f} {oy+a_end[1]:.4f}) '
                        f'(end {ox+coords[0][0]:.4f} {oy+coords[0][1]:.4f}) '
                        f'(width {w_mm:.4f}) (layer "{cu_names[la]}") (net 1) (uuid "{_uid()}"))'
                    )
                    tracks.append(
                        f'  (segment (start {ox+coords[-1][0]:.4f} {oy+coords[-1][1]:.4f}) '
                        f'(end {ox+b_start[0]:.4f} {oy+b_start[1]:.4f}) '
                        f'(width {w_mm:.4f}) (layer "{cu_names[lb]}") (net 1) (uuid "{_uid()}"))'
                    )
                    if len(coords) > 1:
                        for lname in (cu_names[la], cu_names[lb]):
                            tracks.append(
                                f'  (segment (start {ox+coords[0][0]:.4f} {oy+coords[0][1]:.4f}) '
                                f'(end {ox+coords[-1][0]:.4f} {oy+coords[-1][1]:.4f}) '
                                f'(width {w_mm:.4f}) (layer "{lname}") (net 1) (uuid "{_uid()}"))'
                            )
                    for vx, vy in coords:
                        vias.append(
                            f'  (via (at {ox+vx:.4f} {oy+vy:.4f}) (size {via_pad_mm:.4f}) (drill {drill_mm:.4f}) '
                            f'(layers "F.Cu" "B.Cu") (net 1) (uuid "{_uid()}"))'
                        )
            # Outer transitions for 3+ layer series spirals: (1->2), (3->4), ...
            n_outer_banks = (len(cu_names) - 1) // 2
            half_d = 0.5 * spiral.outer_diameter_m * 1e3
            for ob_idx in range(n_outer_banks):
                la = 2 * ob_idx + 1
                lb = la + 1
                y_outer = -(half_d + via_pad_mm + 1.0 + ob_idx * pitch_mm)
                outer_pad_extra = max(outer_pad_extra, abs(y_outer) - half_d + via_pad_mm)
                coords = _dedup_via_coords(_linear_via_coords(0.0, y_outer, n_vias, pitch_mm, axis="x"), seen_vias)
                if coords:
                    a_end = endpoints[la][1]
                    b_start = endpoints[lb][0]
                    # Route cleanly outside the outer perimeter via two orthogonal segments
                    tracks.append(
                        f'  (segment (start {ox+a_end[0]:.4f} {oy+a_end[1]:.4f}) '
                        f'(end {ox+a_end[0]:.4f} {oy+y_outer:.4f}) '
                        f'(width {w_mm:.4f}) (layer "{cu_names[la]}") (net 1) (uuid "{_uid()}"))'
                    )
                    tracks.append(
                        f'  (segment (start {ox+a_end[0]:.4f} {oy+y_outer:.4f}) '
                        f'(end {ox+coords[-1][0]:.4f} {oy+y_outer:.4f}) '
                        f'(width {w_mm:.4f}) (layer "{cu_names[la]}") (net 1) (uuid "{_uid()}"))'
                    )
                    tracks.append(
                        f'  (segment (start {ox+coords[0][0]:.4f} {oy+y_outer:.4f}) '
                        f'(end {ox+b_start[0]:.4f} {oy+y_outer:.4f}) '
                        f'(width {w_mm:.4f}) (layer "{cu_names[lb]}") (net 1) (uuid "{_uid()}"))'
                    )
                    tracks.append(
                        f'  (segment (start {ox+b_start[0]:.4f} {oy+y_outer:.4f}) '
                        f'(end {ox+b_start[0]:.4f} {oy+b_start[1]:.4f}) '
                        f'(width {w_mm:.4f}) (layer "{cu_names[lb]}") (net 1) (uuid "{_uid()}"))'
                    )
                    if len(coords) > 1:
                        for lname in (cu_names[la], cu_names[lb]):
                            tracks.append(
                                f'  (segment (start {ox+coords[0][0]:.4f} {oy+coords[0][1]:.4f}) '
                                f'(end {ox+coords[-1][0]:.4f} {oy+coords[-1][1]:.4f}) '
                                f'(width {w_mm:.4f}) (layer "{lname}") (net 1) (uuid "{_uid()}"))'
                            )
                    for vx, vy in coords:
                        vias.append(
                            f'  (via (at {ox+vx:.4f} {oy+vy:.4f}) (size {via_pad_mm:.4f}) (drill {drill_mm:.4f}) '
                            f'(layers "F.Cu" "B.Cu") (net 1) (uuid "{_uid()}"))'
                        )
        else:
            # Parallel layers: stitch at start and end endpoints
            for term in (endpoints[0][0], endpoints[0][1]):
                coords = _dedup_via_coords(_linear_via_coords(term[0], term[1], 1, pitch_mm, axis="x"), seen_vias)
                for vx, vy in coords:
                    vias.append(
                        f'  (via (at {ox+vx:.4f} {oy+vy:.4f}) (size {via_pad_mm:.4f}) (drill {drill_mm:.4f}) '
                        f'(layers "F.Cu" "B.Cu") (net 1) (uuid "{_uid()}"))'
                    )

    # Terminate external endpoints cleanly with SMD terminal pad footprints (0 track_dangling)
    p1 = endpoints[0][0]
    p2_layer = cu_names[-1] if (spiral.layers_in_series and len(cu_names) >= 2) else cu_names[0]
    p2 = endpoints[-1][1] if (spiral.layers_in_series and len(cu_names) >= 2) else endpoints[0][1]
    tpad_sz = max(w_mm, 0.5)
    footprints.append(_terminal_pad_footprint("Term_1", ox + p1[0], oy + p1[1], tpad_sz, cu_names[0], 1, "PRI"))
    footprints.append(_terminal_pad_footprint("Term_2", ox + p2[0], oy + p2[1], tpad_sz, p2_layer, 1, "PRI"))

    bw = spiral.outer_diameter_m * 1e3 + 10.0 + 2.0 * outer_pad_extra
    bh = spiral.effective_outer_height_m * 1e3 + 10.0 + 2.0 * outer_pad_extra
    return _wrap_kicad_pcb(
        bw,
        bh,
        spiral.stackup.num_layers,
        tracks,
        vias,
        [],
        footprints=footprints,
        thickness_mm=spiral.stackup.total_thickness_m * 1e3,
        stackup=spiral.stackup,
    )


def export_transformer_kicad_pcb(xfmr: InterleavedPlanarTransformer, strict: bool = True) -> str:
    """Generate a DRC-clean standalone KiCad .kicad_pcb board with turns, segregated via banks, and core slot."""
    audit = audit_transformer_vias(xfmr, freq_hz=1.0e6, i_pri_rms_a=0.0)
    if strict and not audit.feasible:
        raise ViaDesignError(audit, prefix="Cannot export transformer .kicad_pcb")

    ox, oy = 100.0, 100.0
    cu_names = _kicad_cu_layer_names(xfmr.stackup.num_layers)
    cx_mm = xfmr.core.center_leg_w_m * 1e3
    cy_mm = xfmr.core.center_leg_d_m * 1e3
    bw_mm = xfmr.core.window_w_m * 1e3
    clr_mm = xfmr.edge_clearance_m * 1e3

    drill_mm = xfmr.stackup.via_drill_m * 1e3
    via_pad_mm = effective_via_pad_m(xfmr.stackup) * 1e3
    pitch_mm = min_via_pitch_m(xfmr.stackup) * 1e3
    n_vias = max(xfmr.stackup.vias_per_transition, 0)

    tracks: List[str] = []
    vias: List[str] = []
    cutouts: List[str] = []
    footprints: List[str] = []
    seen_vias: Set[Tuple[int, int]] = set()

    # Center-leg core slot cutout on Edge.Cuts
    slot_x = 0.5 * xfmr.core.slot_clearance_x_m * 1e3
    slot_y = 0.5 * xfmr.core.slot_clearance_y_m * 1e3
    cutouts.append(
        f'  (gr_rect (start {ox-slot_x:.4f} {oy-slot_y:.4f}) (end {ox+slot_x:.4f} {oy+slot_y:.4f}) '
        f'(stroke (width 0.15) (type solid)) (fill none) (layer "Edge.Cuts") (uuid "{_uid()}"))'
    )

    # Ensure innermost copper edge clears the Edge.Cuts slot by >= 0.58 mm (KiCad default 0.50 mm + stroke margin)
    slot_overhang_mm = 0.5 * (xfmr.core.slot_clearance_x_m - xfmr.core.center_leg_w_m) * 1e3
    min_drc_clr_mm = slot_overhang_mm + MIN_CORE_EDGE_CLEARANCE_M * 1e3 + 0.15
    eff_clr_mm = max(clr_mm, min_drc_clr_mm)

    pri_layers_info: List[Tuple[str, float, float]] = []  # (layer_name, outer_ry, w_mm)
    sec_layers_info: List[Tuple[str, float, float]] = []
    shield_layers_info: List[Tuple[str, float, float]] = []  # (layer_name, outer_rx, w_mm)

    for idx, (lyr, lname) in enumerate(zip(xfmr.layers, cu_names)):
        if lyr.role == "SHIELD":
            # Emit a properly split (slotted) Faraday shield on net 3 ("SHIELD")
            usable_drc_mm = max(bw_mm - eff_clr_mm - 0.25, 0.30)
            w_sh_mm = min(usable_drc_mm, max(usable_drc_mm * 0.85, 0.40))
            off_sh = eff_clr_mm + 0.5 * w_sh_mm
            rx_sh = 0.5 * cx_mm + off_sh
            ry_sh = 0.5 * cy_mm + off_sh
            slot_half = 0.5 * max(lyr.shield_slot_width_m * 1e3, 0.60) if lyr.shield_split else 0.0
            segs_sh = [
                ((-rx_sh, -ry_sh), (rx_sh, -ry_sh)),
                ((rx_sh, -ry_sh), (rx_sh, ry_sh)),
                ((rx_sh, ry_sh), (-rx_sh, ry_sh)),
            ]
            if lyr.shield_split and ry_sh > slot_half + 0.25:
                # Open split slot on the -x side so the shield is NEVER a shorted turn
                segs_sh.append(((-rx_sh, ry_sh), (-rx_sh, slot_half)))
                segs_sh.append(((-rx_sh, -slot_half), (-rx_sh, -ry_sh)))
            elif not lyr.shield_split:
                segs_sh.append(((-rx_sh, ry_sh), (-rx_sh, -ry_sh)))
            for (x0, y0), (x1, y1) in segs_sh:
                tracks.append(
                    f'  (segment (start {ox+x0:.4f} {oy+y0:.4f}) (end {ox+x1:.4f} {oy+y1:.4f}) '
                    f'(width {w_sh_mm:.4f}) (layer "{lname}") (net 3) (uuid "{_uid()}"))'
                )
            shield_layers_info.append((lname, rx_sh, w_sh_mm))
            continue
        net_id = 1 if lyr.role == "P" else 2
        s_mm = max(lyr.trace_spacing_m * 1e3, 0.22)
        # Recompute routed trace width inside the DRC-safe window so turns never clip into the slot
        usable_drc_mm = max(bw_mm - eff_clr_mm - 0.25, 0.30)
        n_t = max(lyr.turns, 1)
        max_fit_w = (usable_drc_mm - (n_t - 1) * s_mm) / n_t
        w_mm = min(xfmr.effective_trace_width_m(lyr) * 1e3, max(max_fit_w, 0.20))

        outer_ry = 0.5 * cy_mm + eff_clr_mm + 0.5 * w_mm
        prev_ry: Optional[float] = None
        step_sign = -1.0 if lyr.role == "P" else 1.0
        for t in range(lyr.turns):
            off = eff_clr_mm + 0.5 * w_mm + t * (w_mm + s_mm)
            rx = 0.5 * cx_mm + off
            ry = 0.5 * cy_mm + off
            outer_ry = ry
            for (x0, y0), (x1, y1) in [
                ((-rx, -ry), (rx, -ry)),
                ((rx, -ry), (rx, ry)),
                ((rx, ry), (-rx, ry)),
                ((-rx, ry), (-rx, -ry)),
            ]:
                tracks.append(
                    f'  (segment (start {ox+x0:.4f} {oy+y0:.4f}) (end {ox+x1:.4f} {oy+y1:.4f}) '
                    f'(width {w_mm:.4f}) (layer "{lname}") (net {net_id}) (uuid "{_uid()}"))'
                )
            if prev_ry is not None:
                # Radial step connecting consecutive turns on the same layer into one continuous net
                tracks.append(
                    f'  (segment (start {ox:.4f} {oy + step_sign * prev_ry:.4f}) '
                    f'(end {ox:.4f} {oy + step_sign * ry:.4f}) '
                    f'(width {w_mm:.4f}) (layer "{lname}") (net {net_id}) (uuid "{_uid()}"))'
                )
            prev_ry = ry
        if lyr.role == "P":
            pri_layers_info.append((lname, outer_ry, w_mm))
        else:
            sec_layers_info.append((lname, outer_ry, w_mm))

    # Place strictly segregated through-hole stitching via banks outside opposite-winding copper:
    # - Primary bank on -y side (net 1): zero Secondary copper passes through y <= y_pri_bank
    # - Secondary bank on +y side (net 2): zero Primary copper passes through y >= y_sec_bank
    max_ry = max(
        [ry + 0.5 * w for _, ry, w in (pri_layers_info + sec_layers_info)] or [0.5 * cy_mm + bw_mm]
    )
    bank_margin = max(via_pad_mm + 0.8, 1.5)
    y_pri_bank = -(max_ry + bank_margin)
    y_sec_bank = +(max_ry + bank_margin)

    def _emit_winding_bank(
        layers_info: List[Tuple[str, float, float]],
        y_bank: float,
        net_id: int,
        net_name: str,
    ) -> None:
        if not layers_info:
            return
        use_vias = n_vias if (len(layers_info) > 1 and n_vias > 0) else 1
        coords = _dedup_via_coords(_linear_via_coords(0.0, y_bank, use_vias, pitch_mm, axis="x"), seen_vias)
        if not coords:
            return
        sign_y = -1.0 if y_bank < 0 else 1.0
        for lname, outer_ry, w_mm in layers_info:
            # Tap from outermost turn straight out to the segregated via bank at x = 0
            tracks.append(
                f'  (segment (start {ox:.4f} {oy + sign_y * outer_ry:.4f}) '
                f'(end {ox:.4f} {oy + y_bank:.4f}) '
                f'(width {w_mm:.4f}) (layer "{lname}") (net {net_id}) (uuid "{_uid()}"))'
            )
            if len(coords) > 1:
                tracks.append(
                    f'  (segment (start {ox + coords[0][0]:.4f} {oy + y_bank:.4f}) '
                    f'(end {ox + coords[-1][0]:.4f} {oy + y_bank:.4f}) '
                    f'(width {min(w_mm, via_pad_mm):.4f}) (layer "{lname}") (net {net_id}) (uuid "{_uid()}"))'
                )
        if len(layers_info) > 1 and n_vias > 0:
            for vx, vy in coords:
                vias.append(
                    f'  (via (at {ox+vx:.4f} {oy+vy:.4f}) (size {via_pad_mm:.4f}) (drill {drill_mm:.4f}) '
                    f'(layers "F.Cu" "B.Cu") (net {net_id}) (uuid "{_uid()}"))'
                )
        else:
            # Single-layer winding: terminate cleanly with an SMD pad (no unnecessary through-hole via)
            lname0, _, w0 = layers_info[0]
            if lname0 in ("F.Cu", "B.Cu"):
                footprints.append(
                    _terminal_pad_footprint(
                        f"Term_{net_name}", ox, oy + y_bank, max(w0, 0.6), lname0, net_id, net_name
                    )
                )
            else:
                # Inner-layer single winding (e.g. S on In2.Cu of a 5-layer stack): bring the terminal
                # to an outer SMD pad through a via instead of an inner-layer SMD pad
                vias.append(
                    f'  (via (at {ox:.4f} {oy + y_bank:.4f}) (size {via_pad_mm:.4f}) (drill {drill_mm:.4f}) '
                    f'(layers "F.Cu" "B.Cu") (net {net_id}) (uuid "{_uid()}"))'
                )
                footprints.append(
                    _terminal_pad_footprint(
                        f"Term_{net_name}", ox, oy + y_bank, max(w0, via_pad_mm, 0.6), "F.Cu", net_id, net_name
                    )
                )

    _emit_winding_bank(pri_layers_info, y_pri_bank, 1, "PRI")
    _emit_winding_bank(sec_layers_info, y_sec_bank, 2, "SEC")

    # Segregated Faraday shield termination bank on +x side (net 3 "SHIELD")
    x_sh_bank = 0.0
    if shield_layers_info:
        max_rx = max(
            [0.5 * cx_mm + eff_clr_mm + bw_mm] + [rx + 0.5 * w for _, rx, w in shield_layers_info]
        )
        x_sh_bank = max_rx + bank_margin
        for lname, outer_rx, w_sh_mm in shield_layers_info:
            tap_w = min(w_sh_mm, max(via_pad_mm, 0.5))
            tracks.append(
                f'  (segment (start {ox + outer_rx:.4f} {oy:.4f}) '
                f'(end {ox + x_sh_bank:.4f} {oy:.4f}) '
                f'(width {tap_w:.4f}) (layer "{lname}") (net 3) (uuid "{_uid()}"))'
            )
        lname0, _, w0 = shield_layers_info[0]
        needs_th_via = (len(shield_layers_info) > 1) or (lname0 not in ("F.Cu", "B.Cu"))
        if needs_th_via:
            vias.append(
                f'  (via (at {ox + x_sh_bank:.4f} {oy:.4f}) (size {via_pad_mm:.4f}) (drill {drill_mm:.4f}) '
                f'(layers "F.Cu" "B.Cu") (net 3) (uuid "{_uid()}"))'
            )
            if not any(ln in ("F.Cu", "B.Cu") for ln, _, _ in shield_layers_info):
                # Inner-only shield(s) on a single inner layer: give the via an outer SHIELD pad so it
                # is a real shield terminal and not a via connected on only one layer
                footprints.append(
                    _terminal_pad_footprint(
                        "Term_SHIELD", ox + x_sh_bank, oy, max(via_pad_mm, 0.6), "F.Cu", 3, "SHIELD"
                    )
                )
        else:
            footprints.append(
                _terminal_pad_footprint(
                    "Term_SHIELD", ox + x_sh_bank, oy, min(max(w0, 0.6), 1.2), lname0, 3, "SHIELD"
                )
            )

    board_w = max(
        xfmr.core.a_m * 1e3 + 12.0,
        n_vias * pitch_mm + 10.0,
        2.0 * (x_sh_bank + via_pad_mm + 3.0) if shield_layers_info else 0.0,
    )
    board_h = max(xfmr.core.c_m * 1e3 + 2.0 * bw_mm + 12.0, 2.0 * (abs(y_sec_bank) + via_pad_mm + 3.0))
    return _wrap_kicad_pcb(
        board_w,
        board_h,
        xfmr.stackup.num_layers,
        tracks,
        vias,
        cutouts,
        footprints=footprints,
        thickness_mm=xfmr.stackup.total_thickness_m * 1e3,
        stackup=xfmr.stackup,
    )


def verify_kicad_pcb_with_cli(pcb_path: str | Path) -> Dict[str, object]:
    """Run kicad-cli pcb drc on a generated .kicad_pcb file if kicad-cli is available.

    Passes strictly iff kicad-cli exits cleanly with 0 DRC violations and 0 unconnected items.
    """
    exe = None
    from ..solvers.discovery import find_tool

    exe = find_tool("kicad-cli", ("KICAD_CLI",))
    if exe is None:
        return {"available": False, "passed": False, "message": "kicad-cli not found"}

    pcb_p = Path(pcb_path)
    report_p = pcb_p.with_suffix(".drc.json")
    proc = subprocess.run(
        [exe, "pcb", "drc", "--format", "json", "--output", str(report_p), str(pcb_p)],
        capture_output=True,
        text=True,
        timeout=60.0,
    )
    violations = -1
    unconnected = -1
    violation_types: Dict[str, int] = {}
    violation_details: List[str] = []
    if report_p.exists():
        data = json.loads(report_p.read_text(encoding="utf-8"))
        v_list = data.get("violations", [])
        u_list = data.get("unconnected_items", [])
        violations = len(v_list)
        unconnected = len(u_list)
        for v in v_list:
            vtype = str(v.get("type", "unknown"))
            violation_types[vtype] = violation_types.get(vtype, 0) + 1
            if len(violation_details) < 10:
                violation_details.append(f"{vtype}: {v.get('description', '')}")
    return {
        "available": True,
        "returncode": proc.returncode,
        "violations": violations,
        "unconnected": unconnected,
        "violation_types": violation_types,
        "violation_details": violation_details,
        "passed": proc.returncode == 0 and violations == 0 and unconnected == 0,
        "report_path": str(report_p),
        "stderr": proc.stderr.strip(),
    }


def export_kicad_pro_constraints(
    min_track_width_mm: float = 0.20,
    min_clearance_mm: float = 0.20,
    min_hole_mm: float = 0.30,
    min_via_diameter_mm: float = 0.40,
) -> str:
    """Return a minimal KiCad 8/9/10 .kicad_pro JSON string setting DRC constraints for fine-geometry boards."""
    payload = {
        "board": {
            "design_settings": {
                "rules": {
                    "min_track_width": round(min(float(min_track_width_mm), 0.20), 4),
                    "min_clearance": round(min(float(min_clearance_mm), 0.20), 4),
                    "min_through_hole_diameter": round(min(float(min_hole_mm), 0.30), 4),
                    "min_via_diameter": round(min(float(min_via_diameter_mm), 0.40), 4),
                }
            }
        }
    }
    return json.dumps(payload, indent=2) + "\n"
