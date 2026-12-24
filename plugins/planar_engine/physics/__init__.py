from .winding_loss import (
    dowell_fr,
    compute_transformer_winding_loss,
    compute_spiral_ac_resistance,
    via_array_resistance,
)
from .core_loss import steinmetz_pv, igse_k_i, igse_pv_waveform, compute_core_loss
from .inductance import (
    compute_magnetizing_inductance,
    compute_leakage_inductance,
    compute_spiral_inductance_wheeler,
    compute_spiral_inductance_greenhouse,
)
from .capacitance import (
    compute_transformer_capacitances,
    compute_spiral_capacitance,
    mil_std_461_cm_emi,
)
from .vias import (
    ViaAuditReport,
    ViaDesignError,
    ViaIssue,
    ViaPhysicsResult,
    audit_spiral_vias,
    audit_transformer_vias,
    audit_vias,
    compute_via_bank_physics,
    effective_via_pad_m,
    min_via_pitch_m,
    via_bank_inductance_h,
)
from .mutual_inductance import (
    MutualInductanceResult,
    coil_pair_mutual_inductance,
    compute_mutual_matrices,
    compute_grid_mutual_matrix,
)
from .analyzer import analyze_transformer, analyze_spiral, DesignReport

__all__ = [
    "dowell_fr",
    "compute_transformer_winding_loss",
    "compute_spiral_ac_resistance",
    "via_array_resistance",
    "steinmetz_pv",
    "igse_k_i",
    "igse_pv_waveform",
    "compute_core_loss",
    "compute_magnetizing_inductance",
    "compute_leakage_inductance",
    "compute_spiral_inductance_wheeler",
    "compute_spiral_inductance_greenhouse",
    "compute_transformer_capacitances",
    "compute_spiral_capacitance",
    "mil_std_461_cm_emi",
    "ViaAuditReport",
    "ViaDesignError",
    "ViaIssue",
    "ViaPhysicsResult",
    "audit_spiral_vias",
    "audit_transformer_vias",
    "audit_vias",
    "compute_via_bank_physics",
    "effective_via_pad_m",
    "min_via_pitch_m",
    "via_bank_inductance_h",
    "analyze_transformer",
    "analyze_spiral",
    "DesignReport",
    "MutualInductanceResult",
    "coil_pair_mutual_inductance",
    "compute_mutual_matrices",
    "compute_grid_mutual_matrix",
]
