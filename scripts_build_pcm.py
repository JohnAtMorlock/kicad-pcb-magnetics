#!/usr/bin/env python3
"""Build the unified KiCad 10 PCM package (dist_pcm/planar_magnetics_pcm.zip).

Syncs src/planar_mag -> plugins/planar_mag and planar_engine -> plugins/planar_engine,
then packages metadata.json and plugins/ into dist_pcm/planar_magnetics_pcm.zip.
"""
from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build_pcm(out_path: Path | None = None) -> Path:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.log", ".pytest_cache")

    for src_rel, dst_rel in [
        ("src/planar_mag", "plugins/planar_mag"),
        ("planar_engine", "plugins/planar_engine"),
    ]:
        src = ROOT / src_rel
        dst = ROOT / dst_rel
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=ignore)

    dist_dir = ROOT / "dist_pcm"
    if out_path is None:
        shutil.rmtree(dist_dir, ignore_errors=True)
        dist_dir.mkdir(parents=True, exist_ok=True)
        out_path = dist_dir / "planar_magnetics_pcm.zip"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(ROOT / "metadata.json", "metadata.json")
        plugins_dir = ROOT / "plugins"
        for root, dirs, files in os.walk(plugins_dir):
            dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".pytest_cache"))
            for fname in sorted(files):
                if fname.endswith((".pyc", ".pyo", ".log")):
                    continue
                full = Path(root) / fname
                rel = full.relative_to(ROOT).as_posix()
                zf.write(full, rel)

    print(f"{out_path} ({out_path.stat().st_size} bytes)")
    return out_path


if __name__ == "__main__":
    build_pcm()
