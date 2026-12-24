#!/usr/bin/env python3
"""Install planar_magnetics_plugin into KiCad 8/9/10 user scripting/plugins directory."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


def default_kicad_plugin_dir(version: str = "10.0") -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Documents" / "KiCad" / version / "scripting" / "plugins"
    if sys.platform == "win32":
        return Path.home() / "Documents" / "KiCad" / version / "scripting" / "plugins"
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return xdg_data / "kicad" / version / "scripting" / "plugins"


def install_plugin(target_dir: Path, symlink: bool = False, dry_run: bool = False) -> Path:
    src = Path(__file__).resolve().parent / "planar_magnetics_plugin"
    if not src.is_dir():
        raise FileNotFoundError(f"Plugin package not found at {src}")
    dest = target_dir / "planar_magnetics_plugin"
    if dry_run:
        print(f"[dry-run] Would install {src} -> {dest} (symlink={symlink})")
        return dest

    target_dir.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        if dest.is_symlink() or dest.is_file():
            dest.unlink()
        else:
            shutil.rmtree(dest)

    if symlink:
        dest.symlink_to(src, target_is_directory=True)
    else:
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    print(f"Installed planar_magnetics_plugin -> {dest}")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Install Planar Magnetics KiCad Action Plugin")
    parser.add_argument("--kicad-version", default="10.0", help="KiCad version folder (e.g. 8.0, 9.0, 10.0)")
    parser.add_argument("--target-dir", default=None, help="Explicit target scripting/plugins directory")
    parser.add_argument("--symlink", action="store_true", help="Create a symlink instead of copying files")
    parser.add_argument("--dry-run", action="store_true", help="Print install path without modifying disk")
    args = parser.parse_args()

    target = Path(args.target_dir) if args.target_dir else default_kicad_plugin_dir(args.kicad_version)
    install_plugin(target, symlink=args.symlink, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
