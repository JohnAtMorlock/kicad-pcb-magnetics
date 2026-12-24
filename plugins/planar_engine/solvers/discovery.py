"""Portable discovery of optional external solver binaries.

Search order for each tool:
  1. explicit environment variable(s), e.g. ``FASTHENRY_BIN`` (a file, or a directory
     containing the executable),
  2. ``<ancestor>/bin/<name>`` for each ancestor directory of this package and of the
     current working directory (covers a source checkout kept next to a local ``bin/``),
  3. ``~/.local/bin/<name>``,
  4. ``shutil.which(<name>)`` on ``PATH``.

No machine-specific absolute paths are hard-coded.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union


def _expand(value: str, names: Sequence[str]) -> List[Path]:
    p = Path(value).expanduser()
    if p.is_dir():
        return [p / n for n in names]
    if p.name in names or len(names) == 1:
        return [p]
    # A file naming a sibling tool (e.g. FEMM_BIN=.../fmesher): look beside it.
    return [p.parent / n for n in names]


def tool_candidates(names: Union[str, Sequence[str]], env_vars: Sequence[str] = ()) -> List[Path]:
    if isinstance(names, str):
        names = [names]
    cands: List[Path] = []
    for var in env_vars:
        val = os.environ.get(var)
        if val:
            cands.extend(_expand(val, names))
    roots: List[Path] = []
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        roots.extend([start, *start.parents])
    for root in roots:
        for n in names:
            cands.append(root / "bin" / n)
    for n in names:
        cands.append(Path.home() / ".local" / "bin" / n)
    for n in names:
        w = shutil.which(n)
        if w:
            cands.append(Path(w))
    return cands


def find_tool(names: Union[str, Sequence[str]], env_vars: Sequence[str] = ()) -> Optional[str]:
    """Return the first existing executable candidate, or None."""
    seen = set()
    for c in tool_candidates(names, env_vars):
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        try:
            if c.is_file() and os.access(c, os.X_OK):
                return str(c)
        except OSError:
            continue
    return None


__all__ = ["find_tool", "tool_candidates"]
