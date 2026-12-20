#!/usr/bin/env python3
"""Build a KiCad PCM archive: metadata.json + plugins/ (self-contained, includes the planar_mag package)."""
import os
import shutil
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
# keep the bundled package identical to src/planar_mag
shutil.rmtree(os.path.join("plugins", "planar_mag"), ignore_errors=True)
shutil.copytree(os.path.join("src", "planar_mag"), os.path.join("plugins", "planar_mag"),
                ignore=shutil.ignore_patterns("__pycache__", "*.log"))
shutil.rmtree("dist_pcm", ignore_errors=True)
os.makedirs("dist_pcm")
out = os.path.join("dist_pcm", "planar_magnetics_pcm.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write("metadata.json", "metadata.json")
    for root, dirs, files in os.walk("plugins"):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if f.endswith(".log"):
                continue
            full = os.path.join(root, f)
            z.write(full, full)
print(out)
