"""Write SYNTHETIC DEMONSTRATION scenes in EMIT L2A and Landsat C2 L2 formats to dataset/demo/.

Use them to try the satellite workflow (upload, masks, AOI, georeferenced export, indices) without downloading data.
They are NOT real observations. Usage (from backend/):  python scripts/make_demo_scenes.py
"""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core import config  # noqa: E402
from app.utils.demo_scenes import write_emit_demo, write_landsat_demo  # noqa: E402

out = config.DATASET_DIR / "demo"
rfl, msk, _ = write_emit_demo(out / "emit")
ls = write_landsat_demo(out / "landsat")
zp = out / "landsat_demo_synthetic.zip"
with zipfile.ZipFile(zp, "w") as z:
    for p in ls.iterdir():
        z.write(p, p.name)
print(f"EMIT demo (upload both files together): {rfl}\n                                         {msk}")
print(f"Landsat demo (upload the zip):           {zp}")
print("These files are SYNTHETIC DEMONSTRATION DATA, not real observations.")
