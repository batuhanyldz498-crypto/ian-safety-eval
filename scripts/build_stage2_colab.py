"""Build a standalone notebook from the tracked notebook and first-party source files."""

import base64
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = "03_stage2_toothfairy3_mirror_tta.ipynb"
FILES = (
    "LICENSE",
    "docs/STAGE2.md",
    "ian_safety/__init__.py",
    "ian_safety/cli.py",
    "ian_safety/geometry.py",
    "ian_safety/metrics.py",
    "ian_safety/roi.py",
    "ian_safety/adapters/__init__.py",
    "ian_safety/adapters/nifti.py",
    "ian_safety/adapters/toothfairy.py",
    "ian_safety/stage2/__init__.py",
    "ian_safety/stage2/cohort.py",
    "ian_safety/stage2/inference.py",
    "ian_safety/stage2/geometry.py",
    "ian_safety/stage2/analysis.py",
    "ian_safety/stage2/run.py",
)


def build():
    nb = json.loads((ROOT / "notebooks" / NOTEBOOK).read_text(encoding="utf-8"))
    files = {filename: (ROOT / filename).read_text(encoding="utf-8") for filename in FILES}
    source = json.dumps(files, sort_keys=True).encode()
    blob = base64.b64encode(zlib.compress(source, 9)).decode()
    sha = hashlib.sha256(source).hexdigest()
    cell = next(c for c in nb["cells"] if c["id"] == "stage2-3")
    cell["metadata"]["cellView"] = "form"
    code = f"""#@title Unpack the included MIT source and research protocol
import base64
import hashlib
import json
import tempfile
import zlib

payload = zlib.decompress(base64.b64decode("{blob}"))
checksum = "{sha}"
if hashlib.sha256(payload).hexdigest() != checksum:
    raise ValueError("Embedded source has changed.")
SOURCE = Path(tempfile.gettempdir()) / ("ian_stage2_" + checksum[:16])
SOURCE.mkdir(exist_ok=True)
for name, content in json.loads(payload).items():
    dest = SOURCE / name
    if not dest.resolve().is_relative_to(SOURCE.resolve()):
        raise ValueError("Invalid source path.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.read_text(encoding="utf-8") != content:
        raise ValueError("Source directory has changed. Use a fresh Colab runtime.")
    if not dest.exists():
        dest.write_text(content, encoding="utf-8")
print("Included protocol", SOURCE / "docs/STAGE2.md")
"""
    cell["source"] = code.splitlines(keepends=True)
    for c in nb["cells"]:
        if c["cell_type"] == "markdown":
            c["source"] = [
                line.replace(
                    "[Stage‑2 protocol](../docs/STAGE2.md)", "included Stage‑2 protocol printed above"
                )
                for line in c["source"]
            ]
    return nb


if __name__ == "__main__":
    out = ROOT / "dist" / NOTEBOOK
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out)
