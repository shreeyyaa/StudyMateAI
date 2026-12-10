"""Rebuild outputs/studymate_code.zip: the project code the Kaggle notebooks take as an input.

    python scripts/build_code_zip.py [--out PATH]

Contains src/studymate (.py and .css), the run scripts, requirements.txt, pyproject.toml, README.md, the dataset files
under data/processed (if present locally; they are not in Git) and data/samples. No model weights, no library
documents, no secrets. Files sit under a top-level "studymate_code/" folder, which is what the notebooks look for.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP = "studymate_code"
EXTRA = ["scripts/run_ui.py", "scripts/run_api.py", "data/processed/train.jsonl", "data/processed/val.jsonl",
         "data/processed/split_manifest.json", "data/samples/sample_train.jsonl",
         "requirements.txt", "pyproject.toml", "README.md"]


def collect() -> list[Path]:
    files = [p for p in sorted((ROOT / "src" / "studymate").rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".css")]
    files += [ROOT / f for f in EXTRA if (ROOT / f).is_file()]
    return files


def build(out: Path) -> list[str]:
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in collect():
            z.write(p, f"{TOP}/{p.relative_to(ROOT).as_posix()}")
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        return z.namelist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "studymate_code.zip")
    args = ap.parse_args()
    names = build(args.out)
    missing = [f for f in EXTRA if not (ROOT / f).is_file()]
    print(f"{len(names)} files -> {args.out} ({args.out.stat().st_size:,} bytes, "
          f"sha256 {hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]})")
    if missing:
        print("not present locally, skipped:", ", ".join(missing))


if __name__ == "__main__":
    main()
