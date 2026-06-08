"""
Download the Donate-a-Cry cleaned corpus into data/datasets/donateacry/.

Source: https://github.com/gveres/donateacry-corpus (folder
donateacry_corpus_cleaned_and_updated_data). License: ODbL — see upstream README.

Uses a sparse git clone, then checks out blobs so WAVs exist on disk.

Train with:
  python ml/train.py --data-dir data/datasets/donateacry
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/gveres/donateacry-corpus.git"
CORPUS_SUBDIR = "donateacry_corpus_cleaned_and_updated_data"


def _run_git(args: list[str], *, cwd: Path | None = None) -> None:
    r = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        msg = r.stderr.strip() or r.stdout.strip() or f"exit {r.returncode}"
        raise RuntimeError(f"git {' '.join(args)} failed: {msg}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    default_out = root / "data" / "datasets" / "donateacry"
    default_tmp = root / "data" / ".tmp_donateacry_clone"

    parser = argparse.ArgumentParser(
        description="Clone Donate-a-Cry cleaned corpus into data/datasets/donateacry"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_out,
        help="Destination directory (class subfolders will be created here)",
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=default_tmp,
        help="Temporary clone directory (removed after success)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing output directory",
    )
    args = parser.parse_args()

    out: Path = args.output.resolve()
    tmp: Path = args.temp_dir.resolve()

    if out.exists():
        if not args.force:
            raise SystemExit(
                f"{out} already exists. Re-run with --force to replace, or pick --output."
            )
        shutil.rmtree(out)

    if tmp.exists():
        shutil.rmtree(tmp)

    try:
        _run_git(
            [
                "clone",
                "--filter=blob:none",
                "--sparse",
                "--depth",
                "1",
                REPO_URL,
                str(tmp),
            ]
        )
        _run_git(
            ["sparse-checkout", "set", CORPUS_SUBDIR],
            cwd=tmp,
        )
        _run_git(
            ["checkout", "HEAD", "--", CORPUS_SUBDIR],
            cwd=tmp,
        )

        src = tmp / CORPUS_SUBDIR
        if not src.is_dir():
            raise RuntimeError(f"Expected {src} after clone")

        shutil.copytree(src, out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)

    n_wav = sum(1 for p in out.rglob("*.wav") if p.is_file())
    subdirs = sorted(p.name for p in out.iterdir() if p.is_dir())
    print(f"Copied Donate-a-Cry corpus to {out}")
    print(f"  Class folders: {', '.join(subdirs)}")
    print(f"  WAV files: {n_wav}")
    print("Train: python ml/train.py --data-dir data/datasets/donateacry")


if __name__ == "__main__":
    main()
