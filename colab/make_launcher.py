#!/usr/bin/env python3
"""Bundle the ``panoramic`` package into one self-contained script for ``mlctl run``.

The repository is private, so the Colab VM does not clone it: the package travels inside
the uploaded script. Build on the laptop, then run through mlctl, e.g.

    python colab/make_launcher.py -o ~/ml-orchestrator/staging/pano_job.py
    mlctl run ~/ml-orchestrator/staging/pano_job.py --no-drive -- prepare   # CPU, free
    mlctl run ~/ml-orchestrator/staging/pano_job.py --no-drive -- smoke     # CPU, free
    mlctl run ~/ml-orchestrator/staging/pano_job.py --gpu L4 --tmux -- train --model medgemma15 --run-name pano_mg15_s42

Jobs: prepare | smoke | train | evaluate (arguments after the job go to that module).
"""

import argparse
import base64
import io
import subprocess
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

TEMPLATE = Path(__file__).with_name("launcher_template.py")


def bundle():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in sorted((REPO / "panoramic").rglob("*.py")):
            handle.write(path, path.relative_to(REPO))
    return base64.b64encode(buffer.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "panoramic", "colab"],
                               capture_output=True, text=True).stdout.strip()
        commit += "-dirty" if dirty else ""
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "unknown"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = TEMPLATE.read_text(encoding="utf-8").replace("@BUNDLE@", bundle()).replace("@COMMIT@", commit)
    args.output.write_text(text, encoding="utf-8")
    print(f"Wrote {args.output} ({args.output.stat().st_size // 1024} KiB, commit {commit})")


if __name__ == "__main__":
    main()
