"""Download the published COde archive and its agreement from Hugging Face.

The archive contains patient-level research data. Files stay under data/ by
default (ignored by Git); this script never uploads or opens their contents.
"""
import argparse
import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

REPO_ID = "zirak-ai/COde"
ARCHIVE = "COde-Dataset.zip"
AGREEMENT = "Data Usage Agreement.pdf"
MAX_UNCOMPRESSED = 100 * 1024**3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_members(archive: zipfile.ZipFile):
    """Validate every path and file type before writing any archive member."""
    members = []
    names = set()
    total = 0
    for member in archive.infolist():
        name = member.filename
        path = PurePosixPath(name)
        if (not name or name.startswith("/") or "\\" in name or "\x00" in name
                or any(part in ("", ".", "..") for part in path.parts)
                or path.is_absolute()):
            raise ValueError(f"Unsafe ZIP entry: {name!r}")
        key = path.as_posix().rstrip("/")
        if key in names:
            raise ValueError(f"Duplicate ZIP entry: {name!r}")
        names.add(key)
        mode = (member.external_attr >> 16) & 0xFFFF
        kind = stat.S_IFMT(mode)
        if kind not in (0, stat.S_IFDIR if member.is_dir() else stat.S_IFREG):
            raise ValueError(f"Unsupported ZIP file type: {name!r}")
        if member.flag_bits & 0x1:
            raise ValueError(f"Encrypted ZIP entry: {name!r}")
        total += member.file_size
        if total > MAX_UNCOMPRESSED:
            raise ValueError("Archive exceeds 100 GiB uncompressed safety limit")
        members.append((member, path))
    if not members:
        raise ValueError("Empty ZIP archive")
    return members


def inspect_archive(zip_path: Path):
    with zipfile.ZipFile(zip_path) as archive:
        members = checked_members(archive)
        extensions = Counter(path.suffix.lower() or "[directory/no extension]"
                             for member, path in members if not member.is_dir())
        roots = Counter(path.parts[0] for _, path in members)
    return {"entries": len(members), "uncompressed_bytes": sum(m.file_size for m, _ in members),
            "top_level": dict(roots.most_common(15)), "extensions": dict(extensions.most_common(20))}


def extract_archive(zip_path: Path, destination: Path):
    if destination.exists():
        raise FileExistsError(f"Refusing to merge into existing extraction: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        members = checked_members(archive)
        with tempfile.TemporaryDirectory(prefix=".code-extract-", dir=destination.parent) as temp:
            root = Path(temp)
            for member, relative in members:
                target = root.joinpath(*relative.parts)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
            root.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--revision", default="main", help="Dataset revision/commit; resolved SHA is saved")
    parser.add_argument("--agreement-only", action="store_true", help="Download only the agreement PDF first")
    parser.add_argument("--extract", action="store_true", help="Safely extract ZIP into OUT/extracted")
    args = parser.parse_args()
    if args.agreement_only and args.extract:
        parser.error("--extract requires downloading the archive")

    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().dataset_info(REPO_ID, revision=args.revision)
    revision = info.sha
    args.out.mkdir(parents=True, exist_ok=True)
    names = [AGREEMENT] if args.agreement_only else [AGREEMENT, ARCHIVE]
    paths = {}
    for name in names:
        path = Path(hf_hub_download(repo_id=REPO_ID, filename=name, repo_type="dataset",
                                    revision=revision, local_dir=args.out))
        paths[name] = {"path": str(path.resolve()), "bytes": path.stat().st_size,
                       "sha256": sha256(path)}
    manifest = {"repo": REPO_ID, "revision": revision, "files": paths}
    if not args.agreement_only:
        archive_path = Path(paths[ARCHIVE]["path"])
        manifest["archive_summary"] = inspect_archive(archive_path)
        if args.extract:
            destination = args.out / "extracted"
            extract_archive(archive_path, destination)
            manifest["extracted_to"] = str(destination.resolve())
    output = args.out / "download_manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Read {args.out / AGREEMENT} before using patient data. No consent/terms were accepted by this script.")


if __name__ == "__main__":
    main()
