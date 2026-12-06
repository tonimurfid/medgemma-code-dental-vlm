"""Bounded, resumable, checksum-verified downloads (standard library only)."""

import hashlib
import json
import time
import urllib.request
from pathlib import Path

USER_AGENT = "panoramic-dataset-prep/1.0"
CHUNK = 8 * 2**20


def file_digest(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def zenodo_md5(api_url, filename, timeout=180, attempts=3, log=print):
    """MD5 and size of one Zenodo file; slow API responses are common, so bounded retries."""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(api_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                record = json.load(response)
            for entry in record.get("files", []):
                if entry.get("key") == filename:
                    checksum = entry.get("checksum", "")
                    if checksum.startswith("md5:"):
                        return checksum[4:], entry.get("size")
            raise ValueError(f"Zenodo record has no md5 for {filename}")
        except ValueError:
            raise
        except Exception as error:
            last_error = error
            log(f"[fetch] Zenodo lookup attempt {attempt}/{attempts} failed: {type(error).__name__}: {error}")
            if attempt < attempts:
                time.sleep(15 * attempt)
    raise RuntimeError(f"Zenodo API unavailable after {attempts} attempts") from last_error


def download(url, dest: Path, expected_size=None, attempts=4, timeout=120, log=print):
    """Download with HTTP Range resume; at most ``attempts`` tries, then raise."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if expected_size and dest.exists() and dest.stat().st_size == expected_size:
        log(f"[fetch] {dest.name}: already complete ({expected_size} bytes)")
        return dest
    partial = dest.with_suffix(dest.suffix + ".part")
    last_error = None
    for attempt in range(1, attempts + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if offset and response.status != 206:
                    offset = 0  # server ignored Range: restart cleanly
                mode = "ab" if offset else "wb"
                total = response.length + offset if response.length is not None else None
                done, started, last_report = offset, time.time(), 0.0
                with open(partial, mode) as handle:
                    for block in iter(lambda: response.read(CHUNK), b""):
                        handle.write(block)
                        done += len(block)
                        if time.time() - last_report > 30:
                            rate = (done - offset) / max(time.time() - started, 1e-6) / 2**20
                            of = f"/{total / 2**20:.0f}" if total else ""
                            log(f"[fetch] {dest.name}: {done / 2**20:.0f}{of} MiB ({rate:.1f} MiB/s)")
                            last_report = time.time()
            if expected_size and partial.stat().st_size != expected_size:
                raise IOError(f"size {partial.stat().st_size} != expected {expected_size}")
            partial.replace(dest)
            log(f"[fetch] {dest.name}: done ({dest.stat().st_size} bytes)")
            return dest
        except Exception as error:  # network errors are retried a bounded number of times
            last_error = error
            log(f"[fetch] {dest.name}: attempt {attempt}/{attempts} failed: {type(error).__name__}: {error}")
            if attempt < attempts:
                time.sleep(min(60, 5 * 2 ** (attempt - 1)))
    raise RuntimeError(f"Download failed after {attempts} attempts: {url}") from last_error


def verify(path, sha256=None, md5=None):
    result = {"sha256": file_digest(path, "sha256")}
    if sha256 and result["sha256"] != sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: {result['sha256']} != {sha256}")
    if md5:
        result["md5"] = file_digest(path, "md5")
        if result["md5"] != md5:
            raise ValueError(f"MD5 mismatch for {path}: {result['md5']} != {md5}")
    result["verified"] = bool(sha256 or md5)
    return result


def rclone_copyto(local, remote, attempts=3, log=print):
    """Upload one file with rclone; raises with rclone's stderr (credentials scrubbed) on failure."""
    import os
    import shutil
    import subprocess

    if shutil.which("rclone") is None:
        raise RuntimeError("rclone is not installed on this machine")
    secrets = [v for k, v in os.environ.items() if k.startswith("RCLONE_CONFIG_") and len(v) > 8]
    last = ""
    for attempt in range(1, attempts + 1):
        result = subprocess.run(["rclone", "copyto", str(local), remote, "--retries", "3",
                                 "--low-level-retries", "5"], capture_output=True, text=True)
        if result.returncode == 0:
            return
        text = " ".join((result.stderr or result.stdout).split())
        last = text if len(text) <= 900 else text[:450] + " ... " + text[-450:]
        for secret in secrets:
            last = last.replace(secret, "***")
        log(f"[upload] {Path(local).name}: attempt {attempt}/{attempts} rc={result.returncode}: {last}")
        if attempt < attempts:
            time.sleep(10 * attempt)
    raise RuntimeError(f"rclone copyto {Path(local).name} failed after {attempts} attempts: {last}")
