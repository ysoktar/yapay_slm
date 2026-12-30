"""Resumable HTTP Range downloader, SHA-256 hashing, and disk space checks."""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
from pathlib import Path

import requests

from dataset_utils.hf import RemoteFile, make_hf_headers

DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
HASH_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB sequential reads (HDD-friendly)


def sha256_file(path: Path, progress_cb=None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(HASH_CHUNK_SIZE)
            if not buf:
                break
            h.update(buf)
            if progress_cb:
                progress_cb(len(buf))
    return h.hexdigest()


def check_free_space(dest: Path, min_free_gb: float) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(dest).free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Low disk space on {dest}: {free_gb:.2f} GiB free (minimum safety buffer: {min_free_gb:.1f} GiB)."
        )


def load_manifest(manifest_path: Path) -> dict[str, str]:
    verified: dict[str, str] = {}
    if not manifest_path.exists():
        return verified
    with open(manifest_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or "  " not in line:
                continue
            sha, rel = line.split("  ", 1)
            verified[rel] = sha
    return verified


def append_manifest(
    manifest_path: Path,
    sha: str,
    rel: str,
    lock: threading.Lock,
    known: dict[str, str] | None = None,
) -> None:
    with lock:
        if known is not None and known.get(rel) == sha:
            return
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "a", encoding="utf-8") as fh:
            fh.write(f"{sha}  {rel}\n")
        if known is not None:
            known[rel] = sha


def download_file_resumable(
    rf: RemoteFile,
    dest_path: Path,
    progress_cb=None,
    verify_sha256: bool = True,
    max_retries: int = 8,
    timeout: int = 60,
) -> Path:
    """
    Download a RemoteFile to dest_path via a .part file with HTTP Range resume.
    If verify_sha256 is True and rf.sha256 is available, verifies the completed .part
    before atomically renaming it to dest_path; mismatches discard .part and retry.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")

    if dest_path.exists() and (rf.size == 0 or dest_path.stat().st_size == rf.size):
        return dest_path

    session = requests.Session()
    try:
        for attempt in range(1, max_retries + 1):
            existing = part_path.stat().st_size if part_path.exists() else 0
            if rf.size > 0 and existing > rf.size:
                part_path.unlink(missing_ok=True)
                existing = 0

            headers = make_hf_headers()
            if existing > 0 and (rf.size == 0 or existing < rf.size):
                headers["Range"] = f"bytes={existing}-"

            try:
                if not (rf.size > 0 and existing == rf.size):
                    with session.get(rf.url, headers=headers, stream=True, timeout=timeout) as resp:
                        if resp.status_code == 416 and rf.size > 0 and existing == rf.size:
                            pass
                        elif resp.status_code in (429, 500, 502, 503, 504):
                            retry_after = float(resp.headers.get("Retry-After", min(60, 2**attempt)))
                            time.sleep(retry_after)
                            continue
                        else:
                            resp.raise_for_status()
                            if existing > 0 and resp.status_code == 200:
                                existing = 0
                                mode = "wb"
                            else:
                                mode = "ab" if existing > 0 else "wb"

                            with open(part_path, mode) as out:
                                for chunk in resp.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                                    if not chunk:
                                        continue
                                    out.write(chunk)
                                    existing += len(chunk)
                                    if progress_cb:
                                        progress_cb(len(chunk))

                if rf.size > 0 and existing != rf.size:
                    raise IOError(
                        f"Incomplete download for {rf.rfilename}: got {existing} / {rf.size} bytes"
                    )

                if verify_sha256 and rf.sha256:
                    actual_sha = sha256_file(part_path)
                    if actual_sha != rf.sha256:
                        part_path.unlink(missing_ok=True)
                        raise IOError(
                            f"SHA-256 mismatch for {rf.rfilename} (got {actual_sha[:12]}, expected {rf.sha256[:12]})"
                        )

                os.replace(part_path, dest_path)
                return dest_path

            except (requests.RequestException, IOError) as exc:
                if attempt == max_retries:
                    raise RuntimeError(
                        f"Failed downloading {rf.rfilename} after {max_retries} attempts: {exc}"
                    ) from exc
                time.sleep(min(60.0, 2.0**attempt))
    finally:
        session.close()

    raise RuntimeError(f"Unexpected download failure for {rf.rfilename}")
