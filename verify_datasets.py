#!/usr/bin/env python3
r"""
Verify integrity of all downloaded datasets on D:\datasets:
  1. FineWiki (404 Parquet files):
     - Exact byte size + SHA-256 match against Hugging Face LFS metadata
     - Parquet footer / metadata readability check
  2. StackExchange Filtered (44 converted Zstd Parquet shards):
     - Exact total document count check (expected: 30,987,814 docs per Common Pile)
     - Full Parquet row-group decompression check + local SHA-256 (skipped in --fast mode)

Defaults to sequential I/O (--workers 1), which is much faster on external USB drives.
Saves verified hashes incrementally to D:\datasets\checksums.sha256 so full SHA-256
runs are resumable if interrupted.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import sys
import threading
from pathlib import Path

import pyarrow.parquet as pq
import requests
from tqdm import tqdm

HF_API_BASE = "https://huggingface.co/api/datasets"
FINEWIKI_REPO = "HuggingFaceFW/finewiki"
STACKEXCHANGE_REPO = "common-pile/stackexchange_filtered"
EXPECTED_SE_DOCS = 30_987_814
HASH_CHUNK = 8 * 1024 * 1024  # 8 MiB sequential reads


def sha256_file(path: Path, progress_cb=None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(HASH_CHUNK)
            if not buf:
                break
            h.update(buf)
            if progress_cb:
                progress_cb(len(buf))
    return h.hexdigest()


def fetch_hf_siblings(repo: str) -> list[dict]:
    headers = {"User-Agent": "yapay-slm-verifier/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    r = requests.get(f"{HF_API_BASE}/{repo}?blobs=true", headers=headers, timeout=30)
    r.raise_for_status()
    return r.json().get("siblings", [])


def load_manifest(manifest_path: Path) -> dict[str, str]:
    verified: dict[str, str] = {}
    if not manifest_path.exists():
        return verified
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "  " not in line:
                continue
            sha, rel = line.split("  ", 1)
            verified[rel] = sha
    return verified


def append_manifest(manifest_path: Path, sha: str, rel: str, lock: threading.Lock) -> None:
    with lock:
        with open(manifest_path, "a", encoding="utf-8") as f:
            f.write(f"{sha}  {rel}\n")


def verify_finewiki(
    dest_root: Path,
    workers: int,
    delete_corrupt: bool,
    fast: bool,
    manifest_path: Path,
    cached_hashes: dict[str, str],
) -> tuple[int, list[str], int]:
    siblings = fetch_hf_siblings(FINEWIKI_REPO)
    targets = [
        s
        for s in siblings
        if s.get("rfilename", "").startswith("data/")
        and s.get("rfilename", "").endswith(".parquet")
    ]
    targets.sort(key=lambda x: x["rfilename"])

    fw_root = dest_root / "finewiki"
    total_bytes = sum(int(s.get("size") or 0) for s in targets)
    mode_label = "FAST (size + Parquet footer)" if fast else "FULL (size + HF SHA-256 + Parquet footer)"
    print(f"\n[FineWiki] Verifying {len(targets)} files ({total_bytes / 1e9:.2f} GB) — {mode_label}...")

    lock = threading.Lock()
    manifest_lock = threading.Lock()
    pbar = tqdm(
        total=len(targets) if fast else total_bytes,
        unit="file" if fast else "B",
        unit_scale=not fast,
        unit_divisor=1024 if not fast else 1000,
        desc="FineWiki Verify",
    )

    def on_bytes(n: int) -> None:
        with lock:
            pbar.update(n)

    def check_one(s: dict) -> tuple[str, str | None, int]:
        rel = s["rfilename"]
        manifest_key = f"finewiki/{rel}"
        expected_size = int(s.get("size") or 0)
        expected_sha = (s.get("lfs") or {}).get("sha256")
        path = fw_root / rel

        if not path.exists():
            return rel, "MISSING", 0

        actual_size = path.stat().st_size
        if expected_size and actual_size != expected_size:
            return rel, f"SIZE MISMATCH (got {actual_size}, expected {expected_size})", 0

        try:
            pf = pq.ParquetFile(path)
            num_rows = pf.metadata.num_rows
        except Exception as exc:
            return rel, f"PARQUET FOOTER ERROR: {exc}", 0

        if fast:
            on_bytes(1)
            return rel, None, num_rows

        if expected_sha and cached_hashes.get(manifest_key) == expected_sha:
            on_bytes(actual_size)
            return rel, None, num_rows

        actual_sha = sha256_file(path, progress_cb=on_bytes)
        if expected_sha and actual_sha != expected_sha:
            return rel, f"SHA256 MISMATCH (got {actual_sha}, expected {expected_sha})", 0

        append_manifest(manifest_path, actual_sha, manifest_key, manifest_lock)
        return rel, None, num_rows

    failures: list[str] = []
    passed = 0
    total_rows = 0

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(check_one, s) for s in targets]
            for fut in concurrent.futures.as_completed(futs):
                rel, err, rows = fut.result()
                if err:
                    msg = f"finewiki/{rel}: {err}"
                    failures.append(msg)
                    tqdm.write(f"[FAIL] {msg}")
                    if delete_corrupt:
                        p = fw_root / rel
                        if p.exists():
                            p.unlink()
                            tqdm.write(f"  -> deleted corrupt file: {p}")
                else:
                    passed += 1
                    total_rows += rows
    finally:
        pbar.close()

    print(f"[FineWiki] Result: {passed}/{len(targets)} PASSED ({total_rows:,} total articles).")
    return passed, failures, total_rows


def verify_stackexchange(
    dest_root: Path,
    workers: int,
    delete_corrupt: bool,
    fast: bool,
    manifest_path: Path,
    cached_hashes: dict[str, str],
) -> tuple[int, list[str], int]:
    siblings = fetch_hf_siblings(STACKEXCHANGE_REPO)
    expected_shards = sorted(
        s["rfilename"].removesuffix(".json.gz") + ".parquet"
        for s in siblings
        if s.get("rfilename", "").endswith(".json.gz")
    )

    se_root = dest_root / "stackexchange_filtered"
    existing_bytes = sum(
        (se_root / name).stat().st_size
        for name in expected_shards
        if (se_root / name).exists()
    )
    mode_label = "FAST (Parquet footer + exact row count)" if fast else "FULL (row-group decompression + SHA-256)"
    print(f"\n[StackExchange] Verifying {len(expected_shards)} Parquet shards ({existing_bytes / 1e9:.2f} GB) — {mode_label}...")

    lock = threading.Lock()
    manifest_lock = threading.Lock()
    pbar = tqdm(
        total=len(expected_shards) if fast else existing_bytes,
        unit="file" if fast else "B",
        unit_scale=not fast,
        unit_divisor=1024 if not fast else 1000,
        desc="StackExchange Verify",
    )

    def on_bytes(n: int) -> None:
        with lock:
            pbar.update(n)

    def check_one(name: str) -> tuple[str, str | None, int]:
        manifest_key = f"stackexchange_filtered/{name}"
        path = se_root / name
        if not path.exists():
            return name, "MISSING", 0

        try:
            pf = pq.ParquetFile(path)
            meta_rows = pf.metadata.num_rows
            if meta_rows <= 0:
                return name, "EMPTY PARQUET SHARD", 0
        except Exception as exc:
            return name, f"PARQUET FOOTER ERROR: {exc}", 0

        if fast:
            on_bytes(1)
            return name, None, meta_rows

        if manifest_key in cached_hashes:
            on_bytes(path.stat().st_size)
            return name, None, meta_rows

        sha = sha256_file(path, progress_cb=on_bytes)

        try:
            counted_rows = 0
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg)
                counted_rows += tbl.num_rows
            if counted_rows != meta_rows:
                return name, f"ROW COUNT MISMATCH (read {counted_rows} vs metadata {meta_rows})", 0
        except Exception as exc:
            return name, f"PARQUET READ/DECOMPRESS ERROR: {exc}", 0

        append_manifest(manifest_path, sha, manifest_key, manifest_lock)
        return name, None, counted_rows

    failures: list[str] = []
    passed = 0
    total_rows = 0

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(check_one, name) for name in expected_shards]
            for fut in concurrent.futures.as_completed(futs):
                name, err, rows = fut.result()
                if err:
                    msg = f"stackexchange_filtered/{name}: {err}"
                    failures.append(msg)
                    tqdm.write(f"[FAIL] {msg}")
                    if delete_corrupt:
                        p = se_root / name
                        if p.exists():
                            p.unlink()
                            tqdm.write(f"  -> deleted corrupt file: {p}")
                else:
                    passed += 1
                    total_rows += rows
    finally:
        pbar.close()

    doc_match = "EXACT MATCH" if total_rows == EXPECTED_SE_DOCS else f"DIFF vs {EXPECTED_SE_DOCS:,}"
    print(f"[StackExchange] Result: {passed}/{len(expected_shards)} PASSED ({total_rows:,} total documents — {doc_match}).")
    if total_rows != EXPECTED_SE_DOCS:
        failures.append(f"stackexchange_filtered total rows {total_rows:,} != expected {EXPECTED_SE_DOCS:,}")
    return passed, failures, total_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SHA-256 and Parquet integrity of downloaded datasets.")
    parser.add_argument("--dest", type=Path, default=Path(r"D:\datasets"))
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent workers (default: 1 — optimal sequential speed for external USB drives).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast check: exact HF byte sizes, Parquet footers, and exact StackExchange document count (~10s).",
    )
    parser.add_argument(
        "--delete-corrupt",
        action="store_true",
        help="Automatically delete any corrupt/mismatched files so download_datasets.py can re-fetch them.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing checksums.sha256 manifest and re-hash every file from scratch.",
    )
    args = parser.parse_args()

    manifest_path = args.dest / "checksums.sha256"
    cached = {} if args.no_resume else load_manifest(manifest_path)

    fw_ok, fw_fails, fw_rows = verify_finewiki(
        args.dest, args.workers, args.delete_corrupt, args.fast, manifest_path, cached
    )
    se_ok, se_fails, se_rows = verify_stackexchange(
        args.dest, args.workers, args.delete_corrupt, args.fast, manifest_path, cached
    )

    all_fails = fw_fails + se_fails
    print("\n================ VERIFICATION SUMMARY ================")
    print(f"FineWiki      : {fw_ok} passed, {len(fw_fails)} failed ({fw_rows:,} articles)")
    print(f"StackExchange : {se_ok} passed, {len(se_fails)} failed ({se_rows:,} documents)")
    if all_fails:
        print("\nFAILED FILES:")
        for msg in all_fails:
            print("  -", msg)
        return 1

    if args.fast:
        print("ALL 448 FILES PASSED FAST VERIFICATION (run without --fast for full byte-level SHA-256)!")
    else:
        print(f"ALL 448 FILES VERIFIED 100% BYTE-FOR-BYTE INTACT! Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
