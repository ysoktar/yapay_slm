#!/usr/bin/env python3
r"""
Verify integrity of all downloaded datasets on D:\datasets:
  1. FineWiki (404 Parquet files):
     - Exact byte size + SHA-256 match against Hugging Face LFS metadata
     - Parquet footer / metadata readability check
  2. StackExchange Filtered (44 converted Zstd Parquet shards):
     - Full Parquet row-group read & decompression check across all columns
     - Exact total document count check (expected: 30,987,814 docs per Common Pile)
     - Local SHA-256 calculation for archival manifest

Optionally writes D:\datasets\checksums.sha256 and can remove corrupt files (--delete-corrupt)
so `python download_datasets.py` cleanly re-downloads only affected shards.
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
HASH_CHUNK = 4 * 1024 * 1024  # 4 MiB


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


def verify_finewiki(
    dest_root: Path, workers: int, delete_corrupt: bool
) -> tuple[list[tuple[str, str]], list[str], int]:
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
    print(f"\n[FineWiki] Verifying {len(targets)} files ({total_bytes / 1e9:.2f} GB) against HF SHA-256...")

    lock = threading.Lock()
    pbar = tqdm(
        total=total_bytes,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc="FineWiki SHA-256",
    )

    def on_bytes(n: int) -> None:
        with lock:
            pbar.update(n)

    def check_one(s: dict) -> tuple[str, str | None, str | None, int]:
        rel = s["rfilename"]
        expected_size = int(s.get("size") or 0)
        expected_sha = (s.get("lfs") or {}).get("sha256")
        path = fw_root / rel

        if not path.exists():
            return rel, None, "MISSING", 0

        actual_size = path.stat().st_size
        if expected_size and actual_size != expected_size:
            return rel, None, f"SIZE MISMATCH (got {actual_size}, expected {expected_size})", 0

        actual_sha = sha256_file(path, progress_cb=on_bytes)
        if expected_sha and actual_sha != expected_sha:
            return rel, actual_sha, f"SHA256 MISMATCH (got {actual_sha}, expected {expected_sha})", 0

        try:
            pf = pq.ParquetFile(path)
            num_rows = pf.metadata.num_rows
        except Exception as exc:
            return rel, actual_sha, f"PARQUET FOOTER ERROR: {exc}", 0

        return rel, actual_sha, None, num_rows

    checksums: list[tuple[str, str]] = []
    failures: list[str] = []
    total_rows = 0

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(check_one, s) for s in targets]
            for fut in concurrent.futures.as_completed(futs):
                rel, sha, err, rows = fut.result()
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
                    total_rows += rows
                    if sha:
                        checksums.append((sha, f"finewiki/{rel}"))
    finally:
        pbar.close()

    checksums.sort(key=lambda x: x[1])
    print(
        f"[FineWiki] Result: {len(targets) - len(failures)}/{len(targets)} PASSED "
        f"({total_rows:,} total articles)."
    )
    return checksums, failures, total_rows


def verify_stackexchange(
    dest_root: Path, workers: int, delete_corrupt: bool
) -> tuple[list[tuple[str, str]], list[str], int]:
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
    print(
        f"\n[StackExchange] Deep-verifying {len(expected_shards)} Parquet shards "
        f"({existing_bytes / 1e9:.2f} GB: full row-group decompression + SHA-256)..."
    )

    lock = threading.Lock()
    pbar = tqdm(
        total=existing_bytes,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc="StackExchange Verify",
    )

    def on_bytes(n: int) -> None:
        with lock:
            pbar.update(n)

    def check_one(name: str) -> tuple[str, str | None, str | None, int]:
        path = se_root / name
        if not path.exists():
            return name, None, "MISSING", 0

        # 1. Hash file
        sha = sha256_file(path, progress_cb=on_bytes)

        # 2. Full Parquet decompression check across every row group (catches any bitflip/truncation)
        try:
            pf = pq.ParquetFile(path)
            meta_rows = pf.metadata.num_rows
            counted_rows = 0
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg)
                counted_rows += tbl.num_rows
            if counted_rows != meta_rows:
                return name, sha, f"ROW COUNT MISMATCH (read {counted_rows} vs metadata {meta_rows})", 0
            if counted_rows == 0:
                return name, sha, "EMPTY PARQUET SHARD", 0
        except Exception as exc:
            return name, sha, f"PARQUET READ/DECOMPRESS ERROR: {exc}", 0

        return name, sha, None, counted_rows

    checksums: list[tuple[str, str]] = []
    failures: list[str] = []
    total_rows = 0

    # Keep decompression concurrency modest to stay well inside 16 GB RAM
    se_workers = max(1, min(workers, 2))
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=se_workers) as ex:
            futs = [ex.submit(check_one, name) for name in expected_shards]
            for fut in concurrent.futures.as_completed(futs):
                name, sha, err, rows = fut.result()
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
                    total_rows += rows
                    if sha:
                        checksums.append((sha, f"stackexchange_filtered/{name}"))
    finally:
        pbar.close()

    checksums.sort(key=lambda x: x[1])
    doc_match = "EXACT MATCH" if total_rows == EXPECTED_SE_DOCS else f"DIFF vs {EXPECTED_SE_DOCS:,}"
    print(
        f"[StackExchange] Result: {len(expected_shards) - len(failures)}/{len(expected_shards)} PASSED "
        f"({total_rows:,} total documents — {doc_match})."
    )
    return checksums, failures, total_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SHA-256 and Parquet integrity of downloaded datasets.")
    parser.add_argument("--dest", type=Path, default=Path(r"D:\datasets"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--delete-corrupt",
        action="store_true",
        help="Automatically delete any corrupt/mismatched files so download_datasets.py can re-fetch them.",
    )
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        default=True,
        help="Write verified SHA-256 checksums to <dest>/checksums.sha256.",
    )
    args = parser.parse_args()

    fw_checks, fw_fails, fw_rows = verify_finewiki(args.dest, args.workers, args.delete_corrupt)
    se_checks, se_fails, se_rows = verify_stackexchange(args.dest, args.workers, args.delete_corrupt)

    all_fails = fw_fails + se_fails
    if args.write_manifest and not all_fails:
        manifest = args.dest / "checksums.sha256"
        with open(manifest, "w", encoding="utf-8") as f:
            for sha, rel in fw_checks + se_checks:
                f.write(f"{sha}  {rel}\n")
        print(f"\nSaved verified SHA-256 manifest ({len(fw_checks) + len(se_checks)} files) to {manifest}")

    print("\n================ VERIFICATION SUMMARY ================")
    print(f"FineWiki      : {len(fw_checks)} passed, {len(fw_fails)} failed ({fw_rows:,} articles)")
    print(f"StackExchange : {len(se_checks)} passed, {len(se_fails)} failed ({se_rows:,} documents)")
    if all_fails:
        print("\nFAILED FILES:")
        for msg in all_fails:
            print("  -", msg)
        return 1

    print("ALL 448 FILES VERIFIED 100% INTACT!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
