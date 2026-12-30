#!/usr/bin/env python3
r"""
Modular integrity verifier for all datasets registered in datasets_registry.py.

Supports two verification strategies per DatasetSpec:
  - hf_sha256          : Exact byte size + HF LFS SHA-256 + Parquet footer check.
  - parquet_decompress : Parquet footer + full row-group decompression + local SHA-256.

Defaults to sequential I/O (--workers 1) for external HDDs and persists verified
hashes incrementally to <dest>/checksums.sha256 so runs are resumable.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import sys
import threading
from pathlib import Path

import pyarrow.parquet as pq
from tqdm import tqdm

from dataset_utils.config import ENV_VAR, resolve_data_dir
from dataset_utils.hf import RemoteFile, list_hf_files
from dataset_utils.transfer import append_manifest, load_manifest, sha256_file
from datasets_registry import DatasetSpec, resolve_specs


def verify_dataset(
    spec: DatasetSpec,
    files: list[RemoteFile],
    dest_root: Path,
    workers: int,
    fast: bool,
    delete_corrupt: bool,
    manifest_path: Path,
    cached_hashes: dict[str, str],
) -> tuple[int, list[str], int]:
    is_hf_hash = spec.verify_mode == "hf_sha256"
    total_bytes = sum(
        (spec.local_path(dest_root, rf.rfilename).stat().st_size if spec.local_path(dest_root, rf.rfilename).exists() else rf.size)
        for rf in files
    )
    if fast:
        mode_label = "FAST (size + Parquet footer)" if is_hf_hash else "FAST (Parquet footer + row count)"
    else:
        mode_label = "FULL (size + HF SHA-256 + Parquet footer)" if is_hf_hash else "FULL (row-group decompression + SHA-256)"

    print(f"\n[{spec.name}] Verifying {len(files)} files ({total_bytes / 1e9:.2f} GB) [{mode_label}]...")

    lock = threading.Lock()
    manifest_lock = threading.Lock()
    pbar = tqdm(
        total=len(files) if fast else total_bytes,
        unit="file" if fast else "B",
        unit_scale=not fast,
        unit_divisor=1024 if not fast else 1000,
        desc=f"{spec.name} Verify",
    )

    def on_progress(n: int) -> None:
        with lock:
            pbar.update(n)

    def check_one(rf: RemoteFile) -> tuple[str, str | None, int, bool]:
        key = spec.manifest_key(rf.rfilename)
        path = spec.local_path(dest_root, rf.rfilename)

        if not path.exists():
            return key, "MISSING", 0, False

        actual_size = path.stat().st_size
        if is_hf_hash and rf.size and actual_size != rf.size:
            return key, f"SIZE MISMATCH (got {actual_size}, expected {rf.size})", 0, False

        # Skip already-verified files without re-reading Parquet footers or hashing
        if not fast:
            if is_hf_hash and rf.sha256 and cached_hashes.get(key) == rf.sha256:
                on_progress(actual_size)
                return key, None, 0, True
            if not is_hf_hash and key in cached_hashes and actual_size > 0:
                on_progress(actual_size)
                return key, None, 0, True

        num_rows = 0
        pf = None
        if path.suffix.lower() == ".parquet":
            try:
                pf = pq.ParquetFile(path)
                num_rows = pf.metadata.num_rows
                if not is_hf_hash and num_rows <= 0:
                    return key, "EMPTY PARQUET SHARD", 0, False
            except Exception as exc:
                return key, f"PARQUET FOOTER ERROR: {exc}", 0, False

        if fast:
            on_progress(1)
            return key, None, num_rows, False

        if is_hf_hash:
            actual_sha = sha256_file(path, progress_cb=on_progress)
            if rf.sha256 and actual_sha != rf.sha256:
                return key, f"SHA256 MISMATCH (got {actual_sha}, expected {rf.sha256})", 0, False
            append_manifest(manifest_path, actual_sha, key, manifest_lock, cached_hashes)
            return key, None, num_rows, False

        # Locally converted Parquet verification
        actual_sha = sha256_file(path, progress_cb=on_progress)
        if pf is not None:
            try:
                counted = 0
                for rg in range(pf.num_row_groups):
                    counted += pf.read_row_group(rg).num_rows
                if counted != num_rows:
                    return key, f"ROW COUNT MISMATCH (read {counted} vs metadata {num_rows})", 0, False
            except Exception as exc:
                return key, f"PARQUET READ/DECOMPRESS ERROR: {exc}", 0, False

        append_manifest(manifest_path, actual_sha, key, manifest_lock, cached_hashes)
        return key, None, num_rows, False

    failures: list[str] = []
    passed = 0
    cached_count = 0
    total_rows = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(check_one, rf) for rf in files]
            for fut in concurrent.futures.as_completed(futs):
                key, err, rows, from_cache = fut.result()
                if err:
                    msg = f"{key}: {err}"
                    failures.append(msg)
                    tqdm.write(f"[FAIL] {msg}")
                    if delete_corrupt:
                        p = spec.base_dir(dest_root) / key
                        if p.exists():
                            p.unlink()
                            tqdm.write(f"  -> deleted corrupt file: {p}")
                else:
                    passed += 1
                    if from_cache:
                        cached_count += 1
                    total_rows += rows
    finally:
        pbar.close()

    if cached_count == passed and passed > 0:
        print(f"[{spec.name}] Result: {passed}/{len(files)} PASSED (all {cached_count} skipped via checksums.sha256).")
    else:
        cache_note = f", {cached_count} cached" if cached_count else ""
        ref_note = f"; reference: {spec.expected_rows:,}" if (spec.expected_rows and not cached_count) else ""
        rows_note = f", {total_rows:,} newly checked rows" if total_rows else ""
        print(f"[{spec.name}] Result: {passed}/{len(files)} PASSED ({passed - cached_count} verified now{cache_note}{rows_note}{ref_note}).")
    return passed, failures, total_rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 hashes and Parquet integrity for registered datasets."
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help=f"Dataset root folder (overrides {ENV_VAR}, local_config.json, and default D:\\datasets).",
    )
    parser.add_argument(
        "--datasets",
        "--only",
        dest="datasets",
        default="all",
        help="Comma-separated dataset names from datasets_registry.py, or 'all' (default: all default-enabled).",
    )
    parser.add_argument(
        "--subsets",
        "--langs",
        dest="subsets",
        default="",
        help="Optional comma-separated subset/language filter.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent workers (default: 1, sequential reads for external HDDs).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast check: byte sizes, Parquet footers, and row counts only.",
    )
    parser.add_argument(
        "--delete-corrupt",
        action="store_true",
        help="Delete corrupt or mismatched files so download_datasets.py can re-fetch them.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing checksums.sha256 manifest and re-hash every file from scratch.",
    )
    args = parser.parse_args()

    dest_root, dest_source = resolve_data_dir(args.dest)
    specs = resolve_specs(args.datasets)
    subsets = {s.strip() for s in args.subsets.split(",") if s.strip()} or None
    print(f"Dataset root: {dest_root} [{dest_source}]")

    all_fails: list[str] = []
    summary_rows: list[tuple[str, int, int, int]] = []
    total_files = 0
    manifests_used: list[Path] = []

    for spec in specs:
        base_dir = spec.base_dir(dest_root)
        manifest_path = base_dir / "checksums.sha256"
        if manifest_path not in manifests_used:
            manifests_used.append(manifest_path)
        cached = {} if args.no_resume else load_manifest(manifest_path)
        files = spec.select_files(list_hf_files(spec.repo_id), subsets=subsets)
        total_files += len(files)
        passed, fails, rows = verify_dataset(
            spec=spec,
            files=files,
            dest_root=dest_root,
            workers=args.workers,
            fast=args.fast,
            delete_corrupt=args.delete_corrupt,
            manifest_path=manifest_path,
            cached_hashes=cached,
        )
        summary_rows.append((spec.name, passed, len(fails), rows))
        all_fails.extend(fails)

    print("\n================ VERIFICATION SUMMARY ================")
    for name, passed, failed, rows in summary_rows:
        row_info = f" ({rows:,} rows checked)" if rows else " (verified via cache)"
        print(f"  {name:<15}: {passed} passed, {failed} failed{row_info}")
    if all_fails:
        print("\nFAILED FILES:")
        for msg in all_fails:
            print("  -", msg)
        return 1

    if args.fast:
        print(f"ALL {total_files} FILES PASSED FAST VERIFICATION.")
    else:
        manifest_list = ", ".join(str(m) for m in manifests_used)
        print(f"ALL {total_files} FILES VERIFIED 100% INTACT. Manifest: {manifest_list}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
