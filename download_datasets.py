#!/usr/bin/env python3
r"""
Modular, resumable, zero-C-drive-cache dataset downloader.

Datasets are declared in datasets_registry.py. Every completed download checks
exact byte size and (when provided by Hugging Face) SHA-256 before moving out of .part.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import shutil
import sys
import threading
from pathlib import Path

from tqdm import tqdm

from dataset_utils.config import ENV_VAR, resolve_data_dir
from dataset_utils.converters import CONVERTERS, is_valid_parquet
from dataset_utils.hf import RemoteFile, list_hf_files
from dataset_utils.transfer import (
    append_manifest,
    check_free_space,
    download_file_resumable,
    load_manifest,
)
from datasets_registry import DATASET_LIST, DatasetSpec, resolve_specs


def download_dataset(
    spec: DatasetSpec,
    files: list[RemoteFile],
    dest_root: Path,
    workers: int,
    min_free_gb: float,
    keep_raw: bool = False,
    verify_sha256: bool = True,
) -> None:
    base_dir = spec.base_dir(dest_root)
    tmp_root = base_dir / ".tmp" / spec.subdir
    pending: list[RemoteFile] = []
    already_bytes = 0
    total_bytes = sum(f.size for f in files)

    for rf in files:
        dst = spec.local_path(dest_root, rf.rfilename)
        if spec.converter:
            if is_valid_parquet(dst):
                already_bytes += rf.size
                continue
            raw_full = tmp_root / rf.rfilename
            raw_part = raw_full.with_name(raw_full.name + ".part")
            if raw_full.exists() and raw_full.stat().st_size == rf.size:
                already_bytes += rf.size
            elif raw_part.exists():
                already_bytes += min(raw_part.stat().st_size, rf.size)
        else:
            if dst.exists() and (rf.size == 0 or dst.stat().st_size == rf.size):
                already_bytes += rf.size
                continue
            part = dst.with_name(dst.name + ".part")
            if part.exists():
                already_bytes += min(part.stat().st_size, rf.size)
        pending.append(rf)

    print(
        f"\n[{spec.name}] {len(files) - len(pending)}/{len(files)} files already complete "
        f"({already_bytes / 1e9:.2f} / {total_bytes / 1e9:.2f} GB)."
    )
    if not pending:
        print(f"[{spec.name}] Nothing left to download.")
        return

    converter_fn = CONVERTERS[spec.converter] if spec.converter else None
    effective_workers = max(1, min(workers, spec.max_workers))
    lock = threading.Lock()
    manifest_lock = threading.Lock()
    manifest_path = base_dir / "checksums.sha256"
    known_hashes = load_manifest(manifest_path)
    desc = f"{spec.name} (dl+parquet)" if converter_fn else spec.name
    pbar = tqdm(
        total=total_bytes,
        initial=already_bytes,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=desc,
    )

    def on_bytes(n: int) -> None:
        with lock:
            pbar.update(n)

    def worker(rf: RemoteFile) -> str:
        check_free_space(base_dir, min_free_gb)
        dst = spec.local_path(dest_root, rf.rfilename)
        if converter_fn:
            raw_path = tmp_root / rf.rfilename
            download_file_resumable(
                rf, raw_path, progress_cb=on_bytes, verify_sha256=verify_sha256
            )
            rows = converter_fn(raw_path, dst)
            if not keep_raw:
                raw_path.unlink(missing_ok=True)
            tqdm.write(f"[{spec.name}] Converted {dst.name} ({rows:,} rows)")
        else:
            download_file_resumable(
                rf, dst, progress_cb=on_bytes, verify_sha256=verify_sha256
            )
            if verify_sha256 and rf.sha256:
                append_manifest(
                    manifest_path, rf.sha256, spec.manifest_key(rf.rfilename), manifest_lock, known_hashes
                )
        return rf.rfilename

    errors: list[tuple[str, Exception]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as ex:
            future_map = {ex.submit(worker, rf): rf for rf in pending}
            for fut in concurrent.futures.as_completed(future_map):
                rf = future_map[fut]
                try:
                    fut.result()
                except Exception as exc:
                    errors.append((rf.rfilename, exc))
                    tqdm.write(f"[{spec.name} ERROR] {rf.rfilename}: {exc}")
    finally:
        pbar.close()

    if errors:
        raise RuntimeError(f"{spec.name} finished with {len(errors)} error(s). Re-run to resume.")
    print(f"[{spec.name}] Complete. Saved in {base_dir / spec.subdir}")


def print_registry() -> None:
    print("Registered datasets (edit datasets_registry.py to add more):\n")
    for spec in DATASET_LIST:
        default_tag = "default" if spec.default_enabled else "opt-in"
        conv_tag = spec.converter or "passthrough"
        print(f"  {spec.name:<18} [{default_tag:<7}] ({conv_tag})  {spec.repo_id}")
        print(f"    -> {spec.description}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Modular resumable downloader for registered LLM pretraining datasets."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all datasets registered in datasets_registry.py and exit.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help=f"Destination root folder (overrides {ENV_VAR}, local_config.json, and default D:\\datasets).",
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
        help="Optional comma-separated subset/language filter for datasets with subset_depth (e.g. 'en,tr').",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Max concurrent workers (capped per dataset by DatasetSpec.max_workers; default: 4).",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=20.0,
        help="Stop safely if free disk space drops below this many GiB (default: 20).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of files per dataset (useful for smoke tests).",
    )
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep raw downloaded files after Parquet conversion.",
    )
    parser.add_argument(
        "--no-sha256",
        action="store_true",
        help="Skip inline SHA-256 verification during download (not recommended).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show planned files, sizes, and free disk space without downloading.",
    )
    args = parser.parse_args()

    if args.list:
        print_registry()
        return 0

    specs = resolve_specs(args.datasets)
    subsets = {s.strip() for s in args.subsets.split(",") if s.strip()} or None

    dest_root, dest_source = resolve_data_dir(args.dest)
    dest_root.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(dest_root).free / (1024**3)

    plan: list[tuple[DatasetSpec, list[RemoteFile]]] = []
    total_gb = 0.0
    print(f"Destination : {dest_root} [{dest_source}] ({free_gib:.2f} GiB free)")
    for spec in specs:
        all_files = list_hf_files(spec.repo_id)
        files = spec.select_files(all_files, subsets=subsets, limit=args.limit)
        size_gb = sum(f.size for f in files) / 1e9
        total_gb += size_gb
        conv_note = f" -> Parquet via {spec.converter}" if spec.converter else ""
        sub_note = f" [{','.join(sorted(subsets))}]" if (subsets and spec.subset_depth is not None) else ""
        print(f"  {spec.name:<15}: {len(files)} files ({size_gb:.2f} GB){conv_note}{sub_note}")
        plan.append((spec, files))

    print(f"Planned source volume: {total_gb:.2f} GB")

    if args.dry_run:
        print("\nDry run complete. Remove --dry-run to begin downloading.")
        return 0

    for spec, files in plan:
        download_dataset(
            spec=spec,
            files=files,
            dest_root=dest_root,
            workers=args.workers,
            min_free_gb=args.min_free_gb,
            keep_raw=args.keep_raw,
            verify_sha256=not args.no_sha256,
        )

    print("\nAll requested datasets finished successfully.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user. Re-run the same command anytime to resume.")
        sys.exit(130)
