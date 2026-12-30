#!/usr/bin/env python3
r"""
Resumable, zero-C-drive-cache downloader for LLM pretraining datasets:
  1. HuggingFaceFW/finewiki (Parquet, all 325 languages, ~198.4 GB)
  2. common-pile/stackexchange_filtered (.json.gz -> Zstd Parquet, ~35-40 GB)

All downloads, temporary files, and outputs live strictly under --dest (default: D:\datasets).
Safe to interrupt (Ctrl+C) and re-run at any time; completed files are skipped and
partial files resume via HTTP Range requests.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from tqdm import tqdm

HF_API_BASE = "https://huggingface.co/api/datasets"
HF_RESOLVE_BASE = "https://huggingface.co/datasets"

FINEWIKI_REPO = "HuggingFaceFW/finewiki"
STACKEXCHANGE_REPO = "common-pile/stackexchange_filtered"

SE_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("text", pa.string()),
        ("source", pa.string()),
        ("created", pa.string()),
        ("added", pa.string()),
        ("site", pa.string()),
        ("url", pa.string()),
        ("license", pa.string()),
        ("metadata_json", pa.string()),
    ]
)

USER_AGENT = "yapay-slm-downloader/1.0"
CHUNK_SIZE = 1024 * 1024  # 1 MiB
SE_BATCH_ROWS = 20_000


@dataclass(frozen=True)
class RemoteFile:
    repo: str
    rfilename: str
    size: int

    @property
    def url(self) -> str:
        return f"{HF_RESOLVE_BASE}/{self.repo}/resolve/main/{self.rfilename}"


def make_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    if extra:
        headers.update(extra)
    return headers


def list_repo_files(repo: str) -> list[RemoteFile]:
    url = f"{HF_API_BASE}/{repo}?blobs=true"
    resp = requests.get(url, headers=make_headers(), timeout=30)
    resp.raise_for_status()
    data = resp.json()
    files: list[RemoteFile] = []
    for s in data.get("siblings", []):
        rfilename = s.get("rfilename", "")
        size = int(s.get("size") or 0)
        if rfilename:
            files.append(RemoteFile(repo=repo, rfilename=rfilename, size=size))
    return files


def check_free_space(dest: Path, min_free_gb: float) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(dest).free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Low disk space on {dest}: {free_gb:.2f} GB free (minimum safety buffer: {min_free_gb:.1f} GB)."
        )


def is_valid_parquet(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        pf = pq.ParquetFile(path)
        return pf.metadata is not None and pf.metadata.num_rows >= 0
    except Exception:
        return False


def download_file_resumable(
    rf: RemoteFile,
    dest_path: Path,
    progress_cb=None,
    max_retries: int = 8,
    timeout: int = 60,
) -> Path:
    """Download a remote file to dest_path using a .part file with HTTP Range resume."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")

    # Already complete?
    if dest_path.exists() and (rf.size == 0 or dest_path.stat().st_size == rf.size):
        return dest_path

    session = requests.Session()
    try:
        for attempt in range(1, max_retries + 1):
            existing = part_path.stat().st_size if part_path.exists() else 0
            if rf.size > 0 and existing > rf.size:
                part_path.unlink(missing_ok=True)
                existing = 0

            if rf.size > 0 and existing == rf.size:
                os.replace(part_path, dest_path)
                return dest_path

            headers = make_headers()
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            try:
                with session.get(rf.url, headers=headers, stream=True, timeout=timeout) as r:
                    if r.status_code == 416 and rf.size > 0 and existing == rf.size:
                        os.replace(part_path, dest_path)
                        return dest_path

                    if r.status_code in (429, 500, 502, 503, 504):
                        retry_after = float(r.headers.get("Retry-After", min(60, 2**attempt)))
                        time.sleep(retry_after)
                        continue

                    r.raise_for_status()

                    # If server ignored Range and returned 200, restart from 0
                    if existing > 0 and r.status_code == 200:
                        existing = 0
                        mode = "wb"
                    else:
                        mode = "ab" if existing > 0 else "wb"

                    with open(part_path, mode) as f:
                        for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                            if not chunk:
                                continue
                            f.write(chunk)
                            existing += len(chunk)
                            if progress_cb:
                                progress_cb(len(chunk))

                if rf.size > 0 and existing != rf.size:
                    raise IOError(
                        f"Incomplete download for {rf.rfilename}: got {existing} / {rf.size} bytes"
                    )

                os.replace(part_path, dest_path)
                return dest_path

            except (requests.RequestException, IOError) as exc:
                if attempt == max_retries:
                    raise RuntimeError(
                        f"Failed downloading {rf.rfilename} after {max_retries} attempts: {exc}"
                    ) from exc
                backoff = min(60.0, 2.0**attempt)
                time.sleep(backoff)
    finally:
        session.close()

    raise RuntimeError(f"Unexpected download failure for {rf.rfilename}")


def convert_se_jsongz_to_parquet(src_gz: Path, dst_parquet: Path) -> int:
    """Stream-convert a Common Pile StackExchange .json.gz shard to Zstd Parquet."""
    dst_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = dst_parquet.with_name(dst_parquet.name + ".part")

    cols: dict[str, list[str | None]] = {field.name: [] for field in SE_SCHEMA}
    total_rows = 0

    def flush(writer: pq.ParquetWriter) -> None:
        if not cols["text"]:
            return
        table = pa.table(cols, schema=SE_SCHEMA)
        writer.write_table(table)
        for lst in cols.values():
            lst.clear()

    with pq.ParquetWriter(
        tmp_parquet,
        SE_SCHEMA,
        compression="zstd",
        compression_level=3,
        use_dictionary=True,
    ) as writer:
        with gzip.open(src_gz, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                meta = rec.get("metadata")
                if not isinstance(meta, dict):
                    meta = {}

                cols["id"].append(str(rec["id"]) if rec.get("id") is not None else None)
                cols["text"].append(rec.get("text") if isinstance(rec.get("text"), str) else "")
                cols["source"].append(rec.get("source") if isinstance(rec.get("source"), str) else None)
                cols["created"].append(rec.get("created") if isinstance(rec.get("created"), str) else None)
                cols["added"].append(rec.get("added") if isinstance(rec.get("added"), str) else None)
                cols["site"].append(meta.get("site") if isinstance(meta.get("site"), str) else None)
                cols["url"].append(meta.get("url") if isinstance(meta.get("url"), str) else None)
                cols["license"].append(meta.get("license") if isinstance(meta.get("license"), str) else None)
                cols["metadata_json"].append(json.dumps(meta, ensure_ascii=False))
                total_rows += 1

                if len(cols["text"]) >= SE_BATCH_ROWS:
                    flush(writer)

            flush(writer)

    if not is_valid_parquet(tmp_parquet):
        tmp_parquet.unlink(missing_ok=True)
        raise RuntimeError(f"Generated Parquet failed validation: {tmp_parquet}")

    os.replace(tmp_parquet, dst_parquet)
    return total_rows


def select_finewiki_files(
    all_files: Iterable[RemoteFile], langs: set[str] | None
) -> list[RemoteFile]:
    selected: list[RemoteFile] = []
    for rf in all_files:
        if not (rf.rfilename.startswith("data/") and rf.rfilename.endswith(".parquet")):
            continue
        if langs:
            parts = rf.rfilename.split("/")
            lang_dir = parts[1] if len(parts) > 1 else ""
            # Match either "enwiki" or "en"
            short = lang_dir[:-4] if lang_dir.endswith("wiki") else lang_dir
            if lang_dir not in langs and short not in langs:
                continue
        selected.append(rf)
    # Download smaller files first or keep deterministic order
    selected.sort(key=lambda x: x.rfilename)
    return selected


def select_stackexchange_files(all_files: Iterable[RemoteFile]) -> list[RemoteFile]:
    selected = [rf for rf in all_files if rf.rfilename.endswith(".json.gz")]
    selected.sort(key=lambda x: x.rfilename)
    return selected


def run_finewiki(
    dest_root: Path,
    files: list[RemoteFile],
    workers: int,
    min_free_gb: float,
) -> None:
    out_root = dest_root / "finewiki"
    pending: list[RemoteFile] = []
    already_bytes = 0
    total_bytes = sum(f.size for f in files)

    for rf in files:
        target = out_root / rf.rfilename
        if target.exists() and (rf.size == 0 or target.stat().st_size == rf.size):
            already_bytes += rf.size
        else:
            part = target.with_name(target.name + ".part")
            if part.exists():
                already_bytes += min(part.stat().st_size, rf.size)
            pending.append(rf)

    print(
        f"\n[FineWiki] {len(files) - len(pending)}/{len(files)} files already complete "
        f"({already_bytes / 1e9:.2f} / {total_bytes / 1e9:.2f} GB)."
    )
    if not pending:
        print("[FineWiki] Nothing left to download.")
        return

    lock = threading.Lock()
    pbar = tqdm(
        total=total_bytes,
        initial=already_bytes,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc="FineWiki",
    )

    def on_bytes(n: int) -> None:
        with lock:
            pbar.update(n)

    def worker(rf: RemoteFile) -> str:
        check_free_space(dest_root, min_free_gb)
        target = out_root / rf.rfilename
        download_file_resumable(rf, target, progress_cb=on_bytes)
        return rf.rfilename

    errors: list[tuple[str, Exception]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            future_map = {ex.submit(worker, rf): rf for rf in pending}
            for fut in concurrent.futures.as_completed(future_map):
                rf = future_map[fut]
                try:
                    fut.result()
                except Exception as exc:
                    errors.append((rf.rfilename, exc))
                    tqdm.write(f"[FineWiki ERROR] {rf.rfilename}: {exc}")
    finally:
        pbar.close()

    if errors:
        raise RuntimeError(f"FineWiki finished with {len(errors)} error(s). Re-run to resume.")
    print(f"[FineWiki] Complete! Saved in {out_root}")


def run_stackexchange(
    dest_root: Path,
    files: list[RemoteFile],
    workers: int,
    min_free_gb: float,
    keep_raw: bool = False,
) -> None:
    out_root = dest_root / "stackexchange_filtered"
    tmp_root = dest_root / ".tmp" / "stackexchange_filtered"
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    pending: list[RemoteFile] = []
    already_bytes = 0
    total_bytes = sum(f.size for f in files)

    for rf in files:
        pq_name = rf.rfilename.removesuffix(".json.gz") + ".parquet"
        dst_pq = out_root / pq_name
        if is_valid_parquet(dst_pq):
            already_bytes += rf.size
        else:
            raw_part = tmp_root / (rf.rfilename + ".part")
            raw_full = tmp_root / rf.rfilename
            if raw_full.exists() and raw_full.stat().st_size == rf.size:
                already_bytes += rf.size
            elif raw_part.exists():
                already_bytes += min(raw_part.stat().st_size, rf.size)
            pending.append(rf)

    print(
        f"\n[StackExchange] {len(files) - len(pending)}/{len(files)} Parquet shards already complete "
        f"({already_bytes / 1e9:.2f} / {total_bytes / 1e9:.2f} GB source)."
    )
    if not pending:
        print("[StackExchange] Nothing left to download/convert.")
        return

    lock = threading.Lock()
    pbar = tqdm(
        total=total_bytes,
        initial=already_bytes,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc="StackExchange (dl+parquet)",
    )

    def on_bytes(n: int) -> None:
        with lock:
            pbar.update(n)

    def worker(rf: RemoteFile) -> tuple[str, int]:
        check_free_space(dest_root, min_free_gb)
        pq_name = rf.rfilename.removesuffix(".json.gz") + ".parquet"
        dst_pq = out_root / pq_name
        raw_gz = tmp_root / rf.rfilename

        download_file_resumable(rf, raw_gz, progress_cb=on_bytes)
        rows = convert_se_jsongz_to_parquet(raw_gz, dst_pq)
        if not keep_raw:
            raw_gz.unlink(missing_ok=True)
        return pq_name, rows

    errors: list[tuple[str, Exception]] = []
    # Cap conversion concurrency to avoid saturating CPU/RAM on 4-core/16GB laptops
    se_workers = max(1, min(workers, 2))
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=se_workers) as ex:
            future_map = {ex.submit(worker, rf): rf for rf in pending}
            for fut in concurrent.futures.as_completed(future_map):
                rf = future_map[fut]
                try:
                    pq_name, rows = fut.result()
                    tqdm.write(f"[StackExchange] Converted {pq_name} ({rows:,} docs)")
                except Exception as exc:
                    errors.append((rf.rfilename, exc))
                    tqdm.write(f"[StackExchange ERROR] {rf.rfilename}: {exc}")
    finally:
        pbar.close()

    if errors:
        raise RuntimeError(
            f"StackExchange finished with {len(errors)} error(s). Re-run to resume."
        )
    print(f"[StackExchange] Complete! Saved in {out_root}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resumable downloader for FineWiki and Common Pile StackExchange (Parquet)."
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(r"D:\datasets"),
        help=r"Destination root folder (default: D:\datasets). Never touches C:\.",
    )
    parser.add_argument(
        "--only",
        choices=["all", "stackexchange", "finewiki"],
        default="all",
        help="Which dataset(s) to download (default: all — StackExchange first, then FineWiki).",
    )
    parser.add_argument(
        "--langs",
        type=str,
        default="",
        help="Optional comma-separated FineWiki language codes (e.g. 'en,tr' or 'enwiki,trwiki'). Empty = all 325 languages.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent download workers for FineWiki (default: 4; StackExchange capped at 2 for RAM/CPU safety).",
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
        help="Optional max number of files per dataset (useful for smoke testing).",
    )
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep raw StackExchange .json.gz files after Parquet conversion (uses ~35 GB extra).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List planned files, sizes, and free disk space without downloading anything.",
    )
    args = parser.parse_args()

    dest_root: Path = args.dest
    dest_root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(dest_root).free / (1024**3)

    langs = {x.strip() for x in args.langs.split(",") if x.strip()} or None

    se_files: list[RemoteFile] = []
    fw_files: list[RemoteFile] = []

    if args.only in ("all", "stackexchange"):
        se_files = select_stackexchange_files(list_repo_files(STACKEXCHANGE_REPO))
        if args.limit > 0:
            se_files = se_files[: args.limit]

    if args.only in ("all", "finewiki"):
        fw_files = select_finewiki_files(list_repo_files(FINEWIKI_REPO), langs)
        if args.limit > 0:
            fw_files = fw_files[: args.limit]

    se_gb = sum(f.size for f in se_files) / 1e9
    fw_gb = sum(f.size for f in fw_files) / 1e9
    total_gb = se_gb + fw_gb

    print(f"Destination : {dest_root} ({free_gb:.2f} GiB free)")
    if se_files:
        print(
            f"StackExchange: {len(se_files)} shards (~{se_gb:.2f} GB .json.gz -> ~{se_gb * 1.15:.1f} GB Zstd Parquet)"
        )
    if fw_files:
        lang_desc = ",".join(sorted(langs)) if langs else "ALL 325 languages"
        print(f"FineWiki     : {len(fw_files)} Parquet files ({fw_gb:.2f} GB) [{lang_desc}]")
    print(f"Estimated total on disk: ~{total_gb:.2f} GB (remaining free: ~{free_gb - total_gb/1.07374:.1f} GiB)")

    if args.dry_run:
        print("\nDry run complete. Remove --dry-run to begin downloading.")
        return 0

    if se_files:
        run_stackexchange(
            dest_root=dest_root,
            files=se_files,
            workers=args.workers,
            min_free_gb=args.min_free_gb,
            keep_raw=args.keep_raw,
        )

    if fw_files:
        run_finewiki(
            dest_root=dest_root,
            files=fw_files,
            workers=args.workers,
            min_free_gb=args.min_free_gb,
        )

    print("\nAll requested datasets finished successfully!")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user. Re-run the same command anytime to resume.")
        sys.exit(130)
