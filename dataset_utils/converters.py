"""Pluggable shard converters and Parquet validation helpers."""

from __future__ import annotations

import gzip
import io
import json
import os
from pathlib import Path
from typing import Callable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

DEFAULT_BATCH_ROWS = 20_000

DOLMA_SE_SCHEMA = pa.schema(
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

GENERIC_JSONL_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("text", pa.string()),
        ("source", pa.string()),
        ("metadata_json", pa.string()),
    ]
)


def is_valid_parquet(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        pf = pq.ParquetFile(path)
        return pf.metadata is not None and pf.metadata.num_rows >= 0
    except Exception:
        return False


def _iter_jsonl_lines(src_path: Path) -> Iterator[str]:
    name = src_path.name.lower()
    if name.endswith(".gz"):
        with gzip.open(src_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                yield line
    elif name.endswith(".zst") or name.endswith(".zstd"):
        dctx = zstd.ZstdDecompressor()
        with open(src_path, "rb") as raw, dctx.stream_reader(raw) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8")
            for line in text_stream:
                yield line
    else:
        with open(src_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                yield line


def _write_parquet_stream(
    dst_parquet: Path,
    schema: pa.Schema,
    lines: Iterator[str],
    row_mapper: Callable[[dict, dict[str, list[str | None]]], None],
    batch_rows: int = DEFAULT_BATCH_ROWS,
) -> int:
    dst_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = dst_parquet.with_name(dst_parquet.name + ".part")
    cols: dict[str, list[str | None]] = {field.name: [] for field in schema}
    total_rows = 0

    def flush(writer: pq.ParquetWriter) -> None:
        if not cols["text"]:
            return
        writer.write_table(pa.table(cols, schema=schema))
        for buf in cols.values():
            buf.clear()

    with pq.ParquetWriter(
        tmp_parquet,
        schema,
        compression="zstd",
        compression_level=3,
        use_dictionary=True,
    ) as writer:
        for line in lines:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            row_mapper(rec, cols)
            total_rows += 1
            if len(cols["text"]) >= batch_rows:
                flush(writer)
        flush(writer)

    if not is_valid_parquet(tmp_parquet):
        tmp_parquet.unlink(missing_ok=True)
        raise RuntimeError(f"Generated Parquet failed validation: {tmp_parquet}")

    os.replace(tmp_parquet, dst_parquet)
    return total_rows


def convert_dolma_se_to_parquet(src_path: Path, dst_parquet: Path) -> int:
    """Stream-convert a Common Pile / Dolma StackExchange .json.gz shard to Zstd Parquet."""

    def map_row(rec: dict, cols: dict[str, list[str | None]]) -> None:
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

    return _write_parquet_stream(dst_parquet, DOLMA_SE_SCHEMA, _iter_jsonl_lines(src_path), map_row)


def convert_generic_jsonl_to_parquet(src_path: Path, dst_parquet: Path) -> int:
    """
    Stream-convert any .jsonl / .json.gz / .jsonl.zst shard into a standard Zstd Parquet table
    with columns (id, text, source, metadata_json). Extra keys are preserved in metadata_json.
    """

    def map_row(rec: dict, cols: dict[str, list[str | None]]) -> None:
        text = rec.get("text")
        if not isinstance(text, str):
            text = rec.get("content") if isinstance(rec.get("content"), str) else ""
        rec_id = rec.get("id")
        source = rec.get("source")
        extra = {k: v for k, v in rec.items() if k not in ("id", "text", "content", "source")}
        cols["id"].append(str(rec_id) if rec_id is not None else None)
        cols["text"].append(text)
        cols["source"].append(str(source) if source is not None else None)
        cols["metadata_json"].append(json.dumps(extra, ensure_ascii=False))

    return _write_parquet_stream(
        dst_parquet, GENERIC_JSONL_SCHEMA, _iter_jsonl_lines(src_path), map_row
    )


def strip_archive_suffix(filename: str) -> str:
    for suffix in (".jsonl.zstd", ".jsonl.zst", ".jsonl.gz", ".json.zstd", ".json.zst", ".json.gz", ".jsonl", ".json"):
        if filename.endswith(suffix):
            return filename[: -len(suffix)]
    return filename


ConverterFn = Callable[[Path, Path], int]

CONVERTERS: dict[str, ConverterFn] = {
    "dolma_se_to_parquet": convert_dolma_se_to_parquet,
    "jsonl_to_parquet": convert_generic_jsonl_to_parquet,
}
