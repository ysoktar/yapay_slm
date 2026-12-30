"""
Declarative dataset registry for yapay_slm.

To add a new Hugging Face dataset, append a DatasetSpec to DATASETS below.
Both download_datasets.py and verify_datasets.py pick it up automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from dataset_utils.converters import strip_archive_suffix
from dataset_utils.hf import RemoteFile, match_globs


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    repo_id: str
    subdir: str
    description: str
    include_globs: tuple[str, ...]
    exclude_globs: tuple[str, ...] = ()
    converter: str | None = None
    subset_depth: int | None = None
    subset_suffix: str = ""
    max_workers: int = 4
    verify_mode: str = "hf_sha256"  # "hf_sha256" or "parquet_decompress"
    keep_relpath: bool = True
    default_enabled: bool = True
    expected_rows: int | None = None
    root_override: str | None = None

    def base_dir(self, dest_root: Path) -> Path:
        return Path(self.root_override) if self.root_override else dest_root

    def select_files(
        self,
        all_files: Iterable[RemoteFile],
        subsets: set[str] | None = None,
        limit: int = 0,
    ) -> list[RemoteFile]:
        selected: list[RemoteFile] = []
        for rf in all_files:
            if not match_globs(rf.rfilename, self.include_globs, self.exclude_globs):
                continue
            if subsets and self.subset_depth is not None:
                parts = rf.rfilename.split("/")
                seg = parts[self.subset_depth] if len(parts) > self.subset_depth else ""
                short = (
                    seg[: -len(self.subset_suffix)]
                    if self.subset_suffix and seg.endswith(self.subset_suffix)
                    else seg
                )
                if seg not in subsets and short not in subsets:
                    continue
            selected.append(rf)
        selected.sort(key=lambda f: f.rfilename)
        if limit > 0:
            selected = selected[:limit]
        return selected

    def local_relpath(self, rfilename: str) -> str:
        rel = rfilename if self.keep_relpath else Path(rfilename).name
        if self.converter:
            rel = strip_archive_suffix(rel) + ".parquet"
        return rel

    def local_path(self, dest_root: Path, rfilename: str) -> Path:
        return self.base_dir(dest_root) / self.subdir / self.local_relpath(rfilename)

    def manifest_key(self, rfilename: str) -> str:
        return f"{self.subdir}/{self.local_relpath(rfilename)}".replace("\\", "/")


# Ordered execution list: smaller datasets first, largest last.
DATASET_LIST: list[DatasetSpec] = [
    DatasetSpec(
        name="stackexchange",
        repo_id="common-pile/stackexchange_filtered",
        subdir="stackexchange_filtered",
        description="Common Pile Stack Exchange Q&A (~31M docs, converted to Zstd Parquet)",
        include_globs=("*.json.gz",),
        converter="dolma_se_to_parquet",
        max_workers=2,
        verify_mode="parquet_decompress",
        expected_rows=30_987_814,
    ),
    DatasetSpec(
        name="finewiki",
        repo_id="HuggingFaceFW/finewiki",
        subdir="finewiki",
        description="HuggingFaceFW FineWiki (325 languages, Parquet)",
        include_globs=("data/*/*.parquet",),
        subset_depth=1,
        subset_suffix="wiki",
        max_workers=4,
        verify_mode="hf_sha256",
        expected_rows=61_550_610,
    ),
    # ------------------------------------------------------------------
    # Example 1: Add a Parquet dataset (no conversion needed)
    # ------------------------------------------------------------------
    # DatasetSpec(
    #     name="fineweb_edu_10bt",
    #     repo_id="HuggingFaceFW/fineweb-edu",
    #     subdir="fineweb_edu_10bt",
    #     description="FineWeb-Edu 10BT sample (Parquet)",
    #     include_globs=("sample/10BT/*.parquet",),
    #     verify_mode="hf_sha256",
    #     default_enabled=False,
    # ),
    # ------------------------------------------------------------------
    # Example 2: Add a compressed JSONL (.jsonl.gz / .jsonl.zst) dataset
    # ------------------------------------------------------------------
    # DatasetSpec(
    #     name="my_jsonl_corpus",
    #     repo_id="org/repo-name",
    #     subdir="my_jsonl_corpus",
    #     description="Custom JSONL corpus converted to Zstd Parquet",
    #     include_globs=("data/*.jsonl.zst",),
    #     converter="jsonl_to_parquet",
    #     max_workers=2,
    #     verify_mode="parquet_decompress",
    #     default_enabled=False,
    # ),
]

DATASETS: dict[str, DatasetSpec] = {spec.name: spec for spec in DATASET_LIST}


def resolve_specs(requested: str | None) -> list[DatasetSpec]:
    """Resolve a comma-separated dataset selection string (or 'all') into DatasetSpecs."""
    if not requested or requested.strip().lower() == "all":
        return [spec for spec in DATASET_LIST if spec.default_enabled]

    names = [n.strip() for n in requested.split(",") if n.strip()]
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        valid = ", ".join(DATASETS.keys())
        raise ValueError(f"Unknown dataset(s): {', '.join(unknown)}. Registered: {valid}")
    return [DATASETS[n] for n in names]
