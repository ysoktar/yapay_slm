"""Hugging Face Hub API helpers for listing dataset files with sizes and LFS hashes."""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass

import requests

HF_API_BASE = "https://huggingface.co/api/datasets"
HF_RESOLVE_BASE = "https://huggingface.co/datasets"
USER_AGENT = "yapay-slm-data/2.0"


@dataclass(frozen=True)
class RemoteFile:
    repo_id: str
    rfilename: str
    size: int
    sha256: str | None = None

    @property
    def url(self) -> str:
        return f"{HF_RESOLVE_BASE}/{self.repo_id}/resolve/main/{self.rfilename}"


def make_hf_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    if extra:
        headers.update(extra)
    return headers


def list_hf_files(repo_id: str, timeout: int = 30) -> list[RemoteFile]:
    url = f"{HF_API_BASE}/{repo_id}?blobs=true"
    resp = requests.get(url, headers=make_hf_headers(), timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    files: list[RemoteFile] = []
    for item in data.get("siblings", []):
        rfilename = item.get("rfilename", "")
        if not rfilename:
            continue
        size = int(item.get("size") or 0)
        lfs = item.get("lfs") or {}
        sha256 = lfs.get("sha256")
        files.append(RemoteFile(repo_id=repo_id, rfilename=rfilename, size=size, sha256=sha256))
    return files


def match_globs(
    rfilename: str,
    include_globs: tuple[str, ...],
    exclude_globs: tuple[str, ...] = (),
) -> bool:
    if include_globs and not any(fnmatch.fnmatch(rfilename, pat) for pat in include_globs):
        return False
    if exclude_globs and any(fnmatch.fnmatch(rfilename, pat) for pat in exclude_globs):
        return False
    return True
