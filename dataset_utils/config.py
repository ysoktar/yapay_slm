r"""
Central dataset directory resolution.

Resolution priority (highest to lowest):
  1. Explicit CLI argument (--dest)
  2. Environment variable YAPAY_SLM_DATA_DIR
  3. Repo-local gitignored file local_config.json: {"data_dir": "..."}
  4. Default fallback: D:\datasets

Run directly to inspect or update the saved default:
  python -m dataset_utils.config
  python -m dataset_utils.config --set E:\datasets
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ENV_VAR = "YAPAY_SLM_DATA_DIR"
REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_CONFIG_PATH = REPO_ROOT / "local_config.json"
DEFAULT_DATA_DIR = Path(r"D:\datasets")


def load_local_config() -> dict:
    if not LOCAL_CONFIG_PATH.exists():
        return {}
    try:
        data = json.loads(LOCAL_CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_data_dir(path: Path) -> Path:
    cfg = load_local_config()
    resolved = Path(path)
    cfg["data_dir"] = str(resolved)
    LOCAL_CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return resolved


def resolve_data_dir(cli_dest: Path | str | None = None) -> tuple[Path, str]:
    """Return (data_dir_path, source_label)."""
    if cli_dest:
        return Path(cli_dest), "cli (--dest)"

    env_val = os.environ.get(ENV_VAR, "").strip()
    if env_val:
        return Path(env_val), f"env ({ENV_VAR})"

    cfg_val = str(load_local_config().get("data_dir") or "").strip()
    if cfg_val:
        return Path(cfg_val), f"config ({LOCAL_CONFIG_PATH.name})"

    return DEFAULT_DATA_DIR, "default"


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect or update the default dataset root directory.")
    parser.add_argument("--set", dest="set_path", type=Path, help="Save a new data_dir into local_config.json.")
    parser.add_argument("--clear", action="store_true", help="Remove local_config.json and revert to env/default.")
    args = parser.parse_args()

    if args.clear:
        if LOCAL_CONFIG_PATH.exists():
            LOCAL_CONFIG_PATH.unlink()
            print(f"Removed {LOCAL_CONFIG_PATH.name}.")
    elif args.set_path:
        saved = save_data_dir(args.set_path)
        print(f"Saved data_dir = {saved} in {LOCAL_CONFIG_PATH.name}")

    path, source = resolve_data_dir()
    print(f"Active data_dir: {path} (from {source})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
