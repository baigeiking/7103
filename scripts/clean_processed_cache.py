#!/usr/bin/env python
"""
Utility script to wipe generated JSON artifacts and cache files.

Actions:
1. Remove every *.json under data/processed and store/documents (original PDFs remain).
2. Delete cache directories: temp_processed, store/embeddings, store/metadata.
3. Delete cache files: store/.processing_cache.json.
"""

import argparse
import shutil
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent

JSON_DIRECTORIES: List[Path] = [
    PROJECT_ROOT / "data" / "processed",
    PROJECT_ROOT / "store" / "documents",
]

CACHE_DIRECTORIES: List[Path] = [
    PROJECT_ROOT / "temp_processed",
    PROJECT_ROOT / "store" / "embeddings",
    PROJECT_ROOT / "store" / "metadata",
]

CACHE_FILES: List[Path] = [
    PROJECT_ROOT / "store" / ".processing_cache.json",
]


def format_path(path: Path) -> str:
    """Return a path relative to the project root for logging."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def remove_path(path: Path, dry_run: bool, summary: Dict[str, List[str]]):
    """Delete a file or directory."""
    if not path.exists():
        return

    label = format_path(path)
    if dry_run:
        print(f"[DRY-RUN] remove: {label}")
        return

    if path.is_dir():
        shutil.rmtree(path)
        summary["dirs_removed"].append(label)
        print(f"[OK] removed directory: {label}")
    else:
        path.unlink()
        summary["files_removed"].append(label)
        print(f"[OK] removed file: {label}")


def delete_json_files(root: Path, dry_run: bool, summary: Dict[str, int]):
    """Delete every *.json inside the provided directory."""
    if not root.exists():
        return

    for json_file in root.rglob("*.json"):
        label = format_path(json_file)
        if dry_run:
            print(f"[DRY-RUN] remove JSON: {label}")
            continue

        try:
            json_file.unlink()
            summary["json_removed"] += 1
            print(f"[OK] removed JSON: {label}")
        except FileNotFoundError:
            continue


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean processed JSON files and caches")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview deletions without touching the filesystem",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    json_summary = {"json_removed": 0}
    removal_summary = {"dirs_removed": [], "files_removed": []}

    print("[INFO] Start cleaning processed artifacts and caches...\n")

    for directory in JSON_DIRECTORIES:
        delete_json_files(directory, args.dry_run, json_summary)

    for directory in CACHE_DIRECTORIES:
        remove_path(directory, args.dry_run, removal_summary)

    for cache_file in CACHE_FILES:
        remove_path(cache_file, args.dry_run, removal_summary)

    print("\n[INFO] Cleanup finished")
    print(f"   JSON files removed: {json_summary['json_removed']}")
    if removal_summary["dirs_removed"]:
        print(f"   Directories removed: {', '.join(removal_summary['dirs_removed'])}")
    if removal_summary["files_removed"]:
        print(f"   Files removed: {', '.join(removal_summary['files_removed'])}")
    if args.dry_run:
        print("   (dry-run mode, nothing was actually deleted)")


if __name__ == "__main__":
    main()

