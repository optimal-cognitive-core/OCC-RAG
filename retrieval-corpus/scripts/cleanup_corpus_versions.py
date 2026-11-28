"""Delete old index versions, keeping the active version from corpus.json.

Stop all processes using or building the index before running this command.
Active readers cannot be detected automatically.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from mmar_indexer import Index


def cleanup(folder: Path, *, dry_run: bool = False) -> int:
    folder = folder.expanduser().resolve()
    manifest = folder / "corpus.json"
    original = manifest.read_bytes()
    data = json.loads(original)
    if not isinstance(data, dict):
        raise ValueError("Invalid corpus.json")
    if data.get("status") == "building":
        raise ValueError(
            "Corpus is marked as building; finish or retry the build first"
        )
    relative = data.get("index_path")
    if not isinstance(relative, str) or not re.fullmatch(
        r"versions/[0-9a-f]{32}/index", relative.replace("\\", "/")
    ):
        raise ValueError("Expected an active index at versions/<version>/index")
    parts = relative.replace("\\", "/").split("/")
    versions = folder / "versions"
    active = versions / parts[1]
    index = active / "index"
    if any(path.is_symlink() for path in (versions, active, index)):
        raise ValueError("The active index must not use symbolic links")
    Index.open(index)
    candidates = [
        path
        for path in sorted(versions.iterdir())
        if path != active
        and re.fullmatch(r"[0-9a-f]{32}", path.name)
        and not path.is_symlink()
        and path.is_dir()
    ]
    print(f"Keeping: {active}")
    for path in candidates:
        if manifest.read_bytes() != original:
            raise ValueError("Corpus changed during cleanup; stop index builds first")
        if dry_run:
            print(f"Would remove: {path}")
        else:
            shutil.rmtree(path)
            print(f"Removed: {path}")
    return len(candidates)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "corpus_dir", type=Path, help="Corpus folder, for example indexes/mixed"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List old versions without deleting them"
    )
    args = parser.parse_args()
    try:
        count = cleanup(args.corpus_dir, dry_run=args.dry_run)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Old versions {'found' if args.dry_run else 'removed'}: {count}")


if __name__ == "__main__":
    main()
