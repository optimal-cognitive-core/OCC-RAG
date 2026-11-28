"""Download the example corpora from Google Drive into an empty directory."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import gdown

DATA_URL = "https://drive.google.com/drive/folders/1BG-xqxHUpNxeieK5ugLMqb6a_jEqh_KY"
CORPORA = ("literature", "medicine", "mixed", "sports")


def _check_destination(output: Path) -> None:
    if output.is_symlink() or (
        output.exists() and (not output.is_dir() or any(output.iterdir()))
    ):
        raise ValueError(
            f"Destination must be new or empty: {output}. "
            "Use --output-dir to download another copy."
        )


def download_examples(output: Path) -> int:
    output = output.expanduser().absolute()
    _check_destination(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".example-data-", dir=output.parent) as temporary:
        staging = Path(temporary) / "data"
        files = gdown.download_folder(
            url=DATA_URL,
            output=str(staging),
            use_cookies=False,
            timeout=(5, 60),
            retries=2,
        )
        if not files:
            raise ValueError(
                "No data downloaded. Check the connection and Google Drive link access."
            )
        if any(
            not isinstance(file, str)
            or not Path(file).is_file()
            or Path(file).stat().st_size == 0
            for file in files
        ):
            raise ValueError(
                "The download contains missing or empty files. Please retry."
            )
        for corpus in CORPORA:
            folder = staging / corpus
            if not folder.is_dir() or not any(p.is_file() for p in folder.iterdir()):
                raise ValueError(f"The download is missing the {corpus} corpus.")
        _check_destination(output)
        if output.exists():
            output.rmdir()
        staging.rename(output)
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Destination (default: data)",
    )
    args = parser.parse_args()
    try:
        count = download_examples(args.output_dir)
    except Exception as error:
        parser.exit(1, f"Could not download example data: {error}\n")
    print(f"Downloaded {count} files to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
