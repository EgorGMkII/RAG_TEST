"""Explicit, atomic download of the original RuBQ JSON files."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from retrieval.files import atomic_write, sha256_file


BASE_URL = "https://raw.githubusercontent.com/vladislavneon/RuBQ/refs/heads/master/RuBQ_2.0/"
SOURCES = {
    name: BASE_URL + f"RuBQ_2.0_{name}.json"
    for name in ("paragraphs", "dev", "test")
}


def download_rubq(
    data_dir: str | Path = "data/raw/rubq", *, force: bool = False, timeout: float = 60,
) -> dict[str, Any]:
    """Download missing/invalid files; never replace a file with invalid JSON.

    An existing file must contain a JSON array and, when a manifest is present,
    match its recorded checksum. Loading/preparation performs schema validation.
    """
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    entries = {}
    for name, url in SOURCES.items():
        filename = f"RuBQ_2.0_{name}.json"
        path = data_dir / filename
        valid = False
        if path.exists() and not force:
            try:
                valid = isinstance(json.loads(path.read_bytes()), list)
            except (ValueError, UnicodeError):
                valid = False
            old = previous.get("files", {}).get(filename)
            if valid and old:
                valid = sha256_file(path) == old["sha256"]
        if not valid:
            with urlopen(url, timeout=timeout) as response:
                if response.status != 200:
                    raise OSError(f"HTTP {response.status}: {url}")
                content = response.read()
            parsed = json.loads(content)
            if not isinstance(parsed, list):
                raise ValueError(f"Expected a JSON array: {url}")
            atomic_write(path, content)
        entries[filename] = {
            "source": url,
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    manifest = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "files": entries}
    atomic_write(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw/rubq")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(json.dumps(download_rubq(args.data_dir, force=args.force), indent=2))
