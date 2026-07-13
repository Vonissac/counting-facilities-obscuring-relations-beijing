from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    manifest = pd.read_csv(ROOT / "MANIFEST.csv")
    errors = []
    for row in manifest.itertuples(index=False):
        path = ROOT / row.relative_path
        if not path.is_file():
            errors.append(f"missing: {row.relative_path}")
            continue
        actual_size = path.stat().st_size
        actual_hash = sha256(path)
        if actual_size != row.size_bytes:
            errors.append(f"size mismatch: {row.relative_path}")
        if actual_hash != row.sha256:
            errors.append(f"hash mismatch: {row.relative_path}")
    if errors:
        raise SystemExit("Input verification failed:\n" + "\n".join(errors))
    print(f"Verified {len(manifest)} locked release files.")


if __name__ == "__main__":
    main()
