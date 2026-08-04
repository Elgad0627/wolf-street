"""Derive feature-free Parquet tables from finalized raw capture segments."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.orderflow_archive import normalize_to_parquet


def _parts_from_manifest(manifest_path: Path) -> list[Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    capture_root = manifest_path.parent.parent
    return [capture_root / item["path"] for item in manifest.get("raw_parts") or []]


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize immutable Bybit raw capture into Parquet")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path,
                        help="raw manifest produced by record_orderflow.py")
    source.add_argument("--input", type=Path, nargs="+", help="finalized .jsonl.gz raw segment(s)")
    parser.add_argument("--output", type=Path, required=True,
                        help="new output directory; must not already exist")
    parser.add_argument("--batch-size", type=int, default=50_000)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    raw_parts = _parts_from_manifest(args.manifest) if args.manifest else args.input
    missing = [str(path) for path in raw_parts if not path.exists()]
    if missing:
        parser.error(f"raw segment(s) missing: {', '.join(missing)}")
    output = normalize_to_parquet(raw_parts, args.output, batch_size=args.batch_size)
    print(json.dumps({"status": "normalized", "output": str(output),
                      "raw_parts": [str(path) for path in raw_parts]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
