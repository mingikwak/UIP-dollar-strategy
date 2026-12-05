"""Fetch and pin the deterministic FRED CSV snapshot for offline reproducibility."""

import argparse
import hashlib
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import DEFAULT_SNAPSHOT_PATH, load_uip_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and save FRED UIP snapshot CSV.")
    parser.add_argument("--start", default="2009-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-10-31", help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--fx-mode",
        choices=("monthly_avg", "month_end"),
        default="monthly_avg",
        help="Use EXKOUS monthly average or DEXKOUS month-end closing FX",
    )
    parser.add_argument(
        "--ffill-limit",
        type=int,
        default=None,
        help="Optional max forward-fill months (default: None, strictly observed months only)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help="Destination CSV path",
    )
    args = parser.parse_args()

    df = load_uip_dataset(
        start=args.start,
        end=args.end,
        snapshot_path=args.out,
        force_refresh=True,
        fx_mode=args.fx_mode,
        ffill_limit=args.ffill_limit,
    )
    sha256 = hashlib.sha256(args.out.read_bytes()).hexdigest()[:12]
    print(f"Saved snapshot: {args.out}")
    print(f"Rows: {len(df)} | Period: {df.index.min().date()} -> {df.index.max().date()} | SHA256: {sha256}")


if __name__ == "__main__":
    main()
