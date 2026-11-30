from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.ab_cleaning import clean_ab_data_reference

DEFAULT_INPUT = BACKEND_ROOT / "data" / "uploads" / "ll_w6ub7whd" / "2cdb3f59-fb46-4392-9cf9-afd8ce3982b7.csv"
DEFAULT_OUTPUT = BACKEND_ROOT / "data" / "cleaned" / "ab_data_cleaned.csv"
DEFAULT_REPORT = BACKEND_ROOT / "data" / "cleaned" / "ab_data_cleaning_report.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducibly clean Kaggle ab_data.csv (aligned exposures + unique user_id) without modifying the original CSV."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to source ab_data.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Path for cleaned output CSV (must differ from input)")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="Path for JSON cleaning report")
    args = parser.parse_args()

    report = clean_ab_data_reference(
        input_csv=args.input,
        output_csv=args.output,
        report_json_path=args.report,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
