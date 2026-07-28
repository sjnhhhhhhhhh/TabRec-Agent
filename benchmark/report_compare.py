from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.compare_report import build_comparison_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate MiMoTable comparison artifacts.")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    report = build_comparison_report(args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
