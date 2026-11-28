"""Master runner for all MESA-SSL / MIR-SSL reproducibility experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from run_assumption_stress_test import run as run_stress
from run_independent_validation import run as run_independent
from run_synthetic_ablation import run as run_ablation
from run_three_view_fusion import run as run_three_view
from run_uci_transfer import run as run_uci


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Running 5-seed synthetic ablation & release-audit control...")
    run_ablation(out_dir=args.output_dir)
    print("[2/5] Running 10-seed independent validation & shift screen...")
    run_independent(out_dir=args.output_dir)
    print("[3/5] Running 10-seed heteroscedastic 3-view fusion...")
    run_three_view(out_csv=args.output_dir / "table7_three_view_fusion.csv")
    print("[4/5] Running 20-seed analytic assumption stress test...")
    run_stress(out_csv=args.output_dir / "table8_assumption_stress_test.csv")
    print("[5/5] Running 5-split UCI measured-data transfer...")
    run_uci(out_csv=args.output_dir / "table9_uci_transfer.csv")
    print(f"All results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
