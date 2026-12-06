"""Run the full project pipeline end to end.

    python -m src.run_all

Stages
------
0. download   - fetch the dataset if missing
1. prepare    - clean, validate, engineer features
2. eda        - descriptive tables and charts
3. modelling  - tune, calibrate, evaluate on the held-out test set
4. financial  - exposure, cost matrix, threshold selection, sensitivity
5. evaluation - ROC/PR/calibration/confusion/segmentation charts
6. interpret  - coefficients, permutation importance, SHAP
7. report     - write reports/REPORT.md from the saved results
"""

from __future__ import annotations

import sys
import time

from . import viz


def main() -> None:
    t0 = time.perf_counter()
    viz.apply_style()

    from . import download
    download.main()

    from .data_prep import build_dataset
    from .eda import run_eda
    from .modeling import run_modeling
    from .financial import run_financial
    from .evaluate import run_evaluation
    from .interpret import run_interpretation
    from .report import build_report

    print("\n[1/7] preparing data")
    build_dataset()

    print("\n[2/7] exploratory analysis")
    run_eda()

    print("\n[3/7] modelling")
    run_modeling()

    print("\n[4/7] financial analysis")
    run_financial()

    print("\n[5/7] evaluation charts")
    run_evaluation()

    print("\n[6/7] interpretation")
    run_interpretation()

    print("\n[7/7] writing report")
    path = build_report()

    print(f"\nDone in {time.perf_counter() - t0:.0f}s -> {path}")


if __name__ == "__main__":
    sys.exit(main())
