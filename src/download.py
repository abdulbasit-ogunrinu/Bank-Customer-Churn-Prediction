"""Fetch the Bank Customer Churn Modelling dataset if it is not already present.

The canonical source is Kaggle ("Churn_Modelling.csv", 10,000 rows). A stable public
mirror is used by default so the project can be reproduced without Kaggle credentials.
If you have Kaggle access, simply drop the original CSV into data/raw/ and this
script will leave it untouched.
"""

from __future__ import annotations

import shutil
import urllib.request

from . import config as C

MIRRORS = [
    "https://raw.githubusercontent.com/sharmaroshan/Churn-Modelling-Dataset/master/Churn_Modelling.csv",
    "https://raw.githubusercontent.com/YBI-Foundation/Dataset/main/Bank%20Churn%20Modelling.csv",
]


def main() -> None:
    if C.DATA_RAW.exists():
        print(f"Data already present: {C.DATA_RAW}")
        return

    C.DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    for url in MIRRORS:
        try:
            print(f"Downloading {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(C.DATA_RAW, "wb") as fh:
                shutil.copyfileobj(resp, fh)
            print(f"Saved -> {C.DATA_RAW} ({C.DATA_RAW.stat().st_size / 1024:.0f} KB)")
            return
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            print(f"  failed: {exc}")

    raise SystemExit(
        "Could not download the dataset. Download 'Churn_Modelling.csv' from Kaggle and "
        f"place it at {C.DATA_RAW}"
    )


if __name__ == "__main__":
    main()
