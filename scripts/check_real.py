"""Run the full_data tests against the real IMD/ERA5 files. Run this locally before each release.

CI has no access to the IMD data (it is not redistributed), so it skips these tests; this command
does not skip them -- if the dataset is missing it fails with a clear message.

    python scripts/check_real.py                 # uses MONSOONCAST_DATASET_ROOT or "DataSet Monssoncast/"
    python scripts/check_real.py --dataset-root D:/data/monsooncast
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", help="folder containing IMD/ (and ERA5/)")
    args = parser.parse_args()
    env = dict(os.environ, MONSOONCAST_REQUIRE_FULL_DATA="1")
    if args.dataset_root:
        env["MONSOONCAST_DATASET_ROOT"] = args.dataset_root
    return subprocess.call([sys.executable, "-m", "pytest", "-m", "full_data", "-ra"], cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
