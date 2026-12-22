"""Verify the environment before anything else runs.

Run this first. It fails loudly rather than letting a missing package
surface three hours into a training run.
"""
from __future__ import annotations

import importlib
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, banner, load_config  # noqa: E402

REQUIRED = [
    "numpy", "pandas", "pyarrow", "sklearn", "lightgbm", "xgboost",
    "torch", "river", "matplotlib", "seaborn", "statsmodels", "yaml", "tqdm",
]


def main() -> int:
    banner("BICTP-IoMT — environment check")
    ok = True

    print(f"Python  : {platform.python_version()}  ({sys.executable})")
    if sys.version_info < (3, 10) or sys.version_info >= (3, 12):
        print("  ! WARNING: 3.10 or 3.11 recommended (river/lightgbm wheels)")

    print("\nPackages:")
    for mod in REQUIRED:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "?")
            print(f"  OK   {mod:<14} {ver}")
        except ImportError as exc:
            ok = False
            print(f"  FAIL {mod:<14} {exc}")

    print("\nCompute:")
    try:
        import torch

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                print(f"  GPU {i}: {p.name}  {p.total_memory / 1e9:.1f} GB")
        else:
            print("  ! No CUDA GPU visible — deep stages will run on CPU (slow)")
    except ImportError:
        ok = False

    import os

    print(f"  CPU cores: {os.cpu_count()}")
    try:
        import psutil

        print(f"  RAM      : {psutil.virtual_memory().total / 1e9:.1f} GB")
    except ImportError:
        print("  RAM      : (install psutil to report)")

    total, used, free = shutil.disk_usage(ROOT)
    print(f"  Disk free: {free / 1e9:.1f} GB")
    if free < 100e9:
        print("  ! WARNING: under 100 GB free")

    print("\nData:")
    cfg = load_config()
    cic = Path(cfg["paths"]["ciciomt_raw"])
    wustl = Path(cfg["paths"]["wustl_raw"])

    if cic.exists():
        csvs = list(cic.rglob("*.csv"))
        print(f"  OK   CICIoMT2024 dir  — {len(csvs)} csv files")
        if len(csvs) < 10:
            print("       ! expected ~19 train + ~19 test files")
    else:
        ok = False
        print(f"  FAIL CICIoMT2024 not found at {cic}")

    if wustl.exists():
        print(f"  OK   WUSTL EHMS       — {wustl.stat().st_size / 1e6:.1f} MB")
    else:
        ok = False
        print(f"  FAIL WUSTL not found at {wustl}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED — fix before continuing"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
