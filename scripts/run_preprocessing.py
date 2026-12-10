"""
GraphShield-Zero — Phase 3: Run All Preprocessing
==================================================
Entry-point script. Run this to preprocess both datasets.

Usage:
    conda activate graphshield
    python scripts/run_preprocessing.py               # full datasets
    python scripts/run_preprocessing.py --quick       # 50K rows each (fast test)
    python scripts/run_preprocessing.py --dataset cic # CIC-IDS2017 only
    python scripts/run_preprocessing.py --dataset unsw # UNSW-NB15 only
"""

import sys
import json
import argparse
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="GraphShield-Zero Preprocessing")
    parser.add_argument("--quick",   action="store_true",
                        help="Quick test: use only 50,000 rows per dataset")
    parser.add_argument("--dataset", choices=["cic", "unsw", "both"], default="both",
                        help="Which dataset to preprocess (default: both)")
    args = parser.parse_args()

    max_rows = 50_000 if args.quick else None

    if args.quick:
        log.warning("QUICK MODE: Only using 50,000 rows per dataset for testing.")
        log.warning("Run without --quick for full preprocessing.")

    results = {}

    # ── CIC-IDS2017 ──────────────────────────────────────────────────────────
    if args.dataset in ("cic", "both"):
        log.info("\n" + "="*70)
        log.info("PREPROCESSING: CIC-IDS2017")
        log.info("="*70)
        try:
            from app.preprocessing.cicids_preprocessor import run_cicids_preprocessing
            report = run_cicids_preprocessing(max_rows=max_rows)
            results["cicids"] = {"status": "SUCCESS", **report}
        except Exception as e:
            log.error(f"CIC-IDS2017 preprocessing failed: {e}", exc_info=True)
            results["cicids"] = {"status": "FAILED", "error": str(e)}

    # ── UNSW-NB15 ────────────────────────────────────────────────────────────
    if args.dataset in ("unsw", "both"):
        log.info("\n" + "="*70)
        log.info("PREPROCESSING: UNSW-NB15")
        log.info("="*70)
        try:
            from app.preprocessing.unsw_preprocessor import run_unsw_preprocessing
            report = run_unsw_preprocessing(max_rows=max_rows)
            results["unsw"] = {"status": "SUCCESS", **report}
        except Exception as e:
            log.error(f"UNSW-NB15 preprocessing failed: {e}", exc_info=True)
            results["unsw"] = {"status": "FAILED", "error": str(e)}

    # ── Summary ──────────────────────────────────────────────────────────────
    log.info("\n\n" + "="*70)
    log.info("PREPROCESSING SUMMARY")
    log.info("="*70)
    for ds, info in results.items():
        status = info.get("status", "UNKNOWN")
        icon   = "✅" if status == "SUCCESS" else "❌"
        log.info(f"\n{icon}  {ds.upper()}: {status}")
        if status == "SUCCESS":
            log.info(f"   Train rows : {info.get('train_rows', 'N/A'):,}" if isinstance(info.get('train_rows'), int) else f"   Train rows : {info.get('train_rows', 'N/A')}")
            log.info(f"   Val rows   : {info.get('val_rows', 'N/A')}")
            log.info(f"   Test rows  : {info.get('test_rows', 'N/A')}")
            log.info(f"   Features   : {info.get('n_features', 'N/A')}")
            log.info(f"   Classes    : {info.get('n_classes', 'N/A')}")
        else:
            log.info(f"   Error: {info.get('error')}")

    # Save combined summary
    summary_path = ROOT / "experiments" / "phase3_preprocessing_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        # Remove non-serialisable items for top-level JSON
        clean = {}
        for ds, info in results.items():
            clean[ds] = {k: v for k, v in info.items()
                         if not isinstance(v, dict) or k in ("class_distribution", "class_weights")}
        json.dump(clean, f, indent=2)
    log.info(f"\nSummary saved → {summary_path}")


if __name__ == "__main__":
    main()
