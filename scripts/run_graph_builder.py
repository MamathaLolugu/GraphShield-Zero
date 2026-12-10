"""
GraphShield-Zero — Graph Builder Runner Script
===============================================
Converts preprocessed CSVs → PyTorch Geometric graph files.

Run after preprocessing is complete:
    conda activate graphshield
    python scripts/run_graph_builder.py --dataset cic --split train
    python scripts/run_graph_builder.py --dataset cic --split val
    python scripts/run_graph_builder.py --dataset cic --split test
    python scripts/run_graph_builder.py --dataset unsw --split train
"""

import sys
import logging
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

from app.config import CFG
from app.graph.graph_builder import (
    build_cicids_graphs, build_unsw_graphs, save_graphs
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cic", "unsw", "both"], default="both")
    parser.add_argument("--split",   choices=["train", "val", "test", "all"], default="all")
    parser.add_argument("--window",  type=int, default=None,
                        help="Override window size (default: 500 for CIC, 200 for UNSW)")
    parser.add_argument("--max_graphs", type=int, default=None,
                        help="Limit graphs per split for quick testing")
    args = parser.parse_args()

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    graphs_dir = ROOT / "data" / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    # ── CIC-IDS2017 ──────────────────────────────────────────────────────────
    if args.dataset in ("cic", "both"):
        window = args.window or 500
        feat_path = CFG.cic_processed / "feature_names.json"
        for split in splits:
            csv_path = CFG.cic_processed / f"{split}.csv"
            if not csv_path.exists():
                log.warning(f"Missing: {csv_path} — run preprocessing first.")
                continue
            graphs = build_cicids_graphs(
                csv_path          = csv_path,
                feature_names_path= feat_path,
                window_size       = window,
                min_edges         = 5,
                max_graphs        = args.max_graphs,
            )
            save_path = graphs_dir / "cic" / f"{split}_graphs.pt"
            save_graphs(graphs, save_path)

        # Also build zero-day graphs (use smaller window so enough graphs exist for sequences)
        zd_csv = CFG.cic_processed / "zeroday_held_out.csv"
        if zd_csv.exists():
            zd_window = min(window, 50)
            zd_graphs = build_cicids_graphs(
                csv_path          = zd_csv,
                feature_names_path= feat_path,
                window_size       = zd_window,
                min_edges         = 1,
            )
            save_graphs(zd_graphs, graphs_dir / "cic" / "zeroday_graphs.pt")

    # ── UNSW-NB15 ────────────────────────────────────────────────────────────
    if args.dataset in ("unsw", "both"):
        window = args.window or 200
        feat_path = CFG.unsw_processed / "feature_names.json"
        for split in splits:
            csv_path = CFG.unsw_processed / f"{split}.csv"
            if not csv_path.exists():
                log.warning(f"Missing: {csv_path} — run preprocessing first.")
                continue
            graphs = build_unsw_graphs(
                csv_path          = csv_path,
                feature_names_path= feat_path,
                window_size       = window,
                min_edges         = 3,
                max_graphs        = args.max_graphs,
            )
            save_path = graphs_dir / "unsw" / f"{split}_graphs.pt"
            save_graphs(graphs, save_path)

    log.info("\nGraph building complete!")
    log.info(f"Graphs saved to: {graphs_dir}")


if __name__ == "__main__":
    main()
