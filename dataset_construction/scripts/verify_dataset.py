#!/usr/bin/env python3
"""
Verify Hedgementation dataset directly matching Google Drive export naming:
{id}_X.tif, {id}_X_cloud.tif, {id}_Y.tif, {id}_Y_id.tif, {id}_rpg.npy, {id}_X_aef.tif
"""
import argparse
import sys
from pathlib import Path

# Add dataset_construction to path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.dataset_verifier import DatasetVerifier, _ensure_logger_visible, logger
from hedgementation_utils.io.io_manager import HedgementationIOManager

def main():
    parser = argparse.ArgumentParser(description="Verify downloaded Hedgementation dataset.")
    parser.add_argument("dataset_root", default="Sentinel_2", nargs="?", help="Path to dataset root folder.")
    parser.add_argument("--start", type=int, default=0, help="Start index in metadata.")
    parser.add_argument("--limit", type=int, default=2995, help="Number of patches to verify.")
    parser.add_argument("--ids", type=int, nargs="+", default=None, help="Specific IDs to verify.")
    parser.add_argument("--max-concurrent", type=int, default=16, help="Concurrency.")
    parser.add_argument("--suppress", nargs="+", default=None, help="Categories to suppress.")
    parser.add_argument("--verbose", action="store_true", help="Print details of defects.")
    args = parser.parse_args()

    _ensure_logger_visible(logger)

    mgr = HedgementationIOManager(
        dataset_root=args.dataset_root,
        X_dir="hedgementation_1_3_X",
        y_dir="hedgementation_1_3_y",
        X_cloud_dir="hedgementation_1_3_X_cloud",
        y_id_dir="hedgementation_1_3_y_id",
        rpg_mask_dir="hedgementation_1_3_rpg",
        aef_dir="hedgementation_1_3_aef",
        X_pattern="{}_X",
        y_pattern="{}_Y",
        X_cloud_pattern="{}_X_cloud",
        y_id_pattern="{}_Y_id",
        rpg_pattern="{}_rpg",
        aef_pattern="{}_X_aef"
    )

    verifier = DatasetVerifier(
        dataset_root=args.dataset_root,
        manager=mgr,
        max_concurrent=args.max_concurrent,
        X_folder="hedgementation_1_3_X",
        X_cloud_folder="hedgementation_1_3_X_cloud",
        y_folder="hedgementation_1_3_y",
        y_id_folder="hedgementation_1_3_y_id",
        rpg_unbuffered_folder="hedgementation_1_3_rpg"
    )

    # Align internal patterns with Google Drive export conventions
    verifier.data_types["X"]["pattern"] = "{}_X.tif"
    verifier.data_types["X_cloud"]["pattern"] = "{}_X_cloud.tif"
    verifier.data_types["y"]["pattern"] = "{}_Y.tif"
    verifier.data_types["y_id"]["pattern"] = "{}_Y_id.tif"
    verifier.data_types["rpg_unbuffered"]["pattern"] = "{}_rpg.npy"

    verifier.verify_ids(
        ids=args.ids,
        start=args.start,
        limit=args.limit,
        suppress=args.suppress,
        verbose=args.verbose
    )

if __name__ == "__main__":
    main()
