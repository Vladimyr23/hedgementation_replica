"""Rebuild the deterministic 1.3 sample metadata from the legacy base asset."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def sample_rows(metadata: pd.DataFrame, parent_rng: np.random.Generator,
                folds: list[int], n_per_fold: int) -> list[int]:
    """Mirror notebooks/construct_dataset/shared_utils.py::sample_gdf."""
    value_pcts = metadata["tile"].value_counts().apply(lambda x: x / len(metadata))
    rows: list[int] = []
    for fold in folds:
        for tile in pd.unique(metadata["tile"]):
            indices = metadata.index[
                (metadata["tile"] == tile) & (metadata["fold"] == fold)
            ]
            if len(indices) == 0:
                continue
            n = int(round(n_per_fold * float(value_pcts.loc[tile])))
            child_rng = np.random.default_rng(parent_rng.integers(0, 2**32))
            selected = child_rng.choice(np.arange(len(indices)), n)
            rows.extend(indices[selected].tolist())
    return rows


def main() -> None:
    env = dotenv_values(PROJECT_ROOT / ".env")
    seed = int(os.environ.get("RANDOM_SEED", env.get("RANDOM_SEED") or 15))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", default="legacy_base_asset.parquet",
        help="Base asset to sample (defaults to the preserved 1.3 legacy source).",
    )
    parser.add_argument(
        "--output",
        default="data/gpkgs/hedgementation_dataset_1.3/initial_metadata.geojson",
    )
    parser.add_argument("--seed", type=int, default=seed)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source = resolve_path(args.source)
    output = resolve_path(args.output)
    record_path = output.with_name("construction_record.json")
    if not source.is_file():
        parser.error(f"Source base asset does not exist: {source}")
    if output.exists() and not args.overwrite:
        parser.error(f"Output already exists; pass --overwrite to replace it: {output}")

    parent_rng = np.random.default_rng(seed=args.seed)
    metadata = pq.read_table(source, columns=["tile", "fold"]).to_pandas()
    metadata = metadata[metadata["tile"] != -1]
    value_pcts = metadata["tile"].value_counts().apply(lambda x: x / len(metadata))
    keep_tiles = list(value_pcts[value_pcts > 0].index.values)
    child_rng = np.random.default_rng(parent_rng.integers(0, 2**32))
    child_rng.shuffle(keep_tiles)
    reverse_tile_groups = {
        tile: group
        for group in range(5)
        for tile in keep_tiles[
            int(group * (len(keep_tiles) / 5)):
            int((group + 1) * (len(keep_tiles) / 5))
        ]
    }

    samples: list[tuple[str, str, list[int]]] = []
    unique_rows: set[int] = set()
    for size_group, n_per_fold in [("small", 600), ("medium", 600), ("large", 1200)]:
        for split, folds in [("train", [0, 1, 2]), ("valid", [3]), ("test", [4])]:
            rows = sample_rows(metadata, parent_rng, folds, n_per_fold)
            samples.append((size_group, split, rows))
            unique_rows.update(rows)

    parquet = pq.ParquetFile(source)
    selected_tables = []
    wanted_rows = sorted(unique_rows)
    source_row = 0
    for batch in parquet.iter_batches(batch_size=512):
        batch_end = source_row + batch.num_rows
        offsets = [row - source_row for row in wanted_rows if source_row <= row < batch_end]
        if offsets:
            table = pa.Table.from_batches([
                batch.take(pa.array(offsets, type=pa.int64()))
            ])
            table = table.append_column(
                "__source_row",
                pa.array([source_row + offset for offset in offsets], type=pa.int64()),
            )
            selected_tables.append(table)
        source_row = batch_end
    if source_row != parquet.metadata.num_rows:
        raise RuntimeError(f"Read {source_row} rows; expected {parquet.metadata.num_rows}")

    selected = pa.concat_tables(selected_tables).sort_by([("__source_row", "ascending")])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hedgementation-sample-") as temp_dir:
        selected_path = Path(temp_dir) / "selected.parquet"
        pq.write_table(selected, selected_path)
        selected_gdf = gpd.read_parquet(selected_path).set_index("__source_row")
        parts = []
        for size_group, split, rows in samples:
            part = selected_gdf.loc[rows].copy()
            part["split"] = split
            part["size_group"] = size_group
            parts.append(part)
        dataset = pd.concat(parts, ignore_index=True)
        dataset["tile_group"] = dataset["tile"].map(reverse_tile_groups)
        dataset["ID_PATCH"] = np.arange(len(dataset), dtype=np.int64)
        dataset.drop(columns=[c for c in ["patch_i", "patch_j"] if c in dataset], inplace=True)
        dataset = gpd.GeoDataFrame(dataset, geometry="geometry", crs=selected_gdf.crs)
        dataset.to_file(output, driver="GeoJSON", index=False)

    counts = dataset["size_group"].value_counts().reindex(["small", "medium", "large"])
    record = {
        "source": str(source),
        "source_rows": int(parquet.metadata.num_rows),
        "assigned_source_rows": int(len(metadata)),
        "seed": args.seed,
        "folds": {"train": [0, 1, 2], "valid": [3], "test": [4]},
        "samples_per_fold": {"small": 600, "medium": 600, "large": 1200},
        "size_group_counts": {key: int(value) for key, value in counts.items()},
        "total_rows": int(len(dataset)),
        "output": str(output),
        "method": "Reproduction of create_dataset_1.3.ipynb sampling logic from legacy_base_asset.parquet.",
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    print(f"output_bytes={output.stat().st_size}")


if __name__ == "__main__":
    main()
