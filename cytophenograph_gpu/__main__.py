"""Command-line entry point for the independent GPU cytometry pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Integrate flow cytometry with CytoVI on GPU")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--markers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cofactor", type=float, required=True)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--neighbors", type=int, default=30)
    parser.add_argument("--resolution", type=float, default=1.0)
    return parser.parse_args()


def load_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path, sep="\t", dtype=str)
    required = {"Sample", "Path", "Batch", "Donor", "Condition"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    if manifest.empty or manifest[list(required)].isna().any().any():
        raise ValueError("Manifest contains no samples or missing required values")
    if manifest["Sample"].duplicated().any():
        raise ValueError("Sample identifiers must be unique")
    if manifest["Batch"].nunique() < 2:
        raise ValueError("CytoVI integration needs at least two technical batches")
    if pd.crosstab(manifest["Batch"], manifest["Condition"]).gt(0).sum(axis=1).eq(1).all() and manifest["Condition"].nunique() > 1:
        raise ValueError("Batch and condition are confounded across all batches")
    manifest["Path"] = manifest["Path"].map(
        lambda value: str((path.parent / value).resolve()) if not Path(value).is_absolute() else value
    )
    for file_path in manifest["Path"]:
        if not Path(file_path).is_file():
            raise FileNotFoundError(file_path)
    return manifest


def load_markers(path: Path) -> list[str]:
    markers = [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    if not markers or len(markers) != len(set(markers)):
        raise ValueError("Marker list must be nonempty and contain unique names")
    return markers


def load_sample(row: pd.Series, markers: list[str]):
    import anndata as ad
    from scvi.external import cytovi

    path = Path(row["Path"])
    if path.suffix.lower() == ".fcs":
        sample = cytovi.read_fcs(str(path))
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        if frame.columns.duplicated().any():
            raise ValueError(f"Duplicate marker columns: {path}")
        sample = ad.AnnData(frame)
    else:
        raise ValueError(f"Expected CSV or FCS: {path}")

    absent = set(markers).difference(sample.var_names)
    if absent:
        raise ValueError(f"Markers absent from {path}: {sorted(absent)}")
    sample = sample[:, markers].copy()
    values = np.asarray(sample.X, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"Nonfinite or invalid intensities: {path}")
    sample.X = values
    sample.obs_names = [f"{row['Sample']}:{i}" for i in range(sample.n_obs)]
    for column in ("Sample", "Batch", "Donor", "Condition"):
        sample.obs[column] = row[column]
    return sample


def run(args: argparse.Namespace) -> None:
    import anndata as ad
    import cupy as cp
    import rapids_singlecell as rsc
    import scvi
    import torch

    if not torch.cuda.is_available() or cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("No CUDA GPU visible to PyTorch and CuPy")
    if not hasattr(scvi.external, "CYTOVI"):
        raise RuntimeError("Installed scvi-tools has no scvi.external.CYTOVI")
    if args.cofactor <= 0 or args.max_epochs < 1 or args.neighbors < 2 or args.resolution <= 0:
        raise ValueError("Cofactor, epochs, neighbors and resolution must be positive")
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")

    manifest = load_manifest(args.manifest)
    markers = load_markers(args.markers)
    samples = [load_sample(row, markers) for _, row in manifest.iterrows()]
    data = ad.concat(samples, join="inner", merge="same")
    if data.n_obs <= args.neighbors or data.n_vars != len(markers):
        raise ValueError("Insufficient cells or inconsistent marker panel")
    data.obs_names_make_unique()
    data.layers["raw_value"] = data.X.copy()
    transformed = np.arcsinh(np.asarray(data.X, dtype=np.float32) / args.cofactor)
    data.layers["arcsinh"] = transformed
    minimum = transformed.min(axis=0)
    span = transformed.max(axis=0) - minimum
    if np.any(span == 0):
        raise ValueError("At least one selected marker has constant intensity")
    data.layers["scaled"] = ((transformed - minimum) / span).astype(np.float32)
    data.obs["Batch"] = data.obs["Batch"].astype("category")
    data.obs["Donor"] = data.obs["Donor"].astype("category")

    args.output.mkdir(parents=True)
    scvi.settings.seed = 42
    scvi.external.CYTOVI.setup_anndata(
        data, layer="scaled", batch_key="Batch", sample_key="Donor"
    )
    model = scvi.external.CYTOVI(data)
    model.train(max_epochs=args.max_epochs, accelerator="gpu", devices=1,
                n_epochs_kl_warmup=min(50, args.max_epochs))
    model.save(str(args.output / "CytoVI_model"), save_anndata=False)
    data.obsm["X_CytoVI"] = cp.asarray(model.get_latent_representation(), dtype=cp.float32)

    rsc.pp.neighbors(data, n_neighbors=args.neighbors, use_rep="X_CytoVI", rng=42)
    rsc.tl.umap(data, min_dist=0.5, rng=42)
    rsc.tl.leiden(data, resolution=args.resolution, rng=42, key_added="leiden")
    rsc.get.anndata_to_CPU(data, convert_all=True)
    data.write_h5ad(args.output / "cytometry_gpu.h5ad")
    data.obs[["Sample", "Batch", "Donor", "Condition", "leiden"]].to_csv(
        args.output / "cell_clusters.tsv", sep="\t"
    )
    summary = {
        "cells": data.n_obs,
        "markers": data.n_vars,
        "samples": len(manifest),
        "batches": manifest["Batch"].nunique(),
        "cofactor": args.cofactor,
        "max_epochs": args.max_epochs,
        "neighbors": args.neighbors,
        "resolution": args.resolution,
        "seed": 42,
        "scvi_tools": scvi.__version__,
        "torch": torch.__version__,
        "rapids_singlecell": rsc.__version__,
    }
    (args.output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
