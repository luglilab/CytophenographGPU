"""Command-line entry point for the independent GPU cytometry pipeline."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Integrate flow cytometry with HarmonyGPU and CytoVI")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--markers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cofactor", type=float, required=True)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--neighbors", type=int, default=30)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--integration", choices=("both", "harmonygpu", "cytovi"), default="both")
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


def build_embedding_outputs(data, embedding: np.ndarray, method_dir: Path,
                            embedding_key: str, method: str, args,
                            manifest: pd.DataFrame) -> None:
    import anndata as ad
    import cupy as cp
    import cudf
    import cugraph
    from cuml.manifold import UMAP
    from cuml.neighbors import NearestNeighbors

    if not np.isfinite(embedding).all():
        raise RuntimeError(f"{method} returned nonfinite embedding values")
    method_dir.mkdir(parents=True, exist_ok=True)
    result = data.copy()
    result.obsm[embedding_key] = embedding
    free_bytes, _ = cp.cuda.runtime.memGetInfo()
    graph_bytes = data.n_obs * args.neighbors * 64
    if graph_bytes > 0.7 * free_bytes:
        raise MemoryError("Estimated GPU graph workspace exceeds 70% of available VRAM")
    latent_gpu = cp.asarray(embedding)
    embedding = UMAP(
        n_neighbors=args.neighbors, min_dist=0.5, random_state=42,
        output_type="cupy"
    ).fit_transform(latent_gpu)
    result.obsm["X_umap"] = cp.asnumpy(embedding)

    search = NearestNeighbors(n_neighbors=args.neighbors + 1, output_type="cupy")
    search.fit(latent_gpu)
    distances, indices = search.kneighbors(latent_gpu)
    self_indices = cp.arange(data.n_obs, dtype=indices.dtype)[:, None]
    order = cp.argsort(cp.where(indices == self_indices, cp.inf, distances), axis=1)
    neighbors = cp.take_along_axis(indices, order[:, :args.neighbors], axis=1)
    distances = cp.take_along_axis(distances, order[:, :args.neighbors], axis=1)
    source = cp.repeat(cp.arange(data.n_obs, dtype=neighbors.dtype), args.neighbors)
    destination = neighbors.ravel()
    edges = cudf.DataFrame({
        "source": cp.minimum(source, destination),
        "destination": cp.maximum(source, destination),
        "weight": (1.0 / (1.0 + distances.ravel())).astype(cp.float32),
    })
    edges = edges[edges["source"] != edges["destination"]]
    edges = edges.groupby(["source", "destination"], as_index=False).mean()
    graph = cugraph.Graph(directed=False)
    graph.from_cudf_edgelist(edges, source="source", destination="destination", edge_attr="weight")
    partitions, modularity = cugraph.leiden(graph, resolution=args.resolution, random_state=42)
    partitions = partitions.sort_values("vertex")
    vertices = partitions["vertex"].to_numpy()
    labels = partitions["partition"].to_numpy()
    if len(labels) != data.n_obs or not np.array_equal(vertices, np.arange(data.n_obs)):
        raise RuntimeError("Leiden did not label every cell")
    result.obs["leiden"] = pd.Categorical(labels.astype(str))
    result.write_h5ad(method_dir / "cytometry_gpu.h5ad")
    result.obs[["Sample", "Batch", "Donor", "Condition", "leiden"]].to_csv(
        method_dir / "cell_clusters.tsv", sep="\t"
    )
    summary = {
        "integration": method,
        "embedding": embedding_key,
        "cells": result.n_obs,
        "markers": result.n_vars,
        "samples": len(manifest),
        "batches": manifest["Batch"].nunique(),
        "cofactor": args.cofactor,
        "max_epochs": args.max_epochs,
        "neighbors": args.neighbors,
        "resolution": args.resolution,
        "seed": 42,
        "torch": __import__("torch").__version__,
        "harmony_pytorch": version("harmony-pytorch") if method == "HarmonyGPU" else None,
        "scvi_tools": (
            __import__("scvi").__version__ if method == "CytoVI" else None
        ),
        "cuml": __import__("cuml").__version__,
        "cugraph": cugraph.__version__,
        "leiden_modularity": float(modularity),
    }
    (method_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def run(args: argparse.Namespace) -> None:
    import anndata as ad
    import cupy as cp
    import scvi
    import torch
    from cuml.decomposition import PCA

    if not torch.cuda.is_available() or cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("No CUDA GPU visible to PyTorch and CuPy")
    if args.integration in {"cytovi", "both"} and not hasattr(scvi.external, "CYTOVI"):
        raise RuntimeError("Installed scvi-tools has no scvi.external.CYTOVI")
    if args.cofactor <= 0 or args.max_epochs < 1 or args.neighbors < 2 or args.resolution <= 0 or args.threads < 1:
        raise ValueError("Cofactor, epochs, neighbors, resolution and threads must be positive")
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")

    manifest = load_manifest(args.manifest)
    markers = load_markers(args.markers)
    samples = [load_sample(row, markers) for _, row in manifest.iterrows()]
    data = ad.concat(samples, join="inner", merge="same")
    if data.n_obs <= args.neighbors or data.n_vars != len(markers):
        raise ValueError("Insufficient cells or inconsistent marker panel")
    host_gib = data.n_obs * data.n_vars * 4 * 3 / 1024**3
    print(f"Loaded {data.n_obs:,} cells, {data.n_vars} markers; three intensity arrays need about {host_gib:.2f} GiB RAM")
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

    if args.integration in {"harmonygpu", "both"}:
        from harmony import harmonize

        n_pcs = min(30, data.n_vars - 1)
        pcs = PCA(n_components=n_pcs, output_type="numpy").fit_transform(
            cp.asarray(data.layers["scaled"])
        )
        data.obsm["X_pca"] = np.asarray(pcs, dtype=np.float32)
        corrected = harmonize(
            data.obsm["X_pca"], data.obs, batch_key="Batch", use_gpu=True,
            random_state=42, n_jobs=min(8, args.threads), verbose=True,
        )
        data.obsm["X_HarmonyGPU"] = np.asarray(corrected, dtype=np.float32)
        build_embedding_outputs(
            data, data.obsm["X_HarmonyGPU"], args.output / "HarmonyGPU",
            "X_HarmonyGPU", "HarmonyGPU", args, manifest,
        )

    if args.integration in {"cytovi", "both"}:
        scvi.settings.seed = 42
        scvi.external.CYTOVI.setup_anndata(
            data, layer="scaled", batch_key="Batch", sample_key="Donor"
        )
        model = scvi.external.CYTOVI(data)
        model.train(max_epochs=args.max_epochs, accelerator="gpu", devices=1,
                    n_epochs_kl_warmup=min(50, args.max_epochs))
        cytovi_dir = args.output / "CytoVI"
        cytovi_dir.mkdir()
        model.save(str(cytovi_dir / "CytoVI_model"), save_anndata=False)
        data.obsm["X_CytoVI"] = np.asarray(model.get_latent_representation(), dtype=np.float32)
        build_embedding_outputs(
            data, data.obsm["X_CytoVI"], args.output / "CytoVI",
            "X_CytoVI", "CytoVI", args, manifest,
        )


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
