# CytophenographGPU

Independent GPU pipeline for single-cell flow cytometry. Input is a manifest of
compensated, gated CSV or FCS samples with a common antibody panel. It applies
arcsinh transformation, trains CytoVI for technical batch integration, then
computes neighbors, UMAP and Leiden clusters with rapids-singlecell. Outputs are
a model, an AnnData file, cell labels and a run summary.

This project does not import or modify Cytophenograph7.

## Input

Manifest: tab-separated columns `Sample`, `Path`, `Batch`, `Donor`, `Condition`.
Paths may be absolute or relative to the manifest. Each CSV contains numeric
marker columns; each FCS contains compensated intensity channels. Every sample
must have the same marker names. Use `--markers` to select biological markers;
exclude scatter, time, viability and technical channels unless needed for the
specific biological question. Input cells must already pass compensation,
singlet, live-cell and assay quality gates.

## Environment

Use a new Conda environment named `CytophenographGPU`. GPU runtime, RAPIDS,
PyTorch and scvi-tools versions must match the node driver. See
`environment-cuda12.yml` for V100 with CUDA 12.2. Verify `nvidia-smi` and
`torch.cuda.is_available()` before training. Do not install into base.

```bash
conda env create -f environment-cuda12.yml
conda run -n CytophenographGPU env CMAKE_ARGS='-DCMAKE_CUDA_ARCHITECTURES=70-real' \
  python -m pip install rapids-singlecell
conda run -n CytophenographGPU python -m pip install -e .
```

V100 has compute capability 7.0. Prebuilt `rapids-singlecell-cu12` wheels target
Turing (7.5) and newer. Build from source for V100, then verify GPU functions
on a small dataset. The Conda environment alone is not a verified GPU setup.

## Run

```bash
conda run -n CytophenographGPU python -m cytophenograph_gpu \
  --manifest samples.tsv --markers markers.txt --output results/run1 \
  --cofactor 100 --max-epochs 200 --neighbors 30 --resolution 1.0
```

`Batch` must represent technical variation. Do not use condition or donor as
batch when that would erase the signal of interest. Review batch mixing and
condition separation in the embedding, marker distributions, and cluster
stability against an unintegrated analysis. Clusters are observations, not
cell-type annotations. Cells from the same donor are not independent
biological replicates.

CytoVI input uses global marker scaling after arcsinh. Raw compensated
intensities remain in `layers['raw_value']`, transformed intensities in
`layers['arcsinh']`, and model input in `layers['scaled']`. The model's latent
representation is in `obsm['X_CytoVI']`. No corrected intensities are
substituted for observed marker values.
