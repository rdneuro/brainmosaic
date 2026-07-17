# brainmosaic

**Spectral mesh parcellation, HKS/WKS fusion, and spatially-aware partition inference for brain surfaces.**

`brainmosaic` turns Laplace–Beltrami spectral shape descriptors (Heat Kernel
Signature, Wave Kernel Signature) computed on triangulated brain surfaces into
**spatially-contiguous parcellations**, and validates them with statistics that
respect spatial autocorrelation on **surfaces with a boundary** (e.g. the
unfolded hippocampal sheet from HippUnfold, where the spin test is invalid).

It is organised around three method fronts:

| Front | Problem | brainmosaic's answer |
|------|---------|------------------|
| **A. Fusion** | A 3-D HKS block and a 50-D WKS block fused naively lets one dominate | **Multiple Factor Analysis** block-balancing (divide each block by its first singular value) as the default; **multiple-kernel k-means** with learned, L2-regularised weights for interpretable per-scale importance |
| **B. Inference** | ARI/NMI ignore space; the spin test needs a sphere | **spARI/spRI**, **eigenstrapping** (geometric-eigenmode rotation, works on bounded surfaces), **BrainSMASH** variograms, and **paired** ipsi/contra permutation |
| **C. ddCRP (priority)** | Sum-of-similarities scoring collapses everything into one cluster | distance-dependent **CRP** with the correct **NIW collapsed marginal likelihood**, on **fPCA-compressed** HKS/WKS curves, contiguity by mesh-adjacency-restricted links |

> **Performance:** the ddCRP sampler maintains incremental per-component sufficient statistics (the cluster scatter is never recomputed inside the candidate loop) and caches the NIW marginal per cluster, so it scales to dense surfaces (~1-3 s/draw at ~7k vertices, ~40-50x faster than a naive recompute). Pass `n_components` to `cluster_ddcrp` to PCA-whiten the descriptors for a further speedup and better conditioning.


## Design principles

- **CPU reference path runs with only** `numpy scipy scikit-learn matplotlib seaborn networkx rich`. Everything heavier (torch/jax/cupy, pymc/nutpie/numpyro/blackjax, nibabel, pyvista, multipers, POT, eigenstrapping, brainsmash, scikit-fda, hdbscan) is an **optional, lazily-imported** extra.
- **Four numerical backends** — `cpu`, `torch`, `cupy`, `jax` — for the expensive routines (eigendecomposition, descriptors), selected per call.
- **Four Bayesian backends** — `nutpie`, `pymc`, `numpyro`, `blackjax` — and **every** Bayesian analysis uses a fixed budget of **6000 draws / 2000 tunes**.
- **Rich progress bars** on long loops (ddCRP Gibbs, surrogate generation).
- **VRAM-aware**: periodic CUDA synchronisation guard (`SyncCounter`) for long SpMV loops, `total_memory`-based device reporting, and disk-friendly multi-subject patterns.

## Installation

```bash
# core (CPU reference path)
pip install -e .

# add what you need
pip install -e ".[torch]"     # GPU numerical backend
pip install -e ".[bayes]"     # pymc + nutpie + numpyro + blackjax + arviz
pip install -e ".[neuro]"     # nibabel + potpourri3d + lapy
pip install -e ".[spatial]"   # brainsmash + eigenstrapping + scikit-fda
pip install -e ".[extras]"    # POT + multipers + hdbscan + leidenalg
pip install -e ".[tuning]"    # optuna + hyperopt + botorch (data-driven autotuning)
pip install -e ".[viz]"       # pyvista
pip install -e ".[all]"       # everything except platform GPU wheels
```

Conda: `conda env create -f environment.yml`. Container: `singularity build brainmosaic.sif Singularity.def`.

## Quickstart

```python
import brainmosaic
from brainmosaic.core import decompose_laplacian, heat_kernel_signature, wave_kernel_signature, adjacency_list
from brainmosaic.fusion import fuse_mfa
from brainmosaic.clustering.spatial import cluster_ddcrp, NIWPrior

vertices, faces = brainmosaic.io.load_surface("sub-01_hippo.surf.gii")   # or your mesh

eig = decompose_laplacian(vertices, faces, n_modes=200, backend="torch")  # GPU
hks = heat_kernel_signature(eig, n_scales=16)
wks = wave_kernel_signature(eig, n_scales=50)

X = fuse_mfa({"hks": hks, "wks": wks}).fused          # block-balanced fusion
adj = adjacency_list(faces, vertices.shape[0])
res = cluster_ddcrp(X, adj, decay_kind="window", decay_scale=1.0,
                    prior=NIWPrior.from_data(X), chains=4)

print("K =", len(set(res.labels)), "R-hat(K) =", res.rhat_n_clusters)
```

See `examples/example_pipeline.py` for a full Spyder `# %%` cell pipeline running
all three fronts end-to-end, including the functional ddCRP, eigenstrapping
nulls, spARI, and the publication overview figure.

## Package layout

```
brainmosaic/
  backend/        cpu/torch/cupy/jax dispatch; bayesian sampler dispatch; VRAM/sync
  io/             GIFTI/FreeSurfer/npz surfaces & scalars; clinical tables;
                  freesurfer (whole-brain + marching-cubes seg->surface);
                  hippunfold loader; parcellation-agnostic label transfer
  core/           cotangent LBO, generalized eigensolver, HKS/WKS/SI-HKS, geometry
  preprocessing/  cleaning, masking, scaling, fPCA, optional harmonization
  fusion/         MFA (default), MKKM (learned weights), hybrid distance,
                  topological (multipers) & optimal-transport (POT) cross-checks
  clustering/
    spatial/      ddCRP (NIW), Louvain/Leiden, HDBSCAN, Ward-spatial, GMM+Potts
    spacetime/    functional ddCRP (fPCA), ST-GNMF, ST-DBSCAN
    consensus     co-association ensemble + per-vertex stability
  statistics/     spARI/VI/ARI/NMI; eigenstrapping/brainsmash nulls; cluster
                  quality (energy distance, RSA, Mantel); paired tests + FDR
    atlas         cluster-vs-atlas: ARI/AMI/NMI/VI, Dice, spectral homogeneity,
                  size-matched random-parcellation nulls
    bayesian      hierarchical paired difference; Bayesian cluster confirmation
  tuning/         data-driven ddCRP hyperparameter search (optuna/hyperopt/botorch)
  eda/            mesh/descriptor/partition QC, pre & post
  viz/            publication style, surface renders, partition panels
  utils/          rich progress, logging, reproducible seeding
```

## Physically-meaningful contiguity

Pass mesh `vertices` to `cluster_ddcrp`/`autotune_ddcrp` (or precompute with `core.edge_distances` / `core.adjacency_with_distances`) so the ddCRP decay uses **real Euclidean edge distances** instead of treating every neighbour as equidistant. With `decay_kind="exponential"` or `"logistic"`, the decay then modulates contiguity by physical distance; `autotune_ddcrp` additionally rescales its `decay_scale` search bounds to the mesh's median edge length, so the same call works on millimetre hippocampal meshes and unit-sphere test meshes alike.

## Data-driven tuning (no more guessing `psi_scale`)

The ddCRP's NIW prior scale controls how readily it forms clusters; set it badly
and everything collapses into one parcel. Instead of hand-tuning, let
`brainmosaic` pick the hyperparameters from the data:

```python
from brainmosaic.tuning import autotune_ddcrp

tuned = autotune_ddcrp(
    X, adjacency_list,
    backend="optuna",          # or "hyperopt", "botorch", "random" (fallback)
    n_trials=40,
    objective="silhouette",    # or "intra_inter", "calinski_harabasz", "stability", "evidence"
    spatial_distance=geodesic, # for the spatial silhouette
    refit=True,                # refit at full budget with the best params
)
print(tuned.best_params)       # decay_kind, decay_scale, alpha, kappa0, nu0_offset, psi_scale
labels = tuned.refit_result.labels
```

Every objective has an **anti-degeneracy guard**: partitions that collapse to
K=1 or shatter into singletons are scored `-1e6`, so the optimiser is steered
toward genuine structure (and correctly reports when no separable structure
exists). `autotune_ddcrp_functional` does the same for the fPCA curve path.

## Whole-brain inputs and atlas comparison

brainmosaic works on any triangle mesh, so beyond HippUnfold it handles whole
cortical hemispheres and subcortical structures:

```python
import brainmosaic as bm

# HippUnfold (mesh + thickness/curvature/gyrification, ready for fuse_mfa)
hf = bm.io.load_hippunfold("/data/hippunfold", subject="001", hemi="L", density="0p5mm")
verts, faces, blocks = hf["vertices"], hf["faces"], hf["metrics"]

# FreeSurfer cortex
v, f = bm.io.load_freesurfer_surface("$SUBJECTS_DIR", "sub-001", "lh", surf="white")

# FreeSurfer subcortex: aseg label -> surface via marching cubes (Lewiner,
# Gaussian-smoothed mask, Taubin shrink-free smoothing)
vh, fh = bm.io.segmentation_to_surface("aseg.mgz",
                                       label_ids=bm.io.ASEG_LABELS["Left-Hippocampus"],
                                       return_frame="tkr")
```

Put **any** atlas onto a mesh (parcellation-agnostic), then test the data-driven
clusters against it with the size-matched-null framework of Arslan 2018:

```python
# any labelled volume (Schaefer/Brainnetome/AAL/aparc+aseg) -> mesh vertices
atlas_labels, assigned = bm.io.assign_volume_labels_to_mesh(verts_world, "atlas.nii.gz",
                                                            neighborhood=1)

report = bm.statistics.cluster_atlas_concordance(
    cluster_labels, atlas_labels, adjacency_list=adj, coords=verts, n_null=1000)
report["metrics"]      # ARI, AMI, NMI, VI
report["overlap"]      # mean best-Dice
report["spARI"]        # spatially-aware ARI
report["ari_null"]     # observed ARI vs a SIZE-MATCHED random contiguous null (z, p)
```

The guiding rule from the parcellation-evaluation literature (Arslan 2018;
Eickhoff 2015; Craddock 2012): **never report ARI/NMI/VI or homogeneity on their
own** — they are confounded by parcel number and size. brainmosaic always pairs
them with a size-matched random-parcellation null (`random_parcellation`,
`homogeneity_vs_null`, the `ari_null` field above). For a small clinical cohort,
compare per subject and aggregate with `aggregate_across_subjects` (median +
bootstrap CI) rather than a single group statistic.

## Three-stage build plan (implemented)

1. **Stage 1** — MFA block-balancing + spARI/eigenstrapping nulls (the safe, principled defaults).
2. **Stage 2** — the priority: ddCRP with NIW marginal likelihood (spatial and functional), plus MKKM learned weights.
3. **Stage 3** — topological (multipers bifiltration) and optimal-transport (POT) **cross-checks**: where independent methods agree (high spARI under an eigenstrapping null), confidence rises.

## Caveats (read before publishing)

- **spARI/spRI here is a documented reimplementation, `validated_against_R=False`.** Validate against the original R package (Yan, Feng & Luo 2025) before using in a paper.
- **No spatial null perfectly controls FPR** under heterogeneous smoothness; report sensitivity to the null choice (eigenstrapping vs BrainSMASH).
- **Multiparameter persistence and Wasserstein clustering are high-variance at small n** — use as cross-checks, not primary drivers.
- The harmonization toggle **cannot remove a confound that is perfectly confounded with group**; run harmonized *and* raw and report both.

## Key references

Reuter et al. 2006 (ShapeDNA); Sun et al. 2009 (HKS); Aubry et al. 2011 (WKS);
Abdi, Williams & Valentin 2013 (MFA); Gönen & Margolin 2014 (MKKM);
Blei & Frazier 2011 and Baldassano et al. 2015 (ddCRP); Murphy 2007/2012 (NIW
marginal likelihood); Janssen et al. 2016 (CAESAR / functional ddCRP);
Koussis, Pang et al. 2025 (eigenstrapping); Bazinet, Liu & Misic 2025 (spin-test
invalidity off-sphere); Burt et al. 2020 (BrainSMASH); Yan, Feng & Luo 2025
(spARI); DeKraker et al. 2022 (HippUnfold).

## License

MIT.
