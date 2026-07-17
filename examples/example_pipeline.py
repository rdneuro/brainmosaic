"""brainmosaic — exemplo de pipeline completo (células Spyder `# %%`).

Roda as três frentes numa malha sintética (ou substitua pela sua malha do
HippUnfold). Execute célula a célula no Spyder. Nenhuma análise é disparada na
importação; cada bloco é explícito.

Frentes:
  A) Fusão HKS/WKS balanceada por MFA  (+ MKKM com pesos aprendidos)
  B) Inferência espacialmente honesta   (eigenstrapping, spARI, teste pareado)
  C) ddCRP contíguo (NIW) e ddCRP funcional (fPCA das curvas HKS/WKS)
"""

# %% [0] Imports e estilo
import numpy as np
import matplotlib.pyplot as plt

import brainmosaic
from brainmosaic.core import (
    decompose_laplacian, heat_kernel_signature, wave_kernel_signature,
    adjacency_list, adjacency_matrix, geodesic_distance_matrix, default_time_scales,
)
from brainmosaic.fusion import fuse_mfa, fuse_mkkm
from brainmosaic.clustering.spatial import cluster_ddcrp, NIWPrior
from brainmosaic.clustering.spacetime import cluster_ddcrp_functional
from brainmosaic.clustering import co_association_matrix, consensus_partition
from brainmosaic.statistics import (
    spatial_rand_index, eigenstrapping_surrogates, wilcoxon_paired,
    intra_inter_homogeneity,
)
from brainmosaic.eda import pipeline_report, print_report
from brainmosaic.viz import publication_style, partition_overview
from brainmosaic.utils import set_global_seed

rng = set_global_seed(0)
print("brainmosaic", brainmosaic.__version__, "| backends:", brainmosaic.backend.available_backends())


# %% [1] Malha de exemplo (substitua por io.load_surface('sub-XX_hippo.surf.gii'))
def make_sphere_mesh(n_sub=4):
    """Icosfera simples para demonstração (troque pela sua malha real)."""
    from scipy.spatial import ConvexHull
    # Pontos quase-uniformes na esfera via Fibonacci.
    n = 1200
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    pts = np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
    hull = ConvexHull(pts)
    return pts.astype(float), hull.simplices.astype(np.int64)

vertices, faces = make_sphere_mesh()
print("malha:", vertices.shape[0], "vértices,", faces.shape[0], "faces")


# %% [2] Núcleo espectral: LBO + HKS + WKS  (use backend='torch' na RTX 3090)
eig = decompose_laplacian(vertices, faces, n_modes=120, backend="cpu")
t_values = default_time_scales(eig.eigenvalues, n_scales=16)
hks = heat_kernel_signature(eig, t_values=t_values, backend="cpu")      # (V, 16)
wks = wave_kernel_signature(eig, n_scales=40, backend="cpu")            # (V, 40)
print("HKS", hks.shape, "| WKS", wks.shape)


# %% [3] QC pré-clusterização
report = pipeline_report(vertices=vertices, faces=faces,
                         descriptors={"hks": hks, "wks": wks})
print_report(report)


# %% [4] FRENTE A — Fusão balanceada por MFA (3D HKS vs 40D WKS sem dominância)
fusion = fuse_mfa({"hks": hks, "wks": wks}, standardize=True)
print("pesos de bloco (1º valor singular):", fusion.block_weights)
X = fusion.fused                                                        # (V, 56)

# Variante com pesos APRENDIDOS por escala (MKKM):
mkkm = fuse_mkkm({"hks": hks, "wks": wks}, n_clusters=6, l2_reg=1.0)
print("pesos MKKM aprendidos:", dict(zip(mkkm.kernel_names, np.round(mkkm.kernel_weights, 3))))


# %% [5] FRENTE C — ddCRP contíguo com verossimilhança marginal NIW
#  Passamos `vertices` para o decay usar distâncias de aresta REAIS (não vizinhos
#  equidistantes); com decay exponencial/logístico isso modula a contiguidade.
adj_list = adjacency_list(faces, vertices.shape[0])
prior = NIWPrior.from_data(X, kappa0=0.1)
res = cluster_ddcrp(
    X, adj_list, decay_kind="exponential", decay_scale=0.3, alpha=1.0, prior=prior,
    n_draws=60, burn_in=40, thin=2, chains=2, vertices=vertices,
    random_state=0, progress=True,
)
print(f"ddCRP: K={len(np.unique(res.labels))}  R-hat(K)={res.rhat_n_clusters:.3f}")


# %% [5b] FRENTE C — autotune dos hiperparâmetros do ddCRP a partir dos dados
#         (escolhe psi_scale/kappa0/alpha/decay sem chute manual; evita colapso K=1)
#         Com `vertices`, as faixas de decay_scale se ajustam à escala da malha.
from brainmosaic.tuning import autotune_ddcrp
geo_for_tuning = geodesic_distance_matrix(vertices, faces, method="graph")
tuned = autotune_ddcrp(
    X, adj_list, backend="optuna", n_trials=30, objective="silhouette",
    spatial_distance=geo_for_tuning, vertices=vertices,
    eval_draws=25, eval_burn_in=15, eval_chains=1,
    random_state=0, progress=True, refit=True,
    refit_kwargs={"n_draws": 200, "burn_in": 100, "chains": 4},
)
print("melhores params:", tuned.best_params)
res = tuned.refit_result  # usa a partição re-ajustada no budget completo
print(f"ddCRP (autotuned): K={len(np.unique(res.labels))}  score={tuned.best_score:.3f}")


# %% [6] FRENTE C — ddCRP FUNCIONAL: agrupa as CURVAS HKS/WKS via fPCA + NIW
res_fun, info = cluster_ddcrp_functional(
    [hks, wks], adj_list, n_fpca=5, decay_kind="window", decay_scale=1.0,
    alpha=1.0, n_draws=60, burn_in=40, thin=2, chains=2, progress=True,
)
print(f"ddCRP funcional: K={len(np.unique(res_fun.labels))}  dim fundida={info['fused_dim']}")


# %% [7] Consenso entre partições (ddCRP, ddCRP-funcional, MKKM)
co = co_association_matrix([res.labels, res_fun.labels, mkkm.labels])
consensus = consensus_partition(co, n_clusters=6)
print("consenso: K =", len(np.unique(consensus)))


# %% [8] FRENTE B — Nulo espacial por eigenstrapping (superfície COM borda)
#         Demonstra um teste de associação mapa-vs-mapa respeitando a SA.
test_map = hks[:, 5]
surr = eigenstrapping_surrogates(
    test_map, eig.eigenvalues, eig.eigenvectors, eig.mass,
    n_surrogates=500, random_state=0,
)                                                                       # (500, V)
target = wks[:, 10]
obs_r = np.corrcoef(test_map, target)[0, 1]
null_r = np.array([np.corrcoef(s, target)[0, 1] for s in surr])
p_spin = float((np.abs(null_r) >= abs(obs_r)).mean())
print(f"correlação HKS×WKS r={obs_r:.3f}  p_eigenstrap={p_spin:.4f}")


# %% [9] FRENTE B — spARI entre duas partições, com distância geodésica
geo = geodesic_distance_matrix(vertices, faces, method="graph")
spari = spatial_rand_index(res.labels, consensus, distance=geo, adjusted=True)
print("spRI =", round(spari["spRI"], 3), "| spARI =", round(spari["spARI"], 3),
      "| validado_contra_R =", spari["validated_against_R"])


# %% [10] FRENTE B — exemplo de teste pareado ipsi vs contra (dados sintéticos)
ipsi = rng.normal(0.5, 1.0, size=20)
contra = rng.normal(0.0, 1.0, size=20)
wilc = wilcoxon_paired(ipsi, contra)
print("Wilcoxon pareado:", {k: round(v, 4) for k, v in wilc.items()})


# %% [11] Figura-resumo de publicação
with publication_style():
    fig = partition_overview(vertices, faces, res.labels, co_association=res.co_association,
                             null=null_r, observed=obs_r)
    plt.show()


# %% [12] QC pós-clusterização
post = pipeline_report(labels=res.labels)
print_report(post)
print("homogeneidade intra/inter:", intra_inter_homogeneity(X, res.labels))


# %% [13] Comparação cluster-vs-atlas (com nulo casado em tamanho — Arslan 2018)
#  Para cérebro inteiro: troque por bm.io.load_freesurfer_surface / segmentation_to_surface
#  e bm.io.assign_volume_labels_to_mesh(verts_world, "schaefer200.nii.gz").
from brainmosaic.statistics import cluster_atlas_concordance, homogeneity_vs_null
# atlas sintético: 4 territórios por sinal do (x, z) da esfera
atlas = ((vertices[:, 2] > 0).astype(int) * 2 + (vertices[:, 0] > 0).astype(int))
report = cluster_atlas_concordance(res.labels, atlas, adjacency_list=adj_list,
                                   coords=vertices, n_null=200, progress=True)
print("ARI:", round(report["metrics"]["ari"], 3),
      "| mean best-Dice:", round(report["overlap"]["mean_best_dice"], 3),
      "| spARI:", round(report["spARI"]["spARI"], 3))
print("ARI vs nulo casado em tamanho: z =", round(report["ari_null"]["z"], 2),
      "p =", round(report["ari_null"]["p"], 3),
      "(z>2 => clusters batem o atlas mais que parcelamento aleatório de mesma granularidade)")
hn = homogeneity_vs_null(X, res.labels, adj_list, n_null=100,
                         method="first_eigenvalue", progress=True)
print("homogeneidade espectral:", round(hn["observed"], 3),
      "| nulo:", round(hn["null_mean"], 3), "| z =", round(hn["z"], 2), "| p =", round(hn["p"], 3))
