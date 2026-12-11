"""Does the geometry of learned class vectors recover the BST hierarchy?

Class vectors:
  * CP-JKU: rows of the LLM class-embedding matrix E (m = q^T E), learned jointly
    with the classifier - each BST class gets its own vector.
  * HATR models: rows of the final linear layer of the class predictor.

Tests:
  * within-family vs. between-family mean cosine similarity;
  * representational similarity analysis (RSA): Spearman correlation between the
    cosine-similarity matrix and the taxonomy matrix (1 = same family, 0 = not);
  * agglomerative clustering into 5 groups vs. the 5 BST families (adjusted Rand);
  * a heatmap of the similarity matrix ordered by taxonomy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

from ..core import save_json, top_code


def run(adapter, out_dir: str | Path, vectors: torch.Tensor | None = None, source: str | None = None) -> dict:
    if vectors is None:
        cv = adapter.class_vectors()
        if cv is None:
            return {"skipped": "adapter exposes no class vectors"}
        vectors, source = cv
    names = adapter.evalset.class_names
    V = torch.as_tensor(vectors).float()
    Vn = V / V.norm(dim=1, keepdim=True).clamp_min(1e-12)
    S = (Vn @ Vn.T).numpy()
    tops = [top_code(c) for c in names]
    T = np.array([[1.0 if a == b else 0.0 for b in tops] for a in tops])
    iu = np.triu_indices(len(names), 1)
    rho, p = spearmanr(S[iu], T[iu])
    within = S[iu][T[iu] == 1].mean()
    between = S[iu][T[iu] == 0].mean()
    Z = linkage(V.numpy(), method="average", metric="cosine")
    clusters = fcluster(Z, t=len(set(tops)), criterion="maxclust")
    ari = adjusted_rand_score(tops, clusters)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    order = sorted(range(len(names)), key=lambda i: (tops[i], names[i]))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(S[np.ix_(order, order)], cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(order)), [names[i] for i in order], rotation=90, fontsize=7)
        ax.set_yticks(range(len(order)), [names[i] for i in order], fontsize=7)
        ax.set_title(f"Cosine similarity of class vectors\n({source})", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(out / "class_geometry.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # plotting is optional
        print(f"[class_geometry] plot skipped: {e}")

    summary = {"source": source, "rsa_spearman": float(rho), "rsa_p": float(p),
               "mean_cos_within_family": float(within), "mean_cos_between_family": float(between),
               "cluster_ari_vs_families": float(ari),
               "similarity": {names[i]: {names[j]: float(S[i, j]) for j in range(len(names))}
                              for i in range(len(names))}}
    save_json(summary, out / "class_geometry.json")
    return summary
