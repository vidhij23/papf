#!/usr/bin/env python3
"""
YhUN ask: how stable are discovered personas across UMAP seeds and
hyperparameters?

Protocol:
- 10 UMAP random seeds at fixed hyperparams (the deployed setting), HDBSCAN
  min_cluster_size=25 on each embedding -> pairwise Adjusted Rand Index (ARI)
  across seeds + distribution of K.
- Hyperparameter grid at fixed seed: n_neighbors x n_components x
  min_cluster_size -> ARI vs the deployed configuration.
Run per dataset with --dir.
"""
import json
import os
import sys
import itertools
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
import umap
import hdbscan

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
if '--dir' in sys.argv:
    OUT_DIR = sys.argv[sys.argv.index('--dir') + 1]

df = pd.read_csv(os.path.join(OUT_DIR, 'psi_features.csv'))
SPS_EXCLUDE = ['authority_deference', 'loyalty_foundation', 'authority_foundation'] \
    if 'anes' in OUT_DIR else []
drop = {'vote_choice', 'INTERNAL_ID', *SPS_EXCLUDE}
feature_cols = [c for c in df.columns if c not in drop and not c.startswith('demo_')]
X = StandardScaler().fit_transform(df[feature_cols].values)
print(f"{OUT_DIR}: {len(df)} rows, clustering on {len(feature_cols)} features")

DEPLOYED = dict(n_components=9 if 'anes' in OUT_DIR else 8,
                n_neighbors=25 if 'anes' in OUT_DIR else 20,
                mcs=25)


def cluster(X, n_components, n_neighbors, mcs, seed):
    emb = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors,
                    min_dist=0.1, random_state=seed).fit_transform(X)
    labels = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=10).fit_predict(emb)
    if (labels == -1).any() and (labels >= 0).any():
        mask = labels >= 0
        nn = NearestNeighbors(n_neighbors=1).fit(emb[mask])
        ml = labels[mask]
        for i in np.where(labels == -1)[0]:
            labels[i] = ml[nn.kneighbors([emb[i]], return_distance=False)[0][0]]
    return labels


# ------------------------------------------------------------- seed stability
print("\n[1] Seed stability (10 seeds, deployed hyperparams)")
seed_labels = {}
for seed in range(10):
    lab = cluster(X, DEPLOYED['n_components'], DEPLOYED['n_neighbors'], DEPLOYED['mcs'], seed)
    seed_labels[seed] = lab
    print(f"  seed={seed}: K={len(set(lab))}")

aris = []
for a, b in itertools.combinations(range(10), 2):
    aris.append(adjusted_rand_score(seed_labels[a], seed_labels[b]))
aris = np.array(aris)
ks = [len(set(l)) for l in seed_labels.values()]
print(f"  K across seeds: min={min(ks)} max={max(ks)} (mode={max(set(ks), key=ks.count)})")
print(f"  Pairwise ARI: mean={aris.mean():.3f}  min={aris.min():.3f}  max={aris.max():.3f}")

# ---------------------------------------------------- hyperparameter stability
print("\n[2] Hyperparameter grid vs deployed config (seed=42)")
ref = cluster(X, DEPLOYED['n_components'], DEPLOYED['n_neighbors'], DEPLOYED['mcs'], 42)
grid_results = []
for nc, nn_, mcs in itertools.product([8, 10], [15, 30], [25, 100]):
    lab = cluster(X, nc, nn_, mcs, 42)
    ari = adjusted_rand_score(ref, lab)
    grid_results.append({'n_components': nc, 'n_neighbors': nn_, 'mcs': mcs,
                         'K': len(set(lab)), 'ari_vs_deployed': float(ari)})
    print(f"  nc={nc} nn={nn_} mcs={mcs:>3d}: K={len(set(lab)):>2d}  ARI vs deployed={ari:.3f}")

grid_aris = [g['ari_vs_deployed'] for g in grid_results]
print(f"\n  Grid ARI vs deployed: mean={np.mean(grid_aris):.3f} min={np.min(grid_aris):.3f}")

with open(os.path.join(OUT_DIR, 'persona_stability_results.json'), 'w') as f:
    json.dump({
        'deployed': DEPLOYED,
        'seed_stability': {'K_values': ks,
                           'pairwise_ari_mean': float(aris.mean()),
                           'pairwise_ari_min': float(aris.min()),
                           'pairwise_ari_max': float(aris.max())},
        'grid_results': grid_results,
    }, f, indent=2)
print("Saved persona_stability_results.json")
