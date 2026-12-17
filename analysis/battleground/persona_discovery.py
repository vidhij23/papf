#!/usr/bin/env python3
"""
Persona discovery (Section 3.3.2 / Appendix A): UMAP -> HDBSCAN with
stability-based cluster selection, sweeping HDBSCAN min_cluster_size per
dataset by silhouette score, matching the paper's stated protocol.
"""
import pandas as pd
import numpy as np
import json
import os
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import umap
import hdbscan

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(OUT_DIR, 'psi_features.csv'))
feature_cols = [c for c in df.columns if c not in ('INTERNAL_ID', 'vote_choice') and not c.startswith('demo_')]
X = df[feature_cols].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

N_COMPONENTS = 8  # paper: 8-10; using lower end given reduced (12-feature) input dimensionality
N_NEIGHBORS = 20  # paper: 15-30, midpoint

reducer = umap.UMAP(n_components=N_COMPONENTS, n_neighbors=N_NEIGHBORS, min_dist=0.1, random_state=42)
X_umap = reducer.fit_transform(X_scaled)

# Sweep min_cluster_size (paper: [25, 500]) selecting by silhouette
candidates = [25, 40, 60, 80, 100, 150, 200, 300, 400, 500]
sweep_results = []
best = {'silhouette': -2, 'min_cluster_size': None, 'labels': None}

for mcs in candidates:
    clusterer = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=10)
    labels = clusterer.fit_predict(X_umap)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    if n_clusters < 2:
        sweep_results.append({'min_cluster_size': mcs, 'n_clusters': n_clusters, 'n_noise': n_noise, 'silhouette': None})
        continue
    # silhouette on non-noise points only
    mask = labels != -1
    if mask.sum() < 2 or len(set(labels[mask])) < 2:
        sil = None
    else:
        sil = float(silhouette_score(X_umap[mask], labels[mask]))
    sweep_results.append({'min_cluster_size': mcs, 'n_clusters': n_clusters, 'n_noise': n_noise, 'silhouette': sil})
    if sil is not None and sil > best['silhouette']:
        best = {'silhouette': sil, 'min_cluster_size': mcs, 'labels': labels.copy()}

print("Sweep results:")
for r in sweep_results:
    print(f"  min_cluster_size={r['min_cluster_size']:>4d}  n_clusters={r['n_clusters']:>3d}  "
          f"n_noise={r['n_noise']:>4d}  silhouette={r['silhouette']}")

labels = best['labels']
n_noise = int((labels == -1).sum())
print(f"\nBest: min_cluster_size={best['min_cluster_size']}, silhouette={best['silhouette']:.4f}")
print(f"Noise points: {n_noise} ({100*n_noise/len(labels):.1f}%)")

# Assign noise points to nearest cluster (paper's protocol)
if n_noise > 0:
    from sklearn.neighbors import NearestNeighbors
    clustered_mask = labels >= 0
    nn = NearestNeighbors(n_neighbors=1).fit(X_umap[clustered_mask])
    clustered_labels = labels[clustered_mask]
    for idx in np.where(labels == -1)[0]:
        nearest = nn.kneighbors([X_umap[idx]], return_distance=False)[0][0]
        labels[idx] = clustered_labels[nearest]

n_personas = len(set(labels))
print(f"\nFinal persona count: {n_personas}")
print(f"Persona sizes: {pd.Series(labels).value_counts().sort_index().to_dict()}")

df['persona_id'] = labels
df.to_csv(os.path.join(OUT_DIR, 'psi_features_with_personas.csv'), index=False)

with open(os.path.join(OUT_DIR, 'persona_discovery_results.json'), 'w') as f:
    json.dump({
        'umap_n_components': N_COMPONENTS,
        'umap_n_neighbors': N_NEIGHBORS,
        'sweep_results': sweep_results,
        'selected_min_cluster_size': best['min_cluster_size'],
        'selected_silhouette': best['silhouette'],
        'n_personas': n_personas,
        'persona_sizes': {str(k): int(v) for k, v in pd.Series(labels).value_counts().sort_index().items()},
        'paper_benchmark': {'persona_range': '8-19', 'avg_silhouette': 0.506},
    }, f, indent=2)
print("\nSaved persona_discovery_results.json, psi_features_with_personas.csv")
