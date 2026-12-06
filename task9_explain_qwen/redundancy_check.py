"""Task 9: how redundant are the units of the hooked MLP layer?  (numpy only, runs in a few seconds)

Prints
  * variance explained by the first principal components of the (z-scored) activations
  * how many of the 896 (or 4864) units are almost perfectly correlated with a reference unit
  * how well the first principal component alone predicts the model's contradiction-vs-rest logit
  * pairwise overlap (Jaccard) of the top-alpha binary masks of the explained units

Usage:  python redundancy_check.py --acts mlp_out --alpha 0.10 --ref_unit 46
"""
import argparse
import os

import numpy as np
import pandas as pd


def jaccard(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts_dir", default="/data/task9")
    ap.add_argument("--acts", default="mlp_out")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--ref_unit", type=int, default=46)
    ap.add_argument("--results", default=None)
    args = ap.parse_args()
    results = args.results or f"{args.acts_dir}/results/result_{args.acts}_alpha{args.alpha}.csv"

    X = np.load(os.path.join(args.acts_dir, f"{args.acts}.npy")).astype(np.float64)
    logits = np.load(os.path.join(args.acts_dir, "logits.npy"))
    n, d = X.shape
    print(f"{args.acts}: {n} rows x {d} units")

    # --- principal components of z-scored activations ------------------------------------
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    print("\nvariance explained by PC1, PC1-3, PC1-10, PC1-50 (z-scored):",
          [round(float(var[:k].sum()), 3) for k in (1, 3, 10, 50)])
    pc1 = U[:, 0] * S[0]
    contra_vs_rest = logits[:, 2] - np.logaddexp(logits[:, 0], logits[:, 1])
    r = np.corrcoef(pc1, contra_vs_rest)[0, 1]
    print(f"|correlation| of PC1 with the contradiction-vs-rest logit: {abs(r):.3f}")
    for k, name in enumerate(["entailment", "neutral", "contradiction"]):
        print(f"  |corr| of PC1 with the {name} logit: {abs(np.corrcoef(pc1, logits[:, k])[0, 1]):.3f}")

    # --- near-duplicates of the reference unit -----------------------------------------
    ref = Z[:, args.ref_unit]
    corr = (Z * ref[:, None]).mean(0)
    for thr in (0.9, 0.8, 0.5):
        print(f"units with |corr| > {thr} with unit {args.ref_unit}: {int((np.abs(corr) > thr).sum())} of {d}")

    # --- overlap of the binary masks of the explained units ------------------------------
    q = np.quantile(X, 1 - args.alpha, axis=0)
    masks = X > q[None]
    df = pd.read_csv(results)
    units = df["unit"].tolist()
    J = np.array([[jaccard(masks[:, a], masks[:, b]) for b in units] for a in units])
    iu = np.triu_indices(len(units), 1)
    print(f"\nmean pairwise Jaccard of the {len(units)} explained units' masks: {J[iu].mean():.3f}")
    cluster = [i for i, u in enumerate(units) if df.loc[df.unit == u, "corr_contra"].iloc[0] > 0.47]
    others = [i for i in range(len(units)) if i not in cluster]
    if len(cluster) > 1:
        sub = J[np.ix_(cluster, cluster)][np.triu_indices(len(cluster), 1)]
        print(f"units with corr_contra > 0.47: {len(cluster)}; their mean pairwise Jaccard {sub.mean():.3f} "
              f"(min {sub.min():.3f})")
    if cluster and others:
        print(f"mean Jaccard between that cluster and the other units: {J[np.ix_(cluster, others)].mean():.3f}")
    # how many of ALL units are in that cluster
    ref_mask = masks[:, args.ref_unit]
    all_j = np.array([jaccard(ref_mask, masks[:, j]) for j in range(d)])
    print(f"units (out of {d}) whose mask has Jaccard > 0.5 / 0.8 with unit {args.ref_unit}'s mask: "
          f"{int((all_j > 0.5).sum())} / {int((all_j > 0.8).sum())}")


if __name__ == "__main__":
    main()
