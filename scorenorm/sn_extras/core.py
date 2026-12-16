# """
# Embedding-level tools for the score-normalisation reproduction:
#   * load test probes / references / cohort exactly as the official pipeline does (repo dataset classes)
#   * FSN baseline (Terhoerst et al., 2020) -- the paper compares against it but the repo does not ship it
#   * balanced VGGFace2 protocols of Sec. 4.1 (not in the repo either)
#   * our improvements  I1 (WCCN / LDA = Fisherfaces on deep features), I2 (label-free M3 with k-means
#     pseudo-demographics), I3 (non-parametric ECDF version of M3)
# Every function returns a DataFrame with the repo's raw-score csv schema, so sn_extras.metrics evaluates
# all methods identically.
# """
# import os
# from collections import defaultdict

# import numpy as np
# import pandas as pd
# from scipy.stats import norm

# from score_norm_fairness.dataset import RFW, VGG2
# from score_norm_fairness.score import load_features
# from score_norm_fairness.utils import feature_directory

# COLS = ["probe_key", "probe_reference_id", "probe_subject_id", "probe_race", "probe_gender",
#         "bio_ref_reference_id", "bio_ref_subject_id", "bio_ref_race", "bio_ref_gender", "score"]


# def _l2n(x):
#     return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


# # --------------------------------------------------------------------------------------------- data
# class ProtocolData:
#     """Features of test probes/references and of the cohort for one (dataset, protocol, demo, extractor)."""

#     def __init__(self, dataset, protocol, demo, extractor, embedding_dir, protocol_dir):
#         self.dataset, self.demo = dataset, demo
#         if dataset == "rfw":
#             data = RFW(data_directory=feature_directory("RFW", embedding_dir, extractor),
#                        protocol_directory=protocol_dir, protocol=protocol, data_type="feature",
#                        train_sample=0, same_race=True)
#         else:
#             data = VGG2(data_directory=feature_directory("VGG2_short", embedding_dir, extractor),
#                         protocol_directory=protocol_dir, protocol=protocol, data_type="feature",
#                         same_demo_test=demo, same_demo_train=demo)
#         self.data = data
#         self.probes = load_features(data.probes())
#         self.refs = load_features(data.references())
#         zp, tr = data.cohort_based_trainsamples()  # the cohort used by M3/M4/M5
#         self.cohort_probes = load_features(zp)
#         self.cohort_refs = load_features(tr)
#         cohort = {**self.cohort_probes, **self.cohort_refs}
#         self.cohort_keys = list(cohort)
#         self.cohort_X = np.stack([cohort[k]["feature"].reshape(-1) for k in self.cohort_keys]).astype(np.float32)
#         self.cohort_subject = np.array([cohort[k]["subject_id"] for k in self.cohort_keys])
#         self.cohort_demo = np.array([cohort[k][demo] for k in self.cohort_keys])

#     # pairs ------------------------------------------------------------------------------------
#     def test_pairs(self, transform=None):
#         """Raw cosine scores of the test protocol (same pairs as <demo>_<E>_raw.csv)."""
#         return _pairs_df(self.probes, self.refs, transform)

#     def cohort_pairs(self, transform=None):
#         """Cohort x cohort pairs (same as the M3/M4/M5 cohort csv)."""
#         return _pairs_df(self.cohort_probes, self.cohort_refs, transform)


# def _pairs_df(probes, refs, transform=None):
#     ref_keys = list(refs)
#     R = np.stack([refs[k]["feature"].reshape(-1) for k in ref_keys]).astype(np.float64)
#     if transform is not None:
#         R = transform(R)
#     R = _l2n(R)
#     pos = {k: i for i, k in enumerate(ref_keys)}
#     rows = []
#     for pk, p in probes.items():
#         x = p["feature"].reshape(1, -1).astype(np.float64)
#         x = _l2n(transform(x) if transform is not None else x)[0]
#         idx = [pos[r] for r in p["references"] if r in pos]
#         s = R[idx] @ x - 1.0  # same convention as the repo: -cosine_distance
#         for j, sc in zip(idx, s):
#             r = refs[ref_keys[j]]
#             rows.append((pk, p["reference_id"], p["subject_id"], p["race"], p["gender"],
#                          r["reference_id"], r["subject_id"], r["race"], r["gender"], float(sc)))
#     return pd.DataFrame(rows, columns=COLS)


# def _impostors(df):
#     return df[df["probe_subject_id"].astype(str) != df["bio_ref_subject_id"].astype(str)]


# # --------------------------------------------------------------------------------------------- M3 family
# def m3(test_df, cohort_df, group="race", mode="gauss"):
#     """M3 = impostor-cohort normalisation per group of the reference (paper Sec. 3.3, postprocess.py):
#     statistics from cohort impostor pairs with probe_<group> == bio_ref_<group> == g, applied to all test
#     pairs whose reference belongs to g.
#       mode 'gauss': (s - mu_g) / sigma_g                                  (official M3)
#       mode 'ecdf' : Phi^-1(F_g(s)), F_g = empirical impostor CDF of g     (improvement I3)
#     `group` = 'race' / 'gender' (official) or 'cluster' (improvement I2, see add_cluster_columns)."""
#     imp = _impostors(cohort_df)
#     imp = imp[imp[f"probe_{group}"] == imp[f"bio_ref_{group}"]]
#     out = test_df.copy()
#     for g, sub in imp.groupby(f"bio_ref_{group}"):
#         s = np.sort(sub["score"].to_numpy())
#         m = out[f"bio_ref_{group}"] == g
#         if mode == "gauss":
#             out.loc[m, "score"] = (out.loc[m, "score"] - s.mean()) / s.std(ddof=1)
#         else:
#             r = np.searchsorted(s, out.loc[m, "score"].to_numpy(), side="right")
#             out.loc[m, "score"] = norm.ppf((r + 0.5) / (len(s) + 1.0))
#     return out


# # --------------------------------------------------------------------------------------------- FSN
# def fsn(pd_, n_clusters=100, fmr=1e-3, max_pairs=3_000_000, seed=0):
#     """Fair Score Normalization (Terhoerst et al., IJCB 2020):
#        s'_ij = s_ij - 0.5 * ((thr_c(i) - thr_G) + (thr_c(j) - thr_G)),
#        thr_* = thresholds at FMR=fmr on cohort impostor pairs (global / involving cluster c)."""
#     from sklearn.cluster import MiniBatchKMeans
#     rng = np.random.default_rng(seed)
#     X = _l2n(pd_.cohort_X)
#     km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=3, batch_size=4096).fit(X)
#     lab = km.labels_
#     n = len(X)
#     i = rng.integers(0, n, max_pairs)
#     j = rng.integers(0, n, max_pairs)
#     keep = (pd_.cohort_subject[i] != pd_.cohort_subject[j]) & (i != j)
#     i, j = i[keep], j[keep]
#     s = np.einsum("nd,nd->n", X[i], X[j])
#     thr = lambda v: np.quantile(v, 1 - fmr) if len(v) >= 10 / fmr else None
#     thr_g = thr(s)
#     thr_c = np.full(n_clusters, thr_g)
#     for c in range(n_clusters):
#         v = s[(lab[i] == c) | (lab[j] == c)]
#         t = thr(v)
#         if t is not None:
#             thr_c[c] = t
#     df = pd_.test_pairs()
#     feat = lambda d: _l2n(np.stack([v["feature"].reshape(-1) for v in d.values()]).astype(np.float32))
#     cp = dict(zip(pd_.probes.keys(), km.predict(feat(pd_.probes))))
#     cr = {(v["subject_id"], v["reference_id"]): c for v, c in zip(pd_.refs.values(), km.predict(feat(pd_.refs)))}
#     ci = df["probe_key"].map(cp).to_numpy()
#     cj = np.array([cr[(a, b)] for a, b in zip(df["bio_ref_subject_id"], df["bio_ref_reference_id"])])
#     df["score"] = df["score"] - 0.5 * ((thr_c[ci] - thr_g) + (thr_c[cj] - thr_g))
#     return df


# # --------------------------------------------------------------------------------------------- I1 WCCN / LDA
# def fit_wccn(X, y, reg=1e-3):
#     """Within-class covariance normalisation: W = (S_W + reg*I)^(-1/2), S_W as in LDA (Eq. 3.2 of the chapter)."""
#     X = _l2n(X)
#     Sw = np.zeros((X.shape[1], X.shape[1]), np.float64)
#     for c in np.unique(y):
#         Z = X[y == c]
#         if len(Z) < 2:
#             continue
#         Z = Z - Z.mean(0)
#         Sw += Z.T @ Z
#     Sw /= len(X)
#     w, V = np.linalg.eigh(Sw + reg * np.trace(Sw) / len(Sw) * np.eye(len(Sw)))
#     W = (V / np.sqrt(w)) @ V.T
#     return lambda Z: _l2n(Z) @ W.T


# def fit_lda(X, y, n_components=None, shrinkage="auto"):
#     """Fisherfaces on deep features: LDA projection learned on the cohort identities."""
#     from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
#     keep = pd.Series(y).map(pd.Series(y).value_counts()).to_numpy() >= 2
#     lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=shrinkage, n_components=n_components)
#     lda.fit(_l2n(X[keep]), y[keep])
#     return lambda Z: lda.transform(_l2n(Z))


# # --------------------------------------------------------------------------------------------- I2 k-means groups
# def add_cluster_columns(pd_, df, k=4, seed=0, col="cluster"):
#     """Attach pseudo-demographic labels (k-means on cohort embeddings) to probe/ref of every row."""
#     from sklearn.cluster import KMeans
#     km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(_l2n(pd_.cohort_X))
#     probes_all = {**pd_.probes, **pd_.cohort_probes}
#     refs_all = {**pd_.refs, **pd_.cohort_refs}
#     fp = {k_: v for k_, v in zip(probes_all, km.predict(_l2n(np.stack([v["feature"].reshape(-1) for v in probes_all.values()]))))}
#     fr = {(v["subject_id"], v["reference_id"]): c for v, c in
#           zip(refs_all.values(), km.predict(_l2n(np.stack([v["feature"].reshape(-1) for v in refs_all.values()]))))}
#     df = df.copy()
#     df[f"probe_{col}"] = df["probe_key"].map(fp)
#     df[f"bio_ref_{col}"] = [fr.get((a, b)) for a, b in zip(df["bio_ref_subject_id"], df["bio_ref_reference_id"])]
#     return df


# # --------------------------------------------------------------------------------------------- balanced protocols
# def balance(df, demo, n_per_group, seed=0):
#     """Sec. 4.1: keep all genuine pairs, sub-sample n impostor pairs per demographic group
#     (5,200 per ethnicity, 180,000 per gender in the paper)."""
#     rng = np.random.default_rng(seed)
#     gen = df["probe_subject_id"].astype(str) == df["bio_ref_subject_id"].astype(str)
#     parts = [df[gen]]
#     imp = df[~gen]
#     for g, sub in imp.groupby(f"bio_ref_{demo}"):
#         idx = rng.choice(len(sub), size=min(n_per_group, len(sub)), replace=False)
#         parts.append(sub.iloc[np.sort(idx)])
#     return pd.concat(parts)


# def pair_key(df):
#     return df["probe_key"].astype(str) + "|" + df["bio_ref_subject_id"].astype(str) + "/" + df["bio_ref_reference_id"].astype(str)


# def restrict_to(df, keys):
#     return df[pair_key(df).isin(keys)]
