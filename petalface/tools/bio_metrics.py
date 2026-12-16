# """
# Biometric metrics for the PETALface reproduction (ISO/IEC 19795-1 terms), written by the group.

# The official code only reports TinyFace Rank-k and 10-fold accuracy on the HQ sets. The course asks for
#   * verification : EER, FMR/FNMR at a threshold chosen on a SEPARATE (identity-disjoint) set, TAR@FAR, ROC, DET
#   * closed-set identification : Rank-1 and the CMC curve
# This module computes all of them from what tools/run_experiment.py saves in each run folder:
#   tinyface_features.npy + tinyface_image_paths.txt   (TinyFace embeddings, flip-fused, L2-normalised)
#   hq_scores.npz                                      (cosine score + label of every HQ verification pair)

#   python tools/bio_metrics.py --runs RUNS --data_root DATA [--runs_to_plot T1-PRE-ARC T1-PETAL-ARC ...]
# writes <run>/bio_metrics.json for every run, RUNS/bio_summary.csv and ROC / DET / CMC figures in RUNS/figures/.
# """
# import argparse
# import glob
# import json
# import os

# import numpy as np

# FARS = (1e-1, 1e-2, 1e-3, 1e-4)


# # ----------------------------------------------------------------------------------------------
# # verification
# # ----------------------------------------------------------------------------------------------
# def roc(scores, labels):
#     """Return (far, tar, thresholds) for every distinct score, thresholds decreasing.
#     labels: 1 = genuine (mated), 0 = impostor (non-mated). Higher score = more similar."""
#     s = np.asarray(scores, dtype=np.float64)
#     y = np.asarray(labels).astype(bool)
#     order = np.argsort(-s, kind="mergesort")
#     s, y = s[order], y[order]
#     distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
#     tp = np.cumsum(y)[distinct]
#     fp = np.cumsum(~y)[distinct]
#     n_pos, n_neg = max(y.sum(), 1), max((~y).sum(), 1)
#     far = np.r_[0.0, fp / n_neg]
#     tar = np.r_[0.0, tp / n_pos]
#     thr = np.r_[np.inf, s[distinct]]
#     return far, tar, thr


# def eer(scores, labels):
#     far, tar, thr = roc(scores, labels)
#     frr = 1.0 - tar
#     i = int(np.argmin(np.abs(far - frr)))
#     return float((far[i] + frr[i]) / 2), float(thr[i])


# def threshold_at_far(scores, labels, far_target):
#     """Smallest threshold whose FAR (fraction of impostor scores >= thr) does not exceed far_target."""
#     s = np.asarray(scores, dtype=np.float64)
#     neg = np.sort(s[~np.asarray(labels).astype(bool)])[::-1]
#     if len(neg) == 0:
#         raise ValueError("threshold_at_far: no impostor score in the set used to pick the threshold")
#     k = int(np.floor(far_target * len(neg)))           # number of impostors allowed above the threshold
#     if k <= 0:
#         return float(np.nextafter(neg[0], np.inf))
#     return float(neg[k - 1]) if k < len(neg) else float(neg[-1])


# def rates_at(scores, labels, thr):
#     s = np.asarray(scores, dtype=np.float64)
#     y = np.asarray(labels).astype(bool)
#     fmr = float((s[~y] >= thr).mean()) if (~y).any() else float("nan")
#     fnmr = float((s[y] < thr).mean()) if y.any() else float("nan")
#     return fmr, fnmr


# def tar_at_far(scores, labels, fars=FARS):
#     out = {}
#     for f in fars:
#         t = threshold_at_far(scores, labels, f)
#         fmr, fnmr = rates_at(scores, labels, t)
#         n_neg = int((~np.asarray(labels).astype(bool)).sum())
#         out[f"TAR@FAR={f:g}"] = None if n_neg * f < 1 else round(100 * (1 - fnmr), 2)
#     return out


# def verification_report(scores, labels, dev_mask, far_op=1e-3):
#     """dev_mask selects the pairs used to CHOOSE the threshold (identity-disjoint from the rest).
#     Metrics are reported on the test pairs (~dev_mask) only."""
#     scores, labels, dev_mask = np.asarray(scores), np.asarray(labels).astype(bool), np.asarray(dev_mask, bool)
#     s_dev, y_dev, s_te, y_te = scores[dev_mask], labels[dev_mask], scores[~dev_mask], labels[~dev_mask]
#     thr = threshold_at_far(s_dev, y_dev, far_op)
#     fmr, fnmr = rates_at(s_te, y_te, thr)
#     e, _ = eer(s_te, y_te)
#     rep = {"n_test_genuine": int(y_te.sum()), "n_test_impostor": int((~y_te).sum()),
#            "n_dev_genuine": int(y_dev.sum()), "n_dev_impostor": int((~y_dev).sum()),
#            "EER_%": round(100 * e, 2), f"thr@devFAR={far_op:g}": round(thr, 5),
#            "test_FMR_%": round(100 * fmr, 4), "test_FNMR_%": round(100 * fnmr, 2)}
#     rep.update(tar_at_far(s_te, y_te))
#     return rep


# # ----------------------------------------------------------------------------------------------
# # identification (closed set)
# # ----------------------------------------------------------------------------------------------
# def cmc(score_mat, label_mat, max_rank=50):
#     """score_mat P x G, label_mat P x G bool (a probe may have >1 mate). Only probes with a mate count."""
#     has_mate = label_mat.any(axis=1)
#     S, L = score_mat[has_mate], label_mat[has_mate]
#     best_mate = np.where(L, S, -np.inf).max(axis=1)
#     # rank of the best mate = 1 + number of non-mates scoring strictly higher
#     rank = 1 + (np.where(~L, S, -np.inf) > best_mate[:, None]).sum(axis=1)
#     ranks = np.arange(1, max_rank + 1)
#     return ranks, np.array([(rank <= r).mean() for r in ranks])


# # ----------------------------------------------------------------------------------------------
# # TinyFace protocol from saved features
# # ----------------------------------------------------------------------------------------------
# def _key(p):
#     return os.path.splitext(os.path.basename(p))[0]


# def _label(p):
#     return int(os.path.basename(p).split("_")[0])


# def tinyface_sets(data_root, image_paths):
#     """Rebuild probe / gallery-match / distractor indices exactly like validation_lq/tinyface_helper.py."""
#     idx = {_key(p): i for i, p in enumerate(image_paths)}

#     def files(sub):
#         d = os.path.join(data_root, "tinyface", "Testing_Set", sub)
#         return sorted(glob.glob(os.path.join(d, "*")))

#     probe, match, distr = files("Probe"), files("Gallery_Match"), files("Gallery_Distractor")
#     return (np.array([idx[_key(p)] for p in probe]), np.array([_label(p) for p in probe]),
#             np.array([idx[_key(p)] for p in match]), np.array([_label(p) for p in match]),
#             np.array([idx[_key(p)] for p in distr]))


# def tinyface_report(features, image_paths, data_root, max_rank=50, far_op=1e-3):
#     ip, lp, im, lm, idist = tinyface_sets(data_root, image_paths)
#     F = (features / np.linalg.norm(features, axis=1, keepdims=True)).astype(np.float32)
#     gal = np.r_[im, idist]
#     lab_g = np.r_[lm, -100 * np.ones(len(idist), int)]
#     Fg = F[gal]
#     rank_of_probe = []
#     for a in range(0, len(ip), 256):                  # chunks: the full probe x gallery matrix is ~2.4 GB
#         S = F[ip[a:a + 256]] @ Fg.T
#         L = lp[a:a + 256, None] == lab_g[None, :]
#         best = np.where(L, S, -np.inf).max(axis=1)
#         rank_of_probe.append(1 + (np.where(~L, S, -np.inf) > best[:, None]).sum(axis=1))
#     rank_of_probe = np.concatenate(rank_of_probe)
#     ranks = np.arange(1, max_rank + 1)
#     curve = np.array([(rank_of_probe <= r).mean() for r in ranks])
#     rep = {"rank1": round(100 * curve[0], 2), "rank5": round(100 * curve[4], 2),
#            "rank10": round(100 * curve[9], 2), "rank20": round(100 * curve[19], 2),
#            "n_probe": int(len(ip)), "n_gallery": int(len(gal))}
#     # 1:1 verification view of TinyFace: every probe x gallery-match pair; identities split in two
#     # halves (even/odd label) -> threshold chosen on the dev half, reported on the test half.
#     Sm = (F[ip] @ F[im].T).ravel()
#     Ym = (lp[:, None] == lm[None, :]).ravel()
#     same_half = ((lp[:, None] % 2) == (lm[None, :] % 2)).ravel()
#     dev = ((lp[:, None] % 2 == 0) & (lm[None, :] % 2 == 0)).ravel()
#     keep = same_half
#     rep["verification"] = verification_report(Sm[keep], Ym[keep], dev[keep], far_op)
#     return rep, (ranks, curve), (Sm[keep & ~dev], Ym[keep & ~dev])


# def hq_report(npz_path, far_op=1e-3):
#     """HQ .bin sets are made of 10 identity-disjoint folds in order -> folds 1-5 = dev, 6-10 = test."""
#     z = np.load(npz_path)
#     out, curves = {}, {}
#     for name in sorted({k[:-7] for k in z.files if k.endswith("_scores")}):
#         s, y = z[f"{name}_scores"], z[f"{name}_labels"].astype(bool)
#         dev = np.arange(len(s)) < len(s) // 2
#         out[name] = verification_report(s, y, dev, far_op)
#         curves[name] = (s[~dev], y[~dev])
#     return out, curves


# # ----------------------------------------------------------------------------------------------
# # plots
# # ----------------------------------------------------------------------------------------------
# def plot_roc(ax, scores, labels, label):
#     far, tar, _ = roc(scores, labels)
#     ax.semilogx(np.clip(far, 1e-6, 1), tar, label=label)
#     ax.set_xlabel("FAR (FMR)"); ax.set_ylabel("TAR (1 - FNMR)"); ax.grid(True, which="both", alpha=.3)


# def plot_det(ax, scores, labels, label):
#     from scipy.stats import norm
#     far, tar, _ = roc(scores, labels)
#     frr = 1 - tar
#     ok = (far > 0) & (far < 1) & (frr > 0) & (frr < 1)
#     ax.plot(norm.ppf(far[ok]), norm.ppf(frr[ok]), label=label)
#     ticks = np.array([1e-4, 1e-3, 1e-2, 5e-2, 0.2, 0.5])
#     ax.set_xticks(norm.ppf(ticks)); ax.set_xticklabels([f"{t:g}" for t in ticks])
#     ax.set_yticks(norm.ppf(ticks)); ax.set_yticklabels([f"{t:g}" for t in ticks])
#     ax.set_xlabel("FMR"); ax.set_ylabel("FNMR"); ax.grid(True, alpha=.3)


# def plot_cmc(ax, ranks, curve, label):
#     ax.plot(ranks, 100 * curve, label=label)
#     ax.set_xlabel("Rank"); ax.set_ylabel("Identification rate (%)"); ax.grid(True, alpha=.3)


# # ----------------------------------------------------------------------------------------------
# # CLI
# # ----------------------------------------------------------------------------------------------
# def process_run(run_dir, data_root, far_op=1e-3):
#     rep, curves = {"run": os.path.basename(run_dir)}, {}
#     fpath = os.path.join(run_dir, "tinyface_features.npy")
#     ppath = os.path.join(run_dir, "tinyface_image_paths.txt")
#     if os.path.exists(fpath) and os.path.exists(ppath) and data_root:
#         paths = open(ppath).read().split("\n")
#         rep["tinyface"], curves["cmc"], curves["tinyface_ver"] = tinyface_report(
#             np.load(fpath), paths, data_root, far_op=far_op)
#     hq = os.path.join(run_dir, "hq_scores.npz")
#     if os.path.exists(hq):
#         rep["hq"], curves["hq"] = hq_report(hq, far_op)
#     json.dump(rep, open(os.path.join(run_dir, "bio_metrics.json"), "w"), indent=2)
#     return rep, curves


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--runs", required=True)
#     ap.add_argument("--data_root", default="")
#     ap.add_argument("--runs_to_plot", nargs="*", default=None)
#     ap.add_argument("--far", type=float, default=1e-3)
#     args = ap.parse_args()
#     import pandas as pd
#     import matplotlib
#     matplotlib.use("Agg")
#     import matplotlib.pyplot as plt

#     rows, allc = [], {}
#     for d in sorted(glob.glob(os.path.join(args.runs, "*"))):
#         if not os.path.isdir(d) or not (os.path.exists(os.path.join(d, "tinyface_features.npy"))
#                                         or os.path.exists(os.path.join(d, "hq_scores.npz"))):
#             continue
#         rep, curves = process_run(d, args.data_root, args.far)
#         allc[rep["run"]] = curves
#         row = {"run": rep["run"]}
#         tf = rep.get("tinyface", {})
#         row.update({f"TF-{k}": tf.get(k) for k in ("rank1", "rank5", "rank10", "rank20")})
#         for k, v in tf.get("verification", {}).items():
#             row[f"TF-ver {k}"] = v
#         for name, r in rep.get("hq", {}).items():
#             row[f"{name} EER_%"] = r["EER_%"]
#             row[f"{name} TAR@FAR=0.001"] = r.get("TAR@FAR=0.001")
#         rows.append(row)
#         print(rep["run"], json.dumps({k: v for k, v in row.items() if k.startswith("TF-")}))
#     if not rows:
#         print("no run folder with tinyface_features.npy / hq_scores.npz under", args.runs)
#         return
#     pd.DataFrame(rows).to_csv(os.path.join(args.runs, "bio_summary.csv"), index=False)

#     figdir = os.path.join(args.runs, "figures")
#     os.makedirs(figdir, exist_ok=True)
#     sel = args.runs_to_plot or list(allc)
#     sel = [r for r in sel if r in allc]
#     if any("cmc" in allc[r] for r in sel):
#         fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
#         for r in sel:
#             if "cmc" in allc[r]:
#                 plot_cmc(ax[0], *allc[r]["cmc"], r)
#                 plot_roc(ax[1], *allc[r]["tinyface_ver"], r)
#                 plot_det(ax[2], *allc[r]["tinyface_ver"], r)
#         ax[0].set_title("TinyFace CMC"); ax[1].set_title("TinyFace ROC (test half)"); ax[2].set_title("TinyFace DET (test half)")
#         ax[0].legend(fontsize=7)
#         fig.tight_layout(); fig.savefig(os.path.join(figdir, "tinyface_cmc_roc_det.png"), dpi=150)
#     hq_names = sorted({n for r in sel for n in allc[r].get("hq", {})})
#     if hq_names:
#         fig, ax = plt.subplots(2, len(hq_names), figsize=(4.2 * len(hq_names), 8), squeeze=False)
#         for j, n in enumerate(hq_names):
#             for r in sel:
#                 if n in allc[r].get("hq", {}):
#                     plot_roc(ax[0, j], *allc[r]["hq"][n], r)
#                     plot_det(ax[1, j], *allc[r]["hq"][n], r)
#             ax[0, j].set_title(f"{n} ROC"); ax[1, j].set_title(f"{n} DET")
#         ax[0, 0].legend(fontsize=7)
#         fig.tight_layout(); fig.savefig(os.path.join(figdir, "hq_roc_det.png"), dpi=150)
#     print("saved", os.path.join(args.runs, "bio_summary.csv"), "and figures in", figdir)


# if __name__ == "__main__":
#     main()
