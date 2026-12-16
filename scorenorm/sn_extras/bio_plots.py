# """
# Course-required biometric reporting for the Score-Normalization paper (written by the group).

# The paper picks the decision threshold tau on ALL impostor scores of the evaluated file (FMR = 1e-3) and
# reports TMR / WERM on the SAME scores. The course asks for a threshold chosen on a SEPARATE set, plus EER and
# DET curves. Here:
#   * subject_split : subjects are hashed into dev / test halves; only pairs whose two subjects fall in the same
#                     half are kept (no subject is shared between dev and test)
#   * dev_test_eval : tau chosen on dev impostors (FMR = 1e-3, same search as the repo), then on TEST:
#                     EER, TMR@FMR, global FMR / FNMR at the transferred tau, per-group FMR / FNMR and WERM
#                     computed at that fixed tau (paper Eq. 5, alpha = 0.5, eps = 1e-5)
#   * plot_det_groups : DET curve of every demographic group (same-group pairs) + overall, tau marked
# Limitation to state in the report: the normalisation statistics of the official methods were estimated by the
# repo on its own cohort, not re-estimated on the dev half only.
# """
# import hashlib

# import numpy as np
# import pandas as pd

# from .metrics import split

# try:
#     from score_norm_fairness.evaluation import far_threshold as _repo_far_threshold
# except Exception:  # noqa: BLE001
#     _repo_far_threshold = None


# def threshold_at_fmr(neg_scores, fmr=1e-3):
#     s = np.sort(np.asarray(neg_scores, dtype=np.float64))
#     if _repo_far_threshold is not None:
#         return float(_repo_far_threshold(s, [], far_value=fmr, is_sorted=True))
#     k = int(np.floor(fmr * len(s)))
#     return float(np.nextafter(s[-1], np.inf)) if k <= 0 else float(s[len(s) - k])


# def _half(x, seed):
#     return int(hashlib.md5(f"{seed}:{x}".encode()).hexdigest(), 16) % 2


# def subject_split(df, seed=0):
#     """Return (dev_df, test_df): identity-disjoint halves of the pairs."""
#     subj = pd.unique(pd.concat([df["probe_subject_id"], df["bio_ref_subject_id"]]).astype(str))
#     half = {s: _half(s, seed) for s in subj}
#     hp = df["probe_subject_id"].astype(str).map(half)
#     hr = df["bio_ref_subject_id"].astype(str).map(half)
#     return df[(hp == 0) & (hr == 0)], df[(hp == 1) & (hr == 1)]


# def _labels(df):
#     return (df["probe_subject_id"].astype(str) == df["bio_ref_subject_id"].astype(str)).to_numpy()


# def roc_points(scores, labels):
#     s = np.asarray(scores, np.float64)
#     y = np.asarray(labels, bool)
#     o = np.argsort(-s, kind="mergesort")
#     s, y = s[o], y[o]
#     last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
#     fmr = np.r_[0.0, np.cumsum(~y)[last] / max((~y).sum(), 1)]
#     tmr = np.r_[0.0, np.cumsum(y)[last] / max(y.sum(), 1)]
#     return fmr, 1 - tmr


# def eer(scores, labels):
#     fmr, fnmr = roc_points(scores, labels)
#     i = int(np.argmin(np.abs(fmr - fnmr)))
#     return float((fmr[i] + fnmr[i]) / 2)


# def werm_at(df, demo, tau, alpha=0.5, eps=1e-5):
#     neg, pos = split(df)
#     groups = sorted(set(neg[f"bio_ref_{demo}"].dropna().unique()) & set(neg[f"probe_{demo}"].dropna().unique()))
#     fm, fn, per = [], [], {}
#     for g in groups:
#         n = neg[(neg[f"probe_{demo}"] == g) & (neg[f"bio_ref_{demo}"] == g)]["score"].to_numpy()
#         p = pos[(pos[f"probe_{demo}"] == g) & (pos[f"bio_ref_{demo}"] == g)]["score"].to_numpy()
#         if len(n) == 0 or len(p) == 0:
#             continue
#         a, b = float((n >= tau).mean()), float((p < tau).mean())
#         fm.append(a); fn.append(b)
#         per[str(g)] = {"FMR_%": round(100 * a, 4), "FNMR_%": round(100 * b, 3), "n_imp": len(n), "n_gen": len(p)}
#     if not fm:
#         return float("nan"), per
#     gA = np.prod([x + eps for x in fm]) ** (1 / len(fm))
#     gB = np.prod([x + eps for x in fn]) ** (1 / len(fn))
#     return float((max(fm) / gA) ** alpha * (max(fn) / gB) ** (1 - alpha)), per


# def dev_test_eval(df, demo, fmr=1e-3, seed=0):
#     dev, test = subject_split(df, seed)
#     yd, yt = _labels(dev), _labels(test)
#     tau = threshold_at_fmr(dev["score"].to_numpy()[~yd], fmr)
#     st = test["score"].to_numpy()
#     g_fmr = float((st[~yt] >= tau).mean())
#     g_fnmr = float((st[yt] < tau).mean())
#     tau_test = threshold_at_fmr(st[~yt], fmr)           # oracle (paper-style) threshold, for comparison
#     w, per = werm_at(test, demo, tau)
#     return {"n_dev_pairs": len(dev), "n_test_pairs": len(test), "tau_dev": round(tau, 5),
#             "EER_%": round(100 * eer(st, yt), 3),
#             "TMR@FMR_oracle_%": round(100 * float((st[yt] >= tau_test).mean()), 2),
#             "test_FMR_%@tau_dev": round(100 * g_fmr, 4), "test_FNMR_%@tau_dev": round(100 * g_fnmr, 3),
#             "WERM@tau_dev": round(w, 4), "groups": per}


# def plot_det_groups(ax, df, demo, title="", tau=None):
#     from scipy.stats import norm
#     neg, pos = split(df)
#     groups = sorted(set(neg[f"bio_ref_{demo}"].dropna().unique()))
#     curves = [("all", df)] + [(str(g), df[(df[f"probe_{demo}"] == g) & (df[f"bio_ref_{demo}"] == g)]) for g in groups]
#     for name, d in curves:
#         y = _labels(d)
#         if y.all() or (~y).all():
#             continue
#         fmr, fnmr = roc_points(d["score"].to_numpy(), y)
#         ok = (fmr > 0) & (fmr < 1) & (fnmr > 0) & (fnmr < 1)
#         ax.plot(norm.ppf(fmr[ok]), norm.ppf(fnmr[ok]), lw=2 if name == "all" else 1.2,
#                 color="k" if name == "all" else None, label=name)
#         if tau is not None:
#             s = d["score"].to_numpy()
#             a, b = (s[~y] >= tau).mean(), (s[y] < tau).mean()
#             if 0 < a < 1 and 0 < b < 1:
#                 ax.plot(norm.ppf(a), norm.ppf(b), "o", ms=4, color=ax.lines[-1].get_color())
#     ticks = np.array([1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5])
#     ax.set_xticks(norm.ppf(ticks)); ax.set_xticklabels([f"{t:g}" for t in ticks])
#     ax.set_yticks(norm.ppf(ticks)); ax.set_yticklabels([f"{t:g}" for t in ticks])
#     ax.set_xlabel("FMR"); ax.set_ylabel("FNMR"); ax.grid(True, alpha=.3); ax.set_title(title, fontsize=9)
#     ax.legend(fontsize=7)
