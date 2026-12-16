# """
# Fast re-implementation of the paper's evaluation (Sec. 4) on the repo's csv score files, so that
# FSN / balanced protocols / our improvements are evaluated EXACTLY like the official methods.

#   tau      : threshold reaching FMR = 1e-3 on ALL impostor scores of the file (repo: compute_fmr_thresholds)
#   TMR      : true match rate at FMR = 1e-3 (repo: tmr_table.compute_roc, sklearn roc + interpolation)
#   WERM     : Eq. (5), alpha = 0.5, eps = 1e-5, over same-demographic pairs of each group
#   M/M FMR  : max_d FMR_d / geo-mean FMR_d   (squared scaled term, as in visualization.py)
#   M/M FNMR : max_d FNMR_d / geo-mean FNMR_d
# """
# import numpy as np
# import pandas as pd
# from scipy import interpolate
# from sklearn import metrics as skm

# from score_norm_fairness.evaluation import far_threshold  # identical threshold search as the repo


# def split(df):
#     gen = df["probe_subject_id"].astype(str) == df["bio_ref_subject_id"].astype(str)
#     return df[~gen], df[gen]


# def tmr_at(df, fmr=1e-3):
#     y = (df["probe_subject_id"].astype(str) == df["bio_ref_subject_id"].astype(str)).astype(int) - 1
#     f, t, _ = skm.roc_curve(y, df["score"], pos_label=0)
#     return float(interpolate.interp1d(f, t)(fmr))


# def werm(df, demo, fmr=1e-3, alpha=0.5, eps=1e-5):
#     neg, pos = split(df)
#     tau = far_threshold(np.sort(neg["score"].to_numpy(np.float64)), [], far_value=fmr, is_sorted=True)
#     groups = sorted(set(neg[f"bio_ref_{demo}"].dropna().unique()) & set(neg[f"probe_{demo}"].dropna().unique()))
#     fmrs, fnmrs, per = [], [], {}
#     for g in groups:
#         n = neg[(neg[f"probe_{demo}"] == g) & (neg[f"bio_ref_{demo}"] == g)]["score"].to_numpy()
#         p = pos[(pos[f"probe_{demo}"] == g) & (pos[f"bio_ref_{demo}"] == g)]["score"].to_numpy()
#         if len(n) == 0 or len(p) == 0:
#             continue
#         a, b = float((n >= tau).mean()), float((p < tau).mean())
#         fmrs.append(a)
#         fnmrs.append(b)
#         per[g] = dict(FMR=a, FNMR=b, n_imp=len(n), n_gen=len(p))
#     gA = np.prod([x + eps for x in fmrs]) ** (1 / len(fmrs))
#     gB = np.prod([x + eps for x in fnmrs]) ** (1 / len(fnmrs))
#     mm_fmr, mm_fnmr = max(fmrs) / gA, max(fnmrs) / gB
#     return dict(tau=float(tau), WERM=float(mm_fmr ** alpha * mm_fnmr ** (1 - alpha)),
#                 MM_FMR=float(mm_fmr), MM_FNMR=float(mm_fnmr), groups=per)


# def evaluate(df, demo, fmr=1e-3):
#     w = werm(df, demo, fmr)
#     return dict(TMR=round(100 * tmr_at(df, fmr), 2), WERM=round(w["WERM"], 4),
#                 MM_FMR=round(w["MM_FMR"], 4), MM_FNMR=round(w["MM_FNMR"], 4), tau=w["tau"], groups=w["groups"])


# def read(path):
#     return pd.read_csv(path, dtype={"probe_subject_id": str, "bio_ref_subject_id": str,
#                                     "probe_reference_id": str, "bio_ref_reference_id": str})


# def results_table(score_files, demo, fmr=1e-3):
#     """score_files: dict {method_name: csv_path or DataFrame} -> DataFrame (one row per method)."""
#     rows = []
#     for name, f in score_files.items():
#         df = read(f) if isinstance(f, str) else f
#         r = evaluate(df, demo, fmr)
#         r.pop("groups")
#         rows.append({"method": name, **r})
#     return pd.DataFrame(rows).set_index("method")
