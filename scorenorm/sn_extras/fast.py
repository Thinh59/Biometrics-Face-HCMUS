# """
# Fast drop-in replacement for the scoring stage of the official score-norm pipeline.

# Why: score.compute_scores calls scipy cdist once PER PAIR in a Python loop and builds a dict per pair; the
# cohort files have ~5 M pairs, and M3/M4/M5 (and M1/M1.1, M2/M2.1 on VGGFace2) recompute the very same
# cohort file -> the full SN01 needs ~18 CPU-hours.

# What changes (nothing in the method):
#   1. compute_scores -> one matrix product per probe, same score (= -cosine distance = cos_sim - 1, float64),
#      rows built directly as a DataFrame in the SAME order and with the SAME columns as score.save().
#   2. standard_score -> identical cohort files are computed once and copied (cache key = everything that
#      determines the cohort pairs).
# Equality with the official implementation is asserted in notebook SN01 (`check_equal`).

# CLI (same arguments as `score-norm`):
#     python -m sn_extras.fast -s train test -m M1.1 M3 -e E3 -n race -d vgg2 -p short-demo -P ... -D ... -o ...
# """
# import os
# import shutil

# import numpy as np
# import pandas as pd

# from score_norm_fairness import score as _score

# _official_save = _score.save
# _official_standard_score = _score.standard_score
# _COHORT_CACHE = {}


# class _FastScores(dict):
#     """Empty dict carrying the already-built DataFrame (so code that only passes it to save() still works)."""

#     def __init__(self, df):
#         super().__init__()
#         self.df = df


# def _unit_rows(m):
#     m = np.asarray(m, dtype=np.float64)
#     return m / np.linalg.norm(m, axis=1, keepdims=True)


# def compute_scores_fast(probes, gallery, all_vs_all=False, same_demo_compare=None):
#     gkeys = list(gallery)
#     G = _unit_rows(np.stack([gallery[k]["feature"].reshape(-1) for k in gkeys]))
#     gpos = {k: i for i, k in enumerate(gkeys)}
#     g_race = np.array([gallery[k]["race"] for k in gkeys], dtype=object)
#     g_gender = np.array([gallery[k]["gender"] for k in gkeys], dtype=object)
#     gk = np.array(gkeys, dtype=object)
#     if all_vs_all and same_demo_compare:
#         groups = {}
#         for i, k in enumerate(gkeys):
#             groups.setdefault(gallery[k][same_demo_compare], []).append(i)
#         groups = {g: np.array(v) for g, v in groups.items()}
#     all_idx = np.arange(len(gkeys))

#     cols = {"probe_key": [], "bio_ref": [], "probe_race": [], "probe_gender": [], "bio_ref_race": [],
#             "bio_ref_gender": [], "score": []}
#     for sample in probes:
#         p = probes[sample]
#         if not all_vs_all:
#             idx = np.array([gpos[r] for r in p["references"]])
#         elif same_demo_compare:
#             idx = groups.get(p[same_demo_compare], np.array([], dtype=int))
#         else:
#             idx = all_idx
#         if len(idx) == 0:
#             continue
#         x = np.asarray(p["feature"], dtype=np.float64).reshape(-1)
#         s = G[idx] @ (x / np.linalg.norm(x)) - 1.0  # == -cdist(x, g, "cosine")
#         n = len(idx)
#         cols["probe_key"].append(np.full(n, p["key"], dtype=object))
#         cols["bio_ref"].append(gk[idx])
#         cols["probe_race"].append(np.full(n, p["race"], dtype=object))
#         cols["probe_gender"].append(np.full(n, p["gender"], dtype=object))
#         cols["bio_ref_race"].append(g_race[idx])
#         cols["bio_ref_gender"].append(g_gender[idx])
#         cols["score"].append(s)
#     df = pd.DataFrame({k: (np.concatenate(v) if v else []) for k, v in cols.items()})
#     # duplicated (probe, ref) keys overwrite each other in the official dict -> keep last, same as dict
#     df = df.drop_duplicates(subset=["probe_key", "bio_ref"], keep="last")
#     return _FastScores(df)


# def save_fast(scores, output):
#     if not isinstance(scores, _FastScores):
#         return _official_save(scores, output)
#     df = scores.df.copy()
#     pk = df["probe_key"].str.split("/")
#     df["probe_reference_id"] = pk.str[-1]
#     df["probe_subject_id"] = pk.str[-2]
#     br = df["bio_ref"].str.split("/")
#     df["bio_ref_reference_id"] = br.str[-1]
#     df["bio_ref_subject_id"] = br.str[-2]
#     df = df.drop(columns=["bio_ref"])
#     df = df.reindex(columns=["probe_key", "probe_reference_id", "probe_subject_id", "probe_race", "probe_gender",
#                              "bio_ref_reference_id", "bio_ref_subject_id", "bio_ref_race", "bio_ref_gender", "score"])
#     df.to_csv(output, header=True, index=False)


# def standard_score_cached(data, raw_file, file_name, compare_type=("cohort", "test"), same_demo_compare=None):
#     key = (type(data).__name__, getattr(data, "data_directory", None), getattr(data, "protocol", None),
#            compare_type, same_demo_compare, getattr(data, "train_sample", None),
#            getattr(data, "same_race", None), getattr(data, "same_demo_train", None),
#            getattr(data, "same_demo_test", None))
#     src = _COHORT_CACHE.get(key)
#     if src and os.path.exists(src) and os.path.isfile(raw_file):
#         if os.path.abspath(src) != os.path.abspath(file_name):
#             if os.path.exists(file_name):
#                 os.remove(file_name)
#             try:
#                 os.link(src, file_name)  # hard link: no extra disk (cohort files are ~400 MB)
#             except OSError:
#                 shutil.copyfile(src, file_name)
#         print(f"[fast] cohort reused: {os.path.basename(src)} -> {os.path.basename(file_name)}")
#         return
#     _official_standard_score(data, raw_file, file_name, compare_type, same_demo_compare)
#     _COHORT_CACHE[key] = file_name


# def install():
#     _score.compute_scores = compute_scores_fast
#     _score.save = save_fast
#     _score.standard_score = standard_score_cached


# def check_equal(official_csv, fast_csv, atol=1e-9):
#     """Assert that two score files contain the same pairs, metadata and scores."""
#     a, b = pd.read_csv(official_csv), pd.read_csv(fast_csv)
#     assert list(a.columns) == list(b.columns), "column mismatch"
#     assert len(a) == len(b), f"row count {len(a)} vs {len(b)}"
#     key = ["probe_key", "bio_ref_subject_id", "bio_ref_reference_id"]
#     m = a.merge(b, on=key, suffixes=("_o", "_f"))
#     assert len(m) == len(a), "pair sets differ"
#     d = (m["score_o"] - m["score_f"]).abs().max()
#     for c in ["probe_race", "probe_gender", "bio_ref_race", "bio_ref_gender"]:
#         assert (m[f"{c}_o"].fillna("") == m[f"{c}_f"].fillna("")).all(), f"{c} differs"
#     print(f"OK: {len(a)} pairs identical, max |score diff| = {d:.2e}")
#     assert d <= atol
#     return d


# def main():
#     install()
#     from score_norm_fairness.script.score_norm import get_args, pipeline
#     pipeline(get_args())


# if __name__ == "__main__":
#     main()
