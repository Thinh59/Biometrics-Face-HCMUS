# """
# Reference numbers of the paper.
#   * Table 4 (a)-(f): parsed from the repo README "Supplemental" section (same values as the paper, more digits,
#     plus M/M FMR and M/M FNMR).
#   * Table 3 (Z-norm methods, VGGFace2 ethnicity): typed from the paper (M1 / M1.2 are not in the README).
# """
# import os
# import re

# import pandas as pd

# README_SECTIONS = {
#     "VGGFace2 Gender": ("vgg2", "short-demo", "gender", False),
#     "VGGFace2 Gender Balanced": ("vgg2", "short-demo", "gender", True),
#     "VGGFace2 Race": ("vgg2", "short-demo", "race", False),
#     "VGGFace2 Race Balanced": ("vgg2", "short-demo", "race", True),
#     "RFW Original": ("rfw", "original", "race", False),
#     "RFW Random": ("rfw", "random", "race", False),
# }
# METRICS = ["TMR", "WERM", "MM_FMR", "MM_FNMR"]


# def table4(readme_path):
#     """Return {section: DataFrame(index=method, columns=MultiIndex(extractor, metric))}."""
#     text = open(readme_path, encoding="utf-8").read()
#     out = {}
#     for sec in README_SECTIONS:
#         m = re.search(r"#### " + re.escape(sec) + r":\s*\n(.*?)(?=\n####|\Z)", text, re.S)
#         if not m:
#             continue
#         rows = [l for l in m.group(1).splitlines() if l.startswith("|")][3:]  # skip 2 header rows + separator
#         data = {}
#         for l in rows:
#             cells = [c.strip() for c in l.strip("|").split("|")]
#             method, vals = cells[0], cells[1:]
#             rec = {}
#             for i, e in enumerate(["E1", "E2", "E3", "E4", "E5"]):
#                 for j, k in enumerate(METRICS):
#                     v = vals[i * 4 + j]
#                     rec[(e, k)] = None if "-" in v and not re.match(r"^-?\d", v) else float(v)
#             data[method] = rec
#         out[sec] = pd.DataFrame(data).T
#         out[sec].columns = pd.MultiIndex.from_tuples(out[sec].columns)
#     return out


# # Table 3: VGGFace2 ethnicity, (TMR, WERM)
# TABLE3 = {
#     "Baseline": {"E1": (93.76, 3.8094), "E2": (95.65, 4.0101), "E3": (96.80, 1.9320), "E4": (96.92, 1.8356), "E5": (96.96, 2.3542)},
#     "M1":       {"E1": (94.50, 1.6103), "E2": (95.81, 3.7954), "E3": (96.76, 1.9046), "E4": (96.92, 1.8154), "E5": (96.88, 3.1285)},
#     "M1.1":     {"E1": (92.85, 1.5870), "E2": (95.73, 1.3594), "E3": (96.76, 1.6203), "E4": (96.84, 2.1640), "E5": (96.88, 1.6728)},
#     "M1.2":     {"E1": (92.98, 1.5237), "E2": (95.56, 2.5367), "E3": (96.80, 1.7845), "E4": (96.88, 1.9265), "E5": (96.80, 2.6092)},
# }

# # RFW does not contain E4 (MagFace was trained on MS1M which overlaps RFW)
# EXTRACTORS = {"vgg2": ["E1", "E2", "E3", "E4", "E5"], "rfw": ["E1", "E2", "E3", "E5"]}

# if __name__ == "__main__":
#     here = os.path.dirname(os.path.abspath(__file__))
#     t = table4(os.path.join(here, "..", "score-norm-fairness", "README.md"))
#     for k, v in t.items():
#         print("==", k)
#         print(v.xs("E3", axis=1, level=0))
