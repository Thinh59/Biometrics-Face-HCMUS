# """
# Minimal, idempotent fixes for the official score-norm-fairness repo (do not change the method):
#   S1 dataset/rfw.py uses `logger` without defining it -> NameError on the 12 RFW identities that carry two
#      race labels (listed in the class docstring).
#   S2 script/werm_report.py appends ("a+") to the json report -> a second run produces invalid json that
#      visualization.py cannot read. Write ("w") instead.
#   S3 pyproject.toml references requirements.txt, which is not in the repo -> create it.
# Usage: python sn_extras/patch_scorenorm.py --repo score-norm-fairness
# """
# import argparse
# import os

# MARK = "# [patched-for-kaggle]"


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--repo", default=os.path.join(os.path.dirname(__file__), "..", "score-norm-fairness"))
#     repo = os.path.abspath(ap.parse_args().repo)

#     p = os.path.join(repo, "score_norm_fairness", "dataset", "rfw.py")
#     s = open(p, encoding="utf-8").read()
#     if MARK not in s:
#         s = s.replace("import os\n", f"import os\nimport logging  {MARK}\nlogger = logging.getLogger(__name__)\n", 1)
#         open(p, "w", encoding="utf-8").write(s)
#         print("[S1] rfw.py logger defined")

#     p = os.path.join(repo, "score_norm_fairness", "script", "werm_report.py")
#     s = open(p, encoding="utf-8").read()
#     if 'open(file_name+".json","a+")' in s:
#         s = s.replace('open(file_name+".json","a+")', 'open(file_name+".json","w")')
#         open(p, "w", encoding="utf-8").write(s)
#         print("[S2] werm_report.py json mode a+ -> w")

#     p = os.path.join(repo, "requirements.txt")
#     if not os.path.exists(p):
#         open(p, "w").write("numpy\nscipy\npandas\nscikit-learn\nscikit-image\nmatplotlib\nh5py\ntqdm\n"
#                            "dask[dataframe]\nopencv-python\ntorch\ntorchvision\n")
#         print("[S3] requirements.txt created")
#     print("done")


# if __name__ == "__main__":
#     main()
