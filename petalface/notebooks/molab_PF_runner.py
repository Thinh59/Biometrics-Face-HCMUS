# # /// script
# # requires-python = ">=3.10"
# # dependencies = ["marimo", "pyiqa", "gdown", "huggingface_hub", "timm", "pandas", "openpyxl", "matplotlib",
# #                 "opencv-python-headless", "scikit-learn", "scikit-image", "prettytable", "tensorboard"]
# # ///
# """
# PETALface runner for molab (marimo cloud notebook, RTX Pro 6000, Internet ON).
# Same pipeline as PF00 + PF02 + PF03 of the Kaggle notebooks, in one notebook:
#   clone repo -> env_setup (packages, patch, Blackwell check) -> data (TinyFace, HQ bins, IQA threshold) if
#   missing -> run_experiment.py for every run of RUN_LIST -> collect_results + bio_metrics -> zip of the results
#   (without full models) to download, optional upload to a private Hugging Face dataset repo.
# Storage on molab may not survive the session: DOWNLOAD THE ZIP (or set HF_TOKEN + HF_RESULTS_REPO) at the end.
# Open with:  marimo edit petalface/notebooks/molab_PF_runner.py   (or upload the file to molab)
# """

# import marimo

# __generated_with = "0.17.6"
# app = marimo.App(width="medium")


# @app.cell
# def _():
#     import glob
#     import json
#     import os
#     import shutil
#     import subprocess
#     import sys
#     import time

#     import marimo as mo
#     return json, mo, os, shutil, subprocess, sys, time


# @app.cell
# def _(mo):
#     mo.md("""
#     # PETALface trên molab (RTX Pro 6000)
#     1. Sửa **RUN_LIST** theo phân công (`docs/RUN_PLAN.md`). Dùng `RUN@SEED` để chạy lại một run với seed khác.
#     2. Bấm **Start**. Lần đầu notebook tự tải và chuẩn bị dữ liệu (~20–30 phút).
#     3. Khi xong, **tải file zip kết quả** và đưa vào thư mục chung của nhóm. Bộ nhớ của molab có thể bị xoá sau session.

#     Repo private: đặt biến môi trường / secret `GITHUB_TOKEN` (token chỉ đọc).
#     Muốn tự upload kết quả: đặt `HF_TOKEN` và `HF_RESULTS_REPO` (dataset private trên Hugging Face).
#     """)
#     return


# @app.cell
# def _(mo):
#     run_list = mo.ui.text_area(value="T1-PETAL-ARC\nIMP-P1b-SIGMOID-ARC", label="RUN_LIST (mỗi dòng một run)",
#                                rows=6)
#     extra = mo.ui.text(value="", label="EXTRA args (vd: --batch_per_gpu 16)")
#     cleanup = mo.ui.checkbox(value=True, label="--cleanup (chỉ giữ lora_only.pt)")
#     start = mo.ui.run_button(label="Start")
#     mo.vstack([run_list, extra, cleanup, start])
#     return cleanup, extra, run_list, start


# @app.cell
# def _(os, subprocess, sys):
#     GIT_REPO = "Thinh59/Biometrics-Face-HCMUS"
#     WORK = os.environ.get("PETAL_WORK", os.path.expanduser("~/petal_work"))
#     ROOT = os.path.join(WORK, "Biometrics-Face-HCMUS")
#     CODE = os.path.join(ROOT, "petalface")
#     REPO = os.path.join(CODE, "PETALface")
#     DATA = os.path.join(WORK, "data")
#     WEIGHTS = os.path.join(WORK, "weights")
#     RUNS = os.path.join(WORK, "runs")
#     for _d in (WORK, DATA, WEIGHTS, RUNS):
#         os.makedirs(_d, exist_ok=True)

#     def sh(cmd, cwd=None, env=None):
#         """Run a command, stream its output into the cell, fail loudly."""
#         print("$", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
#         p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
#                              bufsize=1, shell=isinstance(cmd, str))
#         for line in p.stdout:
#             print(line, end="", flush=True)
#         if p.wait():
#             raise RuntimeError(f"command failed ({p.returncode})")

#     def get_code():
#         token = os.environ.get("GITHUB_TOKEN", "")
#         url = f"https://{token + '@' if token else ''}github.com/{GIT_REPO}.git"
#         if os.path.exists(os.path.join(ROOT, ".git")):
#             r = subprocess.run(["git", "-C", ROOT, "pull", "-q", url, "main"], capture_output=True, text=True)
#         else:
#             r = subprocess.run(["git", "clone", "-q", "--depth", "1", url, ROOT], capture_output=True, text=True)
#         if r.returncode:
#             raise RuntimeError("git failed: " + (r.stderr.replace(token, "***") if token else r.stderr))
#         print(subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%h %s (%cr)"], capture_output=True,
#                              text=True).stdout)
#         if os.path.join(CODE, "tools") not in sys.path:
#             sys.path.insert(0, os.path.join(CODE, "tools"))
#     return CODE, DATA, REPO, RUNS, WEIGHTS, WORK, get_code, sh


# @app.cell
# def _(CODE, DATA, REPO, WEIGHTS, get_code, json, os, sh, start, sys):
#     if start.value:
#         get_code()
#         import env_setup
#         ENV = env_setup.setup(CODE, REPO)
#         if ENV.get("warning"):
#             raise RuntimeError(ENV["warning"])
#         if ENV.get("torch_reinstalled"):
#             print("torch was re-installed for this GPU: RESTART the notebook kernel, then press Start again")
#         if not os.path.exists(os.path.join(DATA, "iqa_threshold.json")):
#             sh([sys.executable, f"{CODE}/tools/download_assets.py", "--data_root", DATA, "--weights", WEIGHTS,
#                 "--models", "swin_cosface_webface4m", "swin_arcface_webface4m"])
#             sh([sys.executable, f"{CODE}/tools/prepare_tinyface.py", "--src", f"{DATA}/_raw_tinyface", "--out", DATA,
#                 "--mode", "resize"])
#             sh([sys.executable, f"{CODE}/tools/compute_iqa_threshold.py", "--train_dir", f"{DATA}/tinyface_train_112",
#                 "--out", f"{DATA}/iqa_threshold.json", "--iqa", "cnniqa", "brisque"])
#         print(json.dumps(json.load(open(os.path.join(DATA, "tinyface_stats.json")))))
#         setup_done = True
#     else:
#         setup_done = False
#     return (setup_done,)


# @app.cell
# def _(
#     CODE,
#     DATA,
#     REPO,
#     RUNS,
#     WEIGHTS,
#     cleanup,
#     extra,
#     os,
#     run_list,
#     setup_done,
#     sh,
#     sys,
#     time,
# ):
#     finished = []
#     if setup_done:
#         from experiments import R
#         from env_setup import get_weights
#         jobs = []
#         for _item in [x.strip() for x in run_list.value.splitlines() if x.strip()]:
#             _run, _, _seed = _item.partition("@")
#             if _run not in R:
#                 raise ValueError(f"unknown run {_run}")
#             _folder = f"{_run}-s{_seed}" if _seed and int(_seed) != R[_run].get("seed") else _run
#             jobs.append((_run, _seed, _folder))
#         get_weights(sorted({R[r]["pre"] for r, _, _ in jobs}), WEIGHTS)
#         for _run, _seed, _folder in jobs:
#             if os.path.exists(os.path.join(RUNS, _folder, "metrics.json")):
#                 print("skip (done):", _folder)
#                 continue
#             _t0 = time.time()
#             _cmd = [sys.executable, "tools/run_experiment.py", "--run", _run, "--repo", REPO, "--data_root", DATA,
#                     "--weights", WEIGHTS, "--out", RUNS] + (["--seed", _seed] if _seed else []) \
#                 + (["--cleanup"] if cleanup.value else []) + extra.value.split()
#             sh(_cmd, cwd=CODE)
#             print(f"==== {_folder}: {(time.time() - _t0) / 3600:.2f} h ====")
#             finished.append(_folder)
#     return (finished,)


# @app.cell
# def _(
#     CODE,
#     DATA,
#     RUNS,
#     WORK,
#     finished,
#     mo,
#     os,
#     setup_done,
#     sh,
#     shutil,
#     sys,
#     time,
# ):
#     if setup_done:
#         sh([sys.executable, "tools/collect_results.py", "--runs", RUNS, "--out", f"{RUNS}/results_molab.xlsx"], cwd=CODE)
#         sh([sys.executable, "tools/bio_metrics.py", "--runs", RUNS, "--data_root", DATA], cwd=CODE)
#         _stamp = time.strftime("%Y%m%d-%H%M")
#         _pack = os.path.join(WORK, f"pack_{_stamp}")
#         # zip holds runs/<RUN>/... -> uploaded as a Kaggle dataset it is found by PF03 (/kaggle/input/*/runs/*).
#         # Light copy: everything except full models / checkpoint links (lora_only.pt is kept, a few MB).
#         shutil.copytree(RUNS, os.path.join(_pack, "runs"),
#                         ignore=shutil.ignore_patterns("model.pt", "checkpoint_gpu_*.pt", "_ckpt"))
#         _zip = shutil.make_archive(os.path.join(WORK, f"runs_molab_{_stamp}"), "zip", _pack, "runs")
#         print("results:", _zip, f"{os.path.getsize(_zip) / 1e6:.1f} MB", "finished now:", finished)
#         if os.environ.get("HF_TOKEN") and os.environ.get("HF_RESULTS_REPO"):
#             from huggingface_hub import HfApi
#             HfApi().upload_file(path_or_fileobj=_zip, path_in_repo=os.path.basename(_zip),
#                                 repo_id=os.environ["HF_RESULTS_REPO"], repo_type="dataset")
#             print("uploaded to", os.environ["HF_RESULTS_REPO"])
#         _out = mo.download(data=open(_zip, "rb").read(), filename=os.path.basename(_zip),
#                            label="Tải kết quả (zip)")
#     else:
#         _out = mo.md("Bấm **Start** để chạy.")
#     _out
#     return


# if __name__ == "__main__":
#     app.run()
