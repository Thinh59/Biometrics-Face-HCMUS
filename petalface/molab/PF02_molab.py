# # /// script
# # requires-python = ">=3.10"
# # dependencies = ["marimo"]
# # ///
# """
# PF02 on molab (marimo cloud notebook, RTX Pro 6000, Internet ON): the whole runner in this ONE file.

# Start -> code (GitHub) -> packages, GPU check, repo patch -> data (disk / private HF repo / build ~30 min)
# -> train + eval ONE run -> check the outputs -> save to a PRIVATE Hugging Face dataset repo -> zips.
# The molab disk may be wiped after a session, so everything worth keeping goes to <HF user>/petalface-private:
#   petalface_data_adaface.tar     prepared data (AdaFace-aligned TinyFace: group only, never public)
#   runs/<RUN>/                    metrics, logs, lora_only.pt, features (no full model, no checkpoint)
#   petalface-runs-<name>.zip      the same runs in one file -> Kaggle dataset for PF03 / PF04 / PF05

# Tokens: type them in the password boxes, NEVER in the code (molab notebooks are public).
# molab rules (checked 23/12/2026): GPU for approved users, 12 h per session, idle sessions stop after 90 min,
# non-interactive jobs are not allowed -> one run (~25 min) per click, stay at the notebook.
# """
# import marimo

# __generated_with = "0.17.6"
# app = marimo.App(width="medium")


# @app.cell
# def _():
#     import marimo as mo

#     # runs of each member (docs/RUN_PLAN.md); the zip is named petalface-runs-<name>.zip
#     MEMBERS = {
#         "Châu Thịnh": ("thinh-1", ["T1-PETAL-ARC", "T1-PETAL-COS", "T1-PETAL-ARC12M", "IMP-P1b-SIGMOID-ARC@7",
#                                    "IMP-P1b-SIGMOID-ARC@42"]),
#         "Như Quỳnh": ("quynh-molab", ["T1-LORA-COS", "T1-LORA-ARC", "T3-ATT-FEAT", "T3-ATT-MLP-FEAT",
#                                       "T3-ATT-MLP-PROJ-FEAT", "T3-ATT-MLP-PROJ-RED-FEAT"]),
#         "Hồng Thanh": ("thanh-molab", ["IMP-P1a-UNIT", "IMP-P1b-SIGMOID", "IMP-P1c-CLIP", "IMP-P1b-SIGMOID-ARC",
#                                        "IMP-LR-4e-5", "IMP-P2-MEDIAN"]),
#         "Trọng Hoà": ("hoa-molab", ["T1-PETAL-ARC@7", "T1-PETAL-ARC@42", "T1-LORA-ARC@7", "T1-LORA-ARC@42",
#                                     "T5-BRISQUE"]),
#         "Gia Bảo": ("bao-molab", ["OURS-PETAL-COS", "OURS-PETAL-ARC"]),
#         "Thuý Quy": ("quy-molab", ["T4-R2", "T4-R16", "T4-R64", "T4-R4", "T4-R32", "T4-R128"]),
#     }
#     gh_token = mo.ui.text(kind="password", label="GitHub token (chỉ đọc repo nhóm)", full_width=True)
#     hf_token = mo.ui.text(kind="password", label="Hugging Face token (quyền write)", full_width=True)
#     member = mo.ui.dropdown(list(MEMBERS), value="Châu Thịnh", label="Thành viên")
#     mo.vstack([mo.md("# PF02 trên molab\nBật GPU ở nút **notebook specs**, điền 2 token, chọn tên."),
#                gh_token, hf_token, member])
#     return MEMBERS, gh_token, hf_token, member, mo


# @app.cell
# def _(MEMBERS, member, mo):
#     TAG, _runs = MEMBERS[member.value]
#     run_name = mo.ui.dropdown(_runs, value=_runs[0], label="Run")
#     smoke = mo.ui.checkbox(value=True, label="Chạy thử 1 epoch (bỏ tick khi chạy thật)")
#     start = mo.ui.run_button(label="Start")
#     mo.vstack([run_name, smoke, start])
#     return TAG, run_name, smoke, start


# @app.cell
# def _():
#     import importlib
#     import importlib.util
#     import io
#     import json
#     import os
#     import re
#     import shutil
#     import subprocess
#     import sys
#     import time
#     import urllib.error
#     import urllib.request
#     import zipfile

#     GIT_REPO = "Thinh59/Biometrics-Face-HCMUS"
#     WORK = os.path.expanduser("~/petal_work")
#     TAR = "petalface_data_adaface.tar"
#     PKGS = {"torch": "torch", "torchvision": "torchvision", "numpy": "numpy", "scipy": "scipy", "pandas": "pandas",
#             "sklearn": "scikit-learn", "skimage": "scikit-image", "matplotlib": "matplotlib", "tqdm": "tqdm",
#             "openpyxl": "openpyxl", "timm": "timm", "pyiqa": "pyiqa", "gdown": "gdown",
#             "huggingface_hub": "huggingface_hub", "tensorboard": "tensorboard", "prettytable": "prettytable",
#             "cv2": "opencv-python-headless"}
#     NEEDED = ("metrics.json", "lora_only.pt", "tinyface_features.npy", "tinyface_image_paths.txt", "hq_scores.npz")
#     NOT_KEPT = re.compile(
#         r"(^|/)(checkpoint_gpu_[^/]*\.pt|model\.pt)$|(^|/)(_ckpt|results|tensorboard|__pycache__)(/|$)")
#     LIGHT = re.compile(r"\.(json|csv|xlsx|txt|md|log|png|pdf|svg)$", re.I)

#     def sh(cmd, cwd=None, log=None):
#         """Run a command; full output to `log`, plain lines + one progress line a minute to the screen."""
#         print("$", " ".join(cmd), flush=True)
#         p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
#                              errors="replace")
#         f = open(log, "a", encoding="utf-8") if log else None
#         last, tail = 0.0, []
#         for line in p.stdout:                      # text mode turns the \r of tqdm into line ends
#             if f:
#                 f.write(line)
#             tail = (tail + [line])[-40:]
#             noisy = re.search(r"\d+%\||it/s|s/it|samples/sec", line)
#             if not noisy or time.time() - last > 60:
#                 print(line, end="", flush=True)
#                 if noisy:
#                     last = time.time()
#         if f:
#             f.close()
#         if p.wait():
#             raise RuntimeError(f"FAILED ({p.returncode}): {' '.join(cmd[:4])} ...\nlast lines:\n" + "".join(tail))

#     def get_code(token, work):
#         """Newest main as a zip through the GitHub API (no git needed, token never in a command or url)."""
#         req = urllib.request.Request(f"https://api.github.com/repos/{GIT_REPO}/zipball/main")
#         if token:
#             req.add_header("Authorization", f"Bearer {token}")
#         try:
#             z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(req).read()))
#         except urllib.error.HTTPError as e:
#             raise RuntimeError(f"GitHub {e.code}: token sai, hết hạn hoặc chưa có quyền đọc repo nhóm") from None
#         shutil.rmtree(f"{work}/code", ignore_errors=True)
#         z.extractall(f"{work}/code")
#         code = f"{work}/code/{z.namelist()[0].split('/')[0]}/petalface"
#         for f in ("env_setup.py", "run_experiment.py", "prepare_data_adaface.py", "bio_metrics.py", "petal_ext.py"):
#             body = [x for x in open(f"{code}/tools/{f}", encoding="utf-8") if x.strip()]
#             if all(x.startswith("#") for x in body):
#                 raise RuntimeError(f"petalface/tools/{f} trên GitHub còn comment: bỏ comment, commit, push rồi chạy lại")
#         return code

#     def packages():
#         """molab uses uv environments: pip and the bin folder on PATH may be missing."""
#         bin_dir = os.path.dirname(sys.executable)
#         if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
#             os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
#         if importlib.util.find_spec("pip") is None:
#             if subprocess.run([sys.executable, "-m", "ensurepip"], capture_output=True).returncode:
#                 sh([shutil.which("uv") or "uv", "pip", "install", "--python", sys.executable, "pip"])
#         pip = [sys.executable, "-m", "pip"]
#         miss = [p for m, p in PKGS.items() if importlib.util.find_spec(m) is None]
#         if miss:
#             sh(pip + ["install", "-q", *miss])
#         if subprocess.run([sys.executable, "-c", "import cv2"], capture_output=True).returncode:      # no libGL
#             sh(pip + ["uninstall", "-q", "-y", "opencv-python"])
#             sh(pip + ["install", "-q", "--force-reinstall", "--no-deps", "opencv-python-headless"])
#         importlib.invalidate_caches()
#         if not shutil.which("torchrun"):
#             raise RuntimeError("torchrun not found next to " + sys.executable)

#     def tool(code, expr):
#         """Evaluate env_setup.<expr> in a fresh process: the notebook itself never imports torch."""
#         src = (f"import sys, json; sys.path.insert(0, {code + '/tools'!r}); import env_setup; "
#                f"print('RESULT=' + json.dumps(env_setup.{expr}, default=str))")
#         r = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True)
#         out = [x for x in r.stdout.splitlines() if x.startswith("RESULT=")]
#         if r.returncode or not out:
#             raise RuntimeError(f"env_setup.{expr.split('(')[0]} failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
#         return json.loads(out[-1][len("RESULT="):])

#     class Store:
#         """Private HF dataset repo; without a token nothing is kept after the session."""

#         def __init__(self, token):
#             self.api, self.files = None, set()
#             if not token:
#                 print("CHÚ Ý: không có HF token, hết phiên là mất dữ liệu và kết quả")
#                 return
#             from huggingface_hub import HfApi
#             self.api = HfApi(token=token)
#             self.repo = f"{self.api.whoami()['name']}/petalface-private"
#             self.api.create_repo(self.repo, repo_type="dataset", private=True, exist_ok=True)
#             if not self.api.repo_info(self.repo, repo_type="dataset").private:
#                 raise RuntimeError(f"{self.repo} đang PUBLIC: đổi sang private trước (dữ liệu chỉ dùng trong nhóm)")
#             self.files = set(self.api.list_repo_files(self.repo, repo_type="dataset"))
#             print("HF private repo:", self.repo, f"({len(self.files)} files)")

#         def get(self, name, folder):
#             self.api.hf_hub_download(self.repo, name, repo_type="dataset", local_dir=folder)

#         def put(self, path, name):
#             if self.api:
#                 self.api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=self.repo, repo_type="dataset")
#                 print("uploaded", name)

#         def put_run(self, folder, name):
#             if self.api:
#                 self.api.upload_folder(folder_path=folder, path_in_repo=f"runs/{name}", repo_id=self.repo,
#                                        repo_type="dataset", allow_patterns=kept(folder))
#                 print("uploaded runs/" + name)

#     def prepare_data(store, code, data, weights, work):
#         prep, tar = [sys.executable, f"{code}/tools/prepare_data_adaface.py"], f"{work}/{TAR}"
#         if subprocess.run(prep + ["check", "--data_root", data], capture_output=True).returncode == 0:
#             print("data already on disk")
#         elif TAR in store.files:
#             store.get(TAR, work)
#             sh(prep + ["unpack", "--data_root", data, "--tar", tar])
#             os.remove(tar)
#         else:
#             print("building the data (~30 min, first time only)")
#             sh(prep + ["build", "--data_root", data, "--weights", weights])
#         if store.api and TAR not in store.files:
#             sh(prep + ["pack", "--data_root", data, "--tar", tar])
#             store.put(tar, TAR)
#             os.remove(tar)
#         print(open(f"{data}/tinyface_stats.json").read())

#     def kept(folder):
#         """Files of a run folder worth keeping, relative to it."""
#         rel = [os.path.relpath(os.path.join(d, f), folder).replace(os.sep, "/")
#                for d, _, files in os.walk(folder) for f in files]
#         return sorted(r for r in rel if not NOT_KEPT.search(r))

#     def problems(folder):
#         bad = [f for f in NEEDED if not os.path.exists(f"{folder}/{f}")]
#         if "metrics.json" not in bad:
#             m = json.load(open(f"{folder}/metrics.json"))
#             bad += [f"metrics.json has no {k}" for k in ("tinyface", "hq") if not m.get(k)]
#         return bad

#     def make_zips(runs, work, tag):
#         """share = everything PF03/04/05 need (Kaggle dataset); small = tables and logs for tools/import_results.py"""
#         done = [r for r in sorted(os.listdir(runs)) if os.path.isdir(f"{runs}/{r}") and not problems(f"{runs}/{r}")]
#         share, small = f"{work}/petalface-runs-{tag}.zip", f"{work}/PF02_results_molab.zip"
#         with zipfile.ZipFile(share, "w", zipfile.ZIP_STORED, allowZip64=True) as a, \
#                 zipfile.ZipFile(small, "w", zipfile.ZIP_DEFLATED) as b:
#             for r in done:
#                 for rel in kept(f"{runs}/{r}"):
#                     a.write(f"{runs}/{r}/{rel}", f"runs/{r}/{rel}")
#                     if LIGHT.search(rel) and not rel.endswith("tinyface_image_paths.txt"):
#                         b.write(f"{runs}/{r}/{rel}", f"runs/{r}/{rel}")
#         return share, small, done

#     def run_one(item, tag, is_smoke, gh, hf, work=WORK):
#         """One run from start to saved results. Returns the small results zip (None for a smoke test)."""
#         data, weights = f"{work}/data", f"{work}/weights"
#         runs = f"{work}/runs_smoke" if is_smoke else f"{work}/runs"
#         for d in (data, weights, runs):
#             os.makedirs(d, exist_ok=True)
#         os.environ.setdefault("NUM_WORKERS", "4")
#         code = get_code(gh, work)
#         packages()
#         env = tool(code, f"setup({code!r}, {code + '/PETALface'!r}, quiet=True)")
#         print(json.dumps(env, indent=1))
#         if not env.get("n_gpu"):
#             raise RuntimeError("KHÔNG CÓ GPU: bấm nút notebook specs trên thanh đầu trang, bật GPU rồi chạy lại")
#         if env.get("warning"):
#             raise RuntimeError(env["warning"])

#         run, _, seed = item.partition("@")
#         folder = f"{run}-s{seed}" if seed else run
#         dst = f"{runs}/{folder}"
#         store = Store(hf)
#         if not is_smoke:                           # finished runs of earlier sessions
#             for f in sorted(store.files):
#                 if f.startswith("runs/") and not os.path.exists(f"{work}/{f}"):
#                     store.get(f, work)
#         if not is_smoke and os.path.isdir(dst) and not problems(dst):
#             print("already done:", folder)
#         else:
#             prepare_data(store, code, data, weights, work)
#             pre = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
#                                   "from experiments import R; print(R[sys.argv[2]]['pre'])", f"{code}/tools", run],
#                                  capture_output=True, text=True, check=True).stdout.strip()
#             tool(code, f"get_weights([{pre!r}], {weights!r})")
#             t0 = time.time()
#             sh([sys.executable, "-u", "tools/run_experiment.py", "--run", run, "--repo", f"{code}/PETALface",
#                 "--data_root", data, "--weights", weights, "--out", runs, "--cleanup"]
#                + (["--seed", seed] if seed else []) + (["--epochs", "1"] if is_smoke else []),
#                cwd=code, log=f"{work}/screen_{folder}.log")
#             print(f"==== {folder}: {(time.time() - t0) / 60:.0f} min ====")
#             bad = problems(dst)
#             if bad:
#                 raise RuntimeError(f"{folder} is incomplete: {bad}. See {dst}/run.log")
#             if not is_smoke:
#                 store.put_run(dst, folder)
#         if is_smoke:
#             shutil.rmtree(runs)
#             print("SMOKE TEST OK: bỏ tick 'Chạy thử' rồi chạy thật")
#             return None
#         share, small, done = make_zips(runs, work, tag)
#         store.put(share, os.path.basename(share))
#         m = json.load(open(f"{dst}/metrics.json"))
#         print(json.dumps({"run": folder, "tinyface": m["tinyface"], "hq": m["hq"]}, indent=1))
#         print("finished runs:", done, f"\nKaggle dataset: {share} ({os.path.getsize(share) / 2**30:.2f} GB)")
#         return small
#     return (run_one,)


# @app.cell
# def _(TAG, gh_token, hf_token, mo, run_name, run_one, smoke, start):
#     mo.stop(not start.value, mo.md("Bấm **Start** để chạy 1 run."))
#     small_zip = run_one(run_name.value, TAG, smoke.value, gh_token.value.strip(), hf_token.value.strip())
#     print("XONG")
#     return (small_zip,)


# @app.cell
# def _(mo, small_zip):
#     mo.stop(not small_zip, mo.md("Chạy thử xong, chưa có kết quả thật để tải."))
#     mo.download(data=open(small_zip, "rb").read(), filename="PF02_results_molab.zip",
#                 label="Tải kết quả gọn (zip) để import vào results/")
#     return


# if __name__ == "__main__":
#     app.run()
