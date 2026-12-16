# """
# One environment setup for every PETALface notebook, online (Kaggle T4, Colab, molab) or OFFLINE
# (Kaggle RTX Pro 6000: Internet OFF).

# In a notebook (after the cell that defines CODE / REPO / WEIGHTS):
#     sys.path.insert(0, f"{CODE}/tools"); import env_setup
#     ENV = env_setup.setup(CODE, REPO)                    # packages + pyiqa weights + repo patch + GPU check
#     env_setup.get_weights(["swin_arcface_webface4m"], WEIGHTS)

# Offline bundle (build ONCE with notebook PF90 on a Kaggle T4 session with Internet ON, then save the output
# as a private Kaggle dataset "petalface-offline" and attach it to the offline notebooks):
#     petalface-offline/BUNDLE.json
#     petalface-offline/wheels/*.whl            pyiqa, gdown and every dependency missing from the Kaggle image
#     petalface-offline/torch_cu128/*.whl       optional: torch / torchvision built for Blackwell (sm_120)
#     petalface-offline/cache/pyiqa/*.pth       CNN-IQA / BRISQUE weights pyiqa would download at first use
#     petalface-offline/weights/<model>/model.pt  HF checkpoints (kartiknarayan/PETALface)
#     petalface-offline/Biometrics-Face-HCMUS/  the code (found by the notebooks' "offline code" branch)

#   python tools/env_setup.py build --out /kaggle/working/petalface-offline [--torch_cu128] [--models ...]
#   python tools/env_setup.py check
# """
# import argparse
# import glob
# import json
# import os
# import shutil
# import socket
# import subprocess
# import sys

# HERE = os.path.dirname(os.path.abspath(__file__))
# PIP_PKGS = ["pyiqa", "gdown", "huggingface_hub", "timm"]
# INPUT_GLOBS = ["/kaggle/input/*", "/kaggle/input/*/*", "/kaggle/input/*/*/*"]   # <slug>/ or datasets/<user>/<slug>/


# # --------------------------------------------------------------------------------------------
# def internet(host="huggingface.co", port=443, timeout=3.0):
#     try:
#         socket.create_connection((host, port), timeout=timeout).close()
#         return True
#     except OSError:
#         return False


# def find_bundle():
#     if os.environ.get("PETAL_BUNDLE") and os.path.exists(os.path.join(os.environ["PETAL_BUNDLE"], "BUNDLE.json")):
#         return os.environ["PETAL_BUNDLE"]            # molab / local copy of the bundle
#     for g in INPUT_GLOBS:
#         for d in sorted(glob.glob(g)):
#             if os.path.exists(os.path.join(d, "BUNDLE.json")):
#                 return d
#     return None


# def _pip(*args):
#     cmd = [sys.executable, "-m", "pip", "install", "-q", *args]
#     print("$ pip install", " ".join(args))
#     return subprocess.run(cmd).returncode


# def _missing(pkgs):
#     import importlib.util
#     mods = {"huggingface_hub": "huggingface_hub", "pyiqa": "pyiqa", "gdown": "gdown", "timm": "timm"}
#     return [p for p in pkgs if importlib.util.find_spec(mods.get(p, p)) is None]


# def pyiqa_cache_dir():
#     import torch
#     return os.path.join(torch.hub.get_dir(), "pyiqa")


# def gpu_report():
#     try:
#         import torch
#     except ImportError:
#         return {"torch": None}
#     rep = {"torch": torch.__version__, "cuda": torch.version.cuda, "n_gpu": torch.cuda.device_count()}
#     if torch.cuda.is_available():
#         caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
#         rep["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
#         rep["capability"] = caps
#         arch = torch.cuda.get_arch_list()
#         need = [f"sm_{a}{b}" for a, b in caps]
#         rep["arch_supported"] = all(n in arch or f"compute_{n[3:]}" in arch for n in need)
#         if not rep["arch_supported"]:
#             rep["warning"] = (f"this torch build ({torch.__version__}, arch {arch}) has no kernels for {need}. "
#                               "RTX Pro 6000 (Blackwell, sm_120) needs torch >= 2.7 built with CUDA 12.8: "
#                               "attach the offline bundle built with --torch_cu128, or pip install torch "
#                               "--index-url https://download.pytorch.org/whl/cu128 when online.")
#     return rep


# # --------------------------------------------------------------------------------------------
# def setup(code, repo, packages=PIP_PKGS, patch=True, quiet=False):
#     """Install / restore everything; returns a dict describing the environment (print it in the notebook)."""
#     online = internet()
#     bundle = find_bundle()
#     env = {"online": online, "bundle": bundle}
#     # checked in a SUBPROCESS: torch must not be imported here before a possible re-install
#     r = subprocess.run([sys.executable, os.path.abspath(__file__), "check"], capture_output=True, text=True)
#     gr = json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip().startswith("{") else {}
#     if not gr.get("arch_supported", True):
#         if "torch" in sys.modules:
#             print("[env] WARNING: torch already imported in this kernel; restart it after the re-install")
#         wheels = glob.glob(os.path.join(bundle or "", "torch_cu128", "*.whl")) if bundle else []
#         if wheels:
#             print("[env] installing torch cu128 from the bundle (Blackwell support) ...")
#             _pip("--no-index", "--find-links", os.path.join(bundle, "torch_cu128"), "--find-links",
#                  os.path.join(bundle, "wheels"), "torch", "torchvision")
#             env["torch_reinstalled"] = True
#         elif online:
#             print("[env] installing torch cu128 from download.pytorch.org (Blackwell support) ...")
#             _pip("torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128")
#             env["torch_reinstalled"] = True
#     miss = _missing(packages)
#     if miss:
#         if bundle and glob.glob(os.path.join(bundle, "wheels", "*.whl")):
#             if _pip("--no-index", "--find-links", os.path.join(bundle, "wheels"), *miss):
#                 raise SystemExit("[env] offline install failed: was the bundle built on the same Kaggle image "
#                                  "(python version)? Rebuild it with PF90.")
#         elif online:
#             _pip(*miss)
#         else:
#             raise SystemExit(f"[env] missing {miss}, no internet and no offline bundle attached "
#                              "(build it with notebook PF90 and attach dataset 'petalface-offline').")
#     env["installed"] = miss
#     # pyiqa weights (CNN-IQA, BRISQUE) -> torch hub cache, so pyiqa never tries to download them offline
#     if bundle and os.path.isdir(os.path.join(bundle, "cache", "pyiqa")):
#         dst = pyiqa_cache_dir()
#         os.makedirs(dst, exist_ok=True)
#         for f in glob.glob(os.path.join(bundle, "cache", "pyiqa", "*")):
#             if not os.path.exists(os.path.join(dst, os.path.basename(f))):
#                 shutil.copy(f, dst)
#         env["pyiqa_cache"] = dst
#     if patch:
#         r = subprocess.run([sys.executable, os.path.join(code, "tools", "patch_petalface.py"), "--repo", repo],
#                            capture_output=True, text=True)
#         if r.returncode:
#             raise SystemExit("patch_petalface failed:\n" + r.stdout + r.stderr)
#         env["patched"] = True
#     env.update(gpu_report())
#     if not quiet:
#         print(json.dumps(env, indent=1, default=str))
#         if env.get("warning"):
#             print("\n!!! " + env["warning"])
#     return env


# def get_weights(models, weights_dir):
#     """Make <weights_dir>/<m>/model.pt available: from an attached dataset (symlink) or Hugging Face."""
#     os.makedirs(weights_dir, exist_ok=True)
#     for m in models:
#         dst = os.path.join(weights_dir, m, "model.pt")
#         if os.path.exists(dst):
#             continue
#         src = None
#         for g in INPUT_GLOBS:
#             for d in glob.glob(g):
#                 for cand in (os.path.join(d, m, "model.pt"), os.path.join(d, "weights", m, "model.pt")):
#                     if os.path.exists(cand):
#                         src = cand
#                         break
#         os.makedirs(os.path.dirname(dst), exist_ok=True)
#         if src:
#             os.symlink(src, dst)
#             print(f"[weights] {m}: linked from {src}")
#         elif internet():
#             from huggingface_hub import hf_hub_download
#             hf_hub_download(repo_id="kartiknarayan/PETALface", filename=f"{m}/model.pt", local_dir=weights_dir)
#             print(f"[weights] {m}: downloaded from Hugging Face")
#         else:
#             raise SystemExit(f"[weights] {m} not found in /kaggle/input and no internet: add it to the "
#                              "petalface-offline bundle (PF90) or attach a dataset holding <model>/model.pt")
#     return weights_dir


# # --------------------------------------------------------------------------------------------
# def build_bundle(out, models, torch_cu128=False, code_root=None, extra_pkgs=()):
#     """Run ONLINE on the same Kaggle image the offline notebook will use."""
#     os.makedirs(os.path.join(out, "wheels"), exist_ok=True)
#     pkgs = list(PIP_PKGS) + list(extra_pkgs)
#     report = os.path.join(out, "_pip_report.json")
#     # 1) which distributions pip WOULD add to this image -> download exactly those (no torch re-download).
#     #    Must run in a FRESH session: if pyiqa is already installed, pip has nothing to report.
#     if not _missing(["pyiqa"]):
#         raise SystemExit("pyiqa is already installed in this session: restart the session (fresh image) and "
#                          "run the bundle build before anything installs packages")
#     subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "-q", "--report", report, *pkgs],
#                    check=True)
#     rep = json.load(open(report))
#     import importlib.metadata as md
#     todo = []
#     for item in rep.get("install", []):
#         name, ver = item["metadata"]["name"], item["metadata"]["version"]
#         try:
#             if md.version(name) == ver:
#                 continue                          # already in the image
#         except md.PackageNotFoundError:
#             pass
#         todo.append(f"{name}=={ver}")
#     print(f"[bundle] {len(todo)} wheels to download:", todo)
#     if todo:
#         subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d",
#                         os.path.join(out, "wheels"), *todo], check=True)
#     os.remove(report)
#     # source-only packages (e.g. openai-clip) cannot be built offline (no setuptools wheel) -> build now
#     for f in sorted(glob.glob(os.path.join(out, "wheels", "*"))):
#         if not f.endswith(".whl"):
#             print("[bundle] building wheel for", os.path.basename(f))
#             subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w",
#                             os.path.join(out, "wheels"), f], check=True)
#             os.remove(f)
#     if torch_cu128:
#         d = os.path.join(out, "torch_cu128")
#         os.makedirs(d, exist_ok=True)
#         subprocess.run([sys.executable, "-m", "pip", "download", "-q", "-d", d, "torch", "torchvision",
#                         "--index-url", "https://download.pytorch.org/whl/cu128"], check=True)
#     # 2) pyiqa weights: instantiate the metrics once (downloads into the torch hub cache) then copy
#     if _pip("--no-index", "--find-links", os.path.join(out, "wheels"), *pkgs):   # proves the wheels suffice
#         raise SystemExit("[bundle] offline install from the wheels failed (see pip output above)")
#     import pyiqa
#     for name in ("cnniqa", "brisque"):
#         pyiqa.create_metric(name, device="cpu")
#     os.makedirs(os.path.join(out, "cache"), exist_ok=True)
#     shutil.copytree(pyiqa_cache_dir(), os.path.join(out, "cache", "pyiqa"), dirs_exist_ok=True)
#     # 3) checkpoints
#     if models:
#         get_weights(models, os.path.join(out, "weights"))
#         for m in models:                          # replace symlinks by files inside the bundle
#             p = os.path.join(out, "weights", m, "model.pt")
#             if os.path.islink(p):
#                 real = os.path.realpath(p)
#                 os.remove(p)
#                 shutil.copy(real, p)
#     # 4) code (without .git, data, runs)
#     if code_root:
#         dst = os.path.join(out, os.path.basename(os.path.abspath(code_root)))
#         shutil.copytree(code_root, dst, dirs_exist_ok=True,
#                         ignore=shutil.ignore_patterns(".git", "data", "runs", "weights", "__pycache__", "*.pt"))
#     import torch
#     meta = {"python": sys.version.split()[0], "torch": torch.__version__, "wheels": todo,
#             "torch_cu128": torch_cu128, "models": models,
#             "pyiqa_cache": sorted(os.listdir(os.path.join(out, "cache", "pyiqa")))}
#     json.dump(meta, open(os.path.join(out, "BUNDLE.json"), "w"), indent=2)
#     print(json.dumps(meta, indent=2))
#     return out


# def main():
#     ap = argparse.ArgumentParser()
#     sub = ap.add_subparsers(dest="cmd", required=True)
#     b = sub.add_parser("build")
#     b.add_argument("--out", required=True)
#     b.add_argument("--models", nargs="*", default=[])
#     b.add_argument("--torch_cu128", action="store_true")
#     b.add_argument("--code_root", default="")
#     b.add_argument("--extra", nargs="*", default=[], help="extra pip packages, e.g. facenet-pytorch")
#     sub.add_parser("check")
#     args = ap.parse_args()
#     if args.cmd == "build":
#         build_bundle(args.out, args.models, args.torch_cu128, args.code_root or None, args.extra)
#     else:
#         print(json.dumps({"online": internet(), "bundle": find_bundle(), **gpu_report()}, default=str))


# if __name__ == "__main__":
#     main()
