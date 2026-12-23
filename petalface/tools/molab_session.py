"""
One PETALface run on molab (RTX Pro 6000, Internet ON), called by notebooks/colab_molab/molab_PF02_runner.py.

  python tools/molab_session.py --run T1-PETAL-ARC --work ~/petal_work [--smoke]

Steps: packages -> env_setup (torch / GPU check, repo patch) -> data (local, private HF repo, or build ~30 min)
-> restore finished runs from HF -> train + eval -> check the outputs -> upload to HF -> zips.
The molab disk may be wiped after a session, so everything worth keeping goes to ONE PRIVATE Hugging Face dataset
repo (default <user>/petalface-private, token in env HF_TOKEN):
  petalface_data_adaface.tar     prepared data (AdaFace-aligned TinyFace: group only, never public)
  runs/<RUN>/                    metrics, logs, lora_only.pt, features (no full model, no checkpoint)
  petalface-runs-thinh-1.zip     the same runs in one file, for the Kaggle dataset used by PF03 / PF04 / PF05
Without HF_TOKEN it still runs, but nothing survives the session except what you download.
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
REPO = os.path.join(CODE, "PETALface")
TAR = "petalface_data_adaface.tar"
SHARE = "petalface-runs-thinh-1.zip"
SMALL = "PF02_results_molab.zip"
PKGS = {"torch": "torch", "torchvision": "torchvision", "numpy": "numpy", "scipy": "scipy", "pandas": "pandas",
        "sklearn": "scikit-learn", "skimage": "scikit-image", "matplotlib": "matplotlib", "tqdm": "tqdm",
        "openpyxl": "openpyxl", "timm": "timm", "pyiqa": "pyiqa", "gdown": "gdown",
        "huggingface_hub": "huggingface_hub", "tensorboard": "tensorboard", "prettytable": "prettytable",
        "cv2": "opencv-python-headless"}
NEEDED = ("metrics.json", "lora_only.pt", "tinyface_features.npy", "tinyface_image_paths.txt", "hq_scores.npz")
NOT_KEPT = re.compile(r"(^|/)(checkpoint_gpu_[^/]*\.pt|model\.pt)$|(^|/)(_ckpt|results|tensorboard|__pycache__)(/|$)")
LIGHT = re.compile(r"\.(json|csv|xlsx|txt|md|log|png|pdf|svg)$", re.I)


def say(*a):
    print(*a, flush=True)


def sh(cmd, cwd=None, log=None):
    """Run a command; full output to `log`, only plain lines + one progress line a minute to the screen."""
    say("$", " ".join(cmd))
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         errors="replace")
    f = open(log, "a", encoding="utf-8") if log else None
    last, tail = 0.0, []
    for line in p.stdout:                          # text mode turns the \r of tqdm into line ends
        if f:
            f.write(line)
        tail = (tail + [line])[-40:]
        noisy = re.search(r"\d+%\||it/s|s/it|samples/sec", line)
        if not noisy or time.time() - last > 60:
            print(line, end="", flush=True)
            if noisy:
                last = time.time()
    if f:
        f.close()
    if p.wait():
        raise SystemExit(f"FAILED ({p.returncode}): {' '.join(cmd[:4])} ...\nlast lines:\n" + "".join(tail))


def packages():
    """molab uses uv environments, which may come without pip and without their bin folder on PATH."""
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
    if importlib.util.find_spec("pip") is None:
        if subprocess.run([sys.executable, "-m", "ensurepip", "-q"]).returncode:
            sh([shutil.which("uv") or "uv", "pip", "install", "--python", sys.executable, "pip"])
    miss = [p for m, p in PKGS.items() if importlib.util.find_spec(m) is None]
    if miss:
        sh([sys.executable, "-m", "pip", "install", "-q", *miss])
    if subprocess.run([sys.executable, "-c", "import cv2"], capture_output=True).returncode:   # no libGL
        sh([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "opencv-python"])
        sh([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", "opencv-python-headless"])
    if not shutil.which("torchrun"):
        raise SystemExit("torchrun not found next to " + sys.executable)


class Store:
    """Private HF dataset repo; every method is a no-op without a token."""

    def __init__(self, repo):
        self.api = None
        if not os.environ.get("HF_TOKEN"):
            say("NOTE: no HF token -> data and results are NOT kept after this session")
            return
        from huggingface_hub import HfApi
        self.api = HfApi(token=os.environ["HF_TOKEN"])
        self.repo = repo or f"{self.api.whoami()['name']}/petalface-private"
        self.api.create_repo(self.repo, repo_type="dataset", private=True, exist_ok=True)
        if not self.api.repo_info(self.repo, repo_type="dataset").private:
            raise SystemExit(f"{self.repo} is PUBLIC: make it private first (AdaFace data is for the group only)")
        self.files = set(self.api.list_repo_files(self.repo, repo_type="dataset"))
        say("HF private repo:", self.repo, f"({len(self.files)} files)")

    def has(self, name):
        return self.api is not None and name in self.files

    def get(self, name, folder):
        return self.api.hf_hub_download(self.repo, name, repo_type="dataset", local_dir=folder)

    def put(self, path, name):
        if self.api:
            self.api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=self.repo, repo_type="dataset")
            say("uploaded", name)


def prepare_data(store, data, weights, work):
    prep = [sys.executable, os.path.join(HERE, "prepare_data_adaface.py")]
    tar = os.path.join(work, TAR)
    if subprocess.run(prep + ["check", "--data_root", data], capture_output=True).returncode == 0:
        say("data already on disk")
    elif store.has(TAR):
        store.get(TAR, work)
        sh(prep + ["unpack", "--data_root", data, "--tar", tar])
        os.remove(tar)
    else:
        say("building the data (~30 min, first time only)")
        sh(prep + ["build", "--data_root", data, "--weights", weights])
    if store.api and not store.has(TAR):
        sh(prep + ["pack", "--data_root", data, "--tar", tar])
        store.put(tar, TAR)
        os.remove(tar)
    say(open(os.path.join(data, "tinyface_stats.json")).read())


def kept(folder):
    """Files of a run folder worth keeping, relative to it."""
    out = []
    for d, _, files in os.walk(folder):
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), folder).replace(os.sep, "/")
            if not NOT_KEPT.search(rel):
                out.append(rel)
    return sorted(out)


def problems(folder):
    bad = [f for f in NEEDED if not os.path.exists(os.path.join(folder, f))]
    if "metrics.json" not in bad:
        m = json.load(open(os.path.join(folder, "metrics.json")))
        bad += [f"metrics.json has no {k}" for k in ("tinyface", "hq") if not m.get(k)]
    return bad


def make_zips(runs, work):
    done = [r for r in sorted(os.listdir(runs)) if os.path.isdir(os.path.join(runs, r))
            and not problems(os.path.join(runs, r))]
    share, small = os.path.join(work, SHARE), os.path.join(work, SMALL)
    with zipfile.ZipFile(share, "w", zipfile.ZIP_STORED, allowZip64=True) as a, \
            zipfile.ZipFile(small, "w", zipfile.ZIP_DEFLATED) as b:
        for r in done:
            for rel in kept(os.path.join(runs, r)):
                src, arc = os.path.join(runs, r, rel), f"runs/{r}/{rel}"
                a.write(src, arc)
                if LIGHT.search(rel) and not rel.endswith("tinyface_image_paths.txt"):
                    b.write(src, arc)
    return share, small, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="RUN or RUN@SEED (tools/experiments.py)")
    ap.add_argument("--work", default=os.path.expanduser("~/petal_work"))
    ap.add_argument("--hf_repo", default="")
    ap.add_argument("--smoke", action="store_true", help="1 epoch, separate folder, results not uploaded")
    a = ap.parse_args()
    work = os.path.abspath(os.path.expanduser(a.work))
    data, weights = os.path.join(work, "data"), os.path.join(work, "weights")
    runs = os.path.join(work, "runs_smoke" if a.smoke else "runs")
    for d in (data, weights, runs):
        os.makedirs(d, exist_ok=True)
    os.environ.setdefault("NUM_WORKERS", "4")

    packages()
    sys.path.insert(0, HERE)
    import env_setup
    env = env_setup.setup(CODE, REPO)
    if env.get("torch_reinstalled") and not os.environ.get("PETAL_RESTARTED"):
        say("torch was re-installed -> restarting this script once")
        os.environ["PETAL_RESTARTED"] = "1"
        os.execv(sys.executable, [sys.executable, "-u", os.path.abspath(__file__)] + sys.argv[1:])
    if not env.get("n_gpu"):
        raise SystemExit("NO GPU: click the notebook specs button in the molab header, turn the GPU on, run again")
    if env.get("warning"):
        raise SystemExit(env["warning"])

    from experiments import R
    run, _, seed = a.run.partition("@")
    if run not in R:
        raise SystemExit(f"unknown run {run}")
    folder = f"{run}-s{seed}" if seed and int(seed) != R[run].get("seed") else run
    store = Store(a.hf_repo)
    if store.api and not a.smoke:                  # finished runs of earlier sessions
        for f in sorted(store.files):
            if f.startswith("runs/") and not os.path.exists(os.path.join(work, f)):
                store.get(f, work)
    dst = os.path.join(runs, folder)
    if not a.smoke and os.path.isdir(dst) and not problems(dst):
        say("already done:", folder)
    else:
        prepare_data(store, data, weights, work)
        env_setup.get_weights([R[run]["pre"]], weights)
        t0 = time.time()
        sh([sys.executable, "-u", "tools/run_experiment.py", "--run", run, "--repo", REPO, "--data_root", data,
            "--weights", weights, "--out", runs, "--cleanup"] + (["--seed", seed] if seed else [])
           + (["--epochs", "1"] if a.smoke else []), cwd=CODE, log=os.path.join(work, f"screen_{folder}.log"))
        say(f"==== {folder}: {(time.time() - t0) / 60:.0f} min ====")
        bad = problems(dst)
        if bad:
            raise SystemExit(f"{folder} is incomplete: {bad}. See {dst}/run.log")
        if a.smoke:
            say("SMOKE TEST OK: the whole pipeline works. Untick the smoke box and run for real.")
            shutil.rmtree(runs)
            return
        if store.api:
            store.api.upload_folder(folder_path=dst, path_in_repo=f"runs/{folder}", repo_id=store.repo,
                                    repo_type="dataset", allow_patterns=kept(dst))
            say("uploaded runs/" + folder)
    if a.smoke:
        return
    share, small, done = make_zips(runs, work)
    store.put(share, SHARE)
    m = json.load(open(os.path.join(dst, "metrics.json")))
    say(json.dumps({"run": folder, "tinyface": m["tinyface"], "hq": m["hq"]}, indent=1))
    say("finished runs:", done, f"\nfor Kaggle: {share} ({os.path.getsize(share) / 2**30:.2f} GB)\nfor results/: {small}")


if __name__ == "__main__":
    main()
