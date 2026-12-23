# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo", "pyiqa", "gdown", "huggingface_hub", "timm", "pandas", "openpyxl", "matplotlib",
#                 "opencv-python-headless", "scikit-learn", "scikit-image", "scipy", "prettytable", "tensorboard"]
# ///
"""
PF02 on molab (marimo cloud notebook, Internet ON), with the OFFICIAL AdaFace-aligned TinyFace.

Replaces molab_PF_runner.py (no longer used): the data is built like notebook PF00b
(tools/prepare_data_adaface.py, align_mode "adaface_official", which run_experiment.py requires), not with
"--mode resize". Optional cache of that data in a PRIVATE Hugging Face dataset repo, so a new session restores
it in minutes instead of rebuilding it (~30 min).

  clone repo -> env_setup -> data (local / HF cache / build) -> run_experiment.py for RUN_LIST
  -> collect_results -> zip (no full models) to download, optional upload to HF.

Environment variables / secrets (all optional):
  GITHUB_TOKEN     read-only token if the repo is private
  HF_TOKEN         Hugging Face token with write access
  HF_DATA_REPO     e.g. <user>/petalface-data-private : the data tar is downloaded from / uploaded to it
  HF_RESULTS_REPO  e.g. <user>/petalface-runs-private : the results zip is uploaded to it
Storage on molab may not survive the session: DOWNLOAD THE ZIP at the end.
molab rules (docs.marimo.io/guides/molab, checked 23/12/2026): GPU only for approved users; 12 h per session, idle
sessions stop after 90 min; non-interactive jobs are not allowed. Notebooks are public (undiscoverable): never
write a token in the code. Backup only, one run at a time, stay at the notebook; the main place is Colab.
Open with:  marimo edit petalface/notebooks/colab_molab/molab_PF02_runner.py   (or upload the file to molab)
"""

import marimo

__generated_with = "0.17.6"
app = marimo.App(width="medium")


@app.cell
def _():
    import glob
    import json
    import os
    import shutil
    import subprocess
    import sys
    import time

    import marimo as mo
    return glob, json, mo, os, shutil, subprocess, sys, time


@app.cell
def _(mo):
    mo.md("""
    # PF02 trên molab (TinyFace bản căn AdaFace)
    1. Sửa **RUN_LIST** theo phân công (`docs/RUN_PLAN.md`). `RUN@SEED` = chạy lại run với seed khác.
    2. Bấm **Start**. Lần đầu notebook tự tải và chuẩn bị dữ liệu (~30 phút). Nếu đặt `HF_TOKEN` + `HF_DATA_REPO`,
       dữ liệu được lưu vào repo Hugging Face **private** và các lần sau chỉ tải về (~3–5 phút).
    3. Khi xong, **tải file zip kết quả** rồi `python tools/import_results.py <zip> --nb molab --who "<tên>"`.
       Bộ nhớ molab có thể bị xoá sau session.

    Run dở (có `checkpoint_gpu_0.pt` trong `runs/<RUN>/`) được train tiếp khi bấm Start lại, nếu bộ nhớ còn.
    **Luật molab:** GPU chỉ cấp cho tài khoản được duyệt, cấm chạy job không tương tác. Chỉ dùng dự phòng, chạy từng run.
    Không ghi token vào code (notebook trên molab là công khai).

    Dữ liệu AdaFace chỉ dùng trong nhóm: repo HF phải để **private**.
    """)
    return


@app.cell
def _(mo):
    run_list = mo.ui.text_area(value="T1-PETAL-ARC",
                               label="RUN_LIST (mỗi dòng một run)", rows=6)
    extra = mo.ui.text(value="", label="EXTRA args (vd: --epochs 1 để chạy thử)")
    cleanup = mo.ui.checkbox(value=True, label="--cleanup (chỉ giữ lora_only.pt)")
    start = mo.ui.run_button(label="Start")
    mo.vstack([run_list, extra, cleanup, start])
    return cleanup, extra, run_list, start


@app.cell
def _(os, subprocess, sys):
    GIT_REPO = "Thinh59/Biometrics-Face-HCMUS"
    GIT_BRANCH = os.environ.get("PETAL_BRANCH", "main")
    WORK = os.environ.get("PETAL_WORK", os.path.expanduser("~/petal_work"))
    ROOT = os.path.join(WORK, "Biometrics-Face-HCMUS")
    CODE = os.path.join(ROOT, "petalface")
    REPO = os.path.join(CODE, "PETALface")
    DATA = os.path.join(WORK, "data")
    WEIGHTS = os.path.join(WORK, "weights")
    RUNS = os.path.join(WORK, "runs")
    DATA_TAR_NAME = "petalface_data_adaface.tar"
    for _d in (WORK, DATA, WEIGHTS, RUNS):
        os.makedirs(_d, exist_ok=True)

    def sh(cmd, cwd=None, env=None, check=True):
        """Run a command, stream its output into the cell, fail loudly."""
        print("$", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             bufsize=1, shell=isinstance(cmd, str))
        for line in p.stdout:
            print(line, end="", flush=True)
        code = p.wait()
        if code and check:
            raise RuntimeError(f"command failed ({code})")
        return code

    def get_code():
        token = os.environ.get("GITHUB_TOKEN", "")
        url = f"https://{token + '@' if token else ''}github.com/{GIT_REPO}.git"
        if os.path.exists(os.path.join(ROOT, ".git")):
            r = subprocess.run(["git", "-C", ROOT, "pull", "-q", url, GIT_BRANCH], capture_output=True, text=True)
        else:
            r = subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", GIT_BRANCH, url, ROOT],
                               capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("git failed: " + (r.stderr.replace(token, "***") if token else r.stderr))
        print(subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%h %s (%cr)"], capture_output=True,
                             text=True).stdout)
        if not os.path.exists(os.path.join(CODE, "tools", "prepare_data_adaface.py")):
            raise RuntimeError(f"branch {GIT_BRANCH} has no tools/prepare_data_adaface.py: push it first")
        if os.path.join(CODE, "tools") not in sys.path:
            sys.path.insert(0, os.path.join(CODE, "tools"))
    return CODE, DATA, DATA_TAR_NAME, REPO, RUNS, WEIGHTS, WORK, get_code, sh


@app.cell
def _(CODE, DATA, DATA_TAR_NAME, REPO, WEIGHTS, WORK, get_code, json, os, sh, start, sys):
    setup_done = False
    if start.value:
        get_code()
        import env_setup
        ENV = env_setup.setup(CODE, REPO)
        if ENV.get("warning"):
            raise RuntimeError(ENV["warning"])
        if ENV.get("torch_reinstalled"):
            raise RuntimeError("torch was re-installed for this GPU: RESTART the notebook kernel, then press Start again")
        if not ENV.get("n_gpu"):
            raise RuntimeError("no GPU in this session")

        _prep = [sys.executable, f"{CODE}/tools/prepare_data_adaface.py"]
        _hf_repo = os.environ.get("HF_DATA_REPO") if os.environ.get("HF_TOKEN") else None
        _tar = os.path.join(WORK, DATA_TAR_NAME)
        if sh(_prep + ["check", "--data_root", DATA], check=False) == 0:
            print("data already prepared")
        else:
            _restored = False
            if _hf_repo:                                  # 1) cached tar in the private HF repo
                from huggingface_hub import hf_hub_download as _hf_dl
                try:
                    _hf_dl(repo_id=_hf_repo, filename=DATA_TAR_NAME, repo_type="dataset", local_dir=WORK)
                    sh(_prep + ["unpack", "--data_root", DATA, "--tar", _tar])
                    os.remove(_tar)
                    _restored = True
                except Exception as _e:  # noqa: BLE001  (no tar yet / network): build instead
                    print("no data cache in", _hf_repo, "->", repr(_e)[:200])
            if not _restored:                             # 2) build like PF00b
                sh(_prep + ["build", "--data_root", DATA, "--weights", WEIGHTS])
                if _hf_repo:
                    from huggingface_hub import HfApi as _HfApi
                    sh(_prep + ["pack", "--data_root", DATA, "--tar", _tar])
                    _api = _HfApi()
                    _api.create_repo(_hf_repo, repo_type="dataset", private=True, exist_ok=True)
                    _api.upload_file(path_or_fileobj=_tar, path_in_repo=DATA_TAR_NAME, repo_id=_hf_repo,
                                     repo_type="dataset")
                    os.remove(_tar)
                    print("data cached in", _hf_repo)
        print(json.dumps(json.load(open(os.path.join(DATA, "tinyface_stats.json")))))
        setup_done = True
    return (setup_done,)


@app.cell
def _(CODE, DATA, REPO, RUNS, WEIGHTS, cleanup, extra, glob, os, run_list, setup_done, sh, sys, time):
    finished = []
    if setup_done:
        from experiments import R
        from env_setup import get_weights
        jobs = []
        for _item in [x.strip() for x in run_list.value.splitlines() if x.strip()]:
            _run, _, _seed = _item.partition("@")
            if _run not in R:
                raise ValueError(f"unknown run {_run}")
            _folder = f"{_run}-s{_seed}" if _seed and int(_seed) != R[_run].get("seed") else _run
            jobs.append((_run, _seed, _folder))
        get_weights(sorted({R[r]["pre"] for r, _, _ in jobs}), WEIGHTS)
        for _run, _seed, _folder in jobs:
            if os.path.exists(os.path.join(RUNS, _folder, "metrics.json")):
                print("skip (done):", _folder)
                continue
            if glob.glob(os.path.join(RUNS, _folder, "checkpoint_gpu_*.pt")):
                print("resume:", _folder)
            _t0 = time.time()
            _cmd = [sys.executable, "tools/run_experiment.py", "--run", _run, "--repo", REPO, "--data_root", DATA,
                    "--weights", WEIGHTS, "--out", RUNS] + (["--seed", _seed] if _seed else []) \
                + (["--cleanup"] if cleanup.value else []) + extra.value.split()
            sh(_cmd, cwd=CODE)
            print(f"==== {_folder}: {(time.time() - _t0) / 3600:.2f} h ====")
            finished.append(_folder)
    return (finished,)


@app.cell
def _(CODE, RUNS, WORK, finished, mo, os, setup_done, sh, shutil, sys, time):
    if setup_done:
        sh([sys.executable, "tools/collect_results.py", "--runs", RUNS, "--out", f"{RUNS}/results_molab.xlsx"],
           cwd=CODE)
        _stamp = time.strftime("%Y%m%d-%H%M")
        _pack = os.path.join(WORK, f"pack_{_stamp}")
        # zip holds runs/<RUN>/... (what import_results.py and PF03 expect).
        # Light copy: everything except full models / checkpoints / features (lora_only.pt is kept, a few MB).
        shutil.copytree(RUNS, os.path.join(_pack, "runs"),
                        ignore=shutil.ignore_patterns("model.pt", "checkpoint_gpu_*.pt", "_ckpt", "results"))
        _zip = shutil.make_archive(os.path.join(WORK, f"runs_molab_{_stamp}"), "zip", _pack, "runs")
        shutil.rmtree(_pack, ignore_errors=True)
        print("results:", _zip, f"{os.path.getsize(_zip) / 1e6:.1f} MB", "finished now:", finished)
        if os.environ.get("HF_TOKEN") and os.environ.get("HF_RESULTS_REPO"):
            from huggingface_hub import HfApi as _HfApi
            _api = _HfApi()
            _api.create_repo(os.environ["HF_RESULTS_REPO"], repo_type="dataset", private=True, exist_ok=True)
            _api.upload_file(path_or_fileobj=_zip, path_in_repo=os.path.basename(_zip),
                             repo_id=os.environ["HF_RESULTS_REPO"], repo_type="dataset")
            print("uploaded to", os.environ["HF_RESULTS_REPO"])
        _out = mo.download(data=open(_zip, "rb").read(), filename=os.path.basename(_zip),
                           label="Tải kết quả (zip)")
    else:
        _out = mo.md("Bấm **Start** để chạy.")
    _out
    return


if __name__ == "__main__":
    app.run()
