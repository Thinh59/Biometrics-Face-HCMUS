# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo"]
# ///
"""
PF02 on molab (RTX Pro 6000). Three short cells; all the work is in petalface/tools/molab_session.py, fetched from
GitHub at every start. No way to upload this file? Create an empty molab notebook and paste the BODY of each cell
below (without "@app.cell", "def", "return"). Never write a token in the code: use the password boxes.
molab rules (checked 23/12/2026): GPU for approved users, 12 h per session, idle sessions stop after 90 min,
non-interactive jobs are not allowed -> one run (~25 min) per click, stay at the notebook.
"""
import marimo

__generated_with = "0.17.6"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    gh_token = mo.ui.text(kind="password", label="GitHub token (chỉ đọc repo nhóm)", full_width=True)
    hf_token = mo.ui.text(kind="password", label="Hugging Face token (quyền write)", full_width=True)
    run_name = mo.ui.dropdown(["T1-PETAL-ARC", "T1-PETAL-COS", "T1-PETAL-ARC12M", "IMP-P1b-SIGMOID-ARC@7",
                               "IMP-P1b-SIGMOID-ARC@42"], value="T1-PETAL-ARC", label="Run")
    smoke = mo.ui.checkbox(value=True, label="Chạy thử 1 epoch (bỏ tick khi chạy thật)")
    start = mo.ui.run_button(label="Start")
    mo.vstack([gh_token, hf_token, run_name, smoke, start])
    return gh_token, hf_token, mo, run_name, smoke, start


@app.cell
def _(gh_token, hf_token, mo, run_name, smoke, start):
    import io, os, shutil, subprocess, sys, urllib.request, zipfile
    mo.stop(not start.value, mo.md("Điền token, chọn run, bấm **Start**."))
    WORK = os.path.expanduser("~/petal_work")
    _req = urllib.request.Request("https://api.github.com/repos/Thinh59/Biometrics-Face-HCMUS/zipball/main",
                                  headers={"Authorization": f"Bearer {gh_token.value.strip()}"})
    _zip = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(_req).read()))
    shutil.rmtree(f"{WORK}/code", ignore_errors=True)
    _zip.extractall(f"{WORK}/code")
    _code = f"{WORK}/code/{_zip.namelist()[0].split('/')[0]}/petalface"
    _cmd = [sys.executable, "-u", f"{_code}/tools/molab_session.py", "--run", run_name.value, "--work", WORK]
    _p = subprocess.Popen(_cmd + (["--smoke"] if smoke.value else []), text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, env={**os.environ, "HF_TOKEN": hf_token.value.strip()})
    for _line in _p.stdout:
        print(_line, end="", flush=True)
    finished = _p.wait() == 0
    print("XONG" if finished else "LỖI: copy 40 dòng cuối gửi lại")
    return WORK, finished, os


@app.cell
def _(WORK, finished, mo, os):
    _small = f"{WORK}/PF02_results_molab.zip"
    mo.stop(not finished or not os.path.exists(_small), mo.md("Chưa có kết quả để tải."))
    mo.download(data=open(_small, "rb").read(), filename="PF02_results_molab.zip", label="Tải kết quả gọn (zip)")
    return


if __name__ == "__main__":
    app.run()
