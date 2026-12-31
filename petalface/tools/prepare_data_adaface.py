"""
Headless version of notebook PF00b: build the "petalface-data-adaface" data folder anywhere with Internet
(Colab, molab, local), then pack it into ONE tar so the next session restores it in a few minutes instead of
rebuilding it (~30 min).

  # build (GPU needed for the IQA threshold)
  python tools/prepare_data_adaface.py build  --data_root /content/data --weights /content/weights
  # cache: one uncompressed tar (jpgs do not compress), e.g. on Google Drive or a private HF dataset repo
  python tools/prepare_data_adaface.py pack   --data_root /content/data --tar /content/drive/MyDrive/petalface/petalface_data_adaface.tar
  python tools/prepare_data_adaface.py unpack --data_root /content/data --tar /content/drive/MyDrive/petalface/petalface_data_adaface.tar
  python tools/prepare_data_adaface.py check  --data_root /content/data

Same result as PF00b (layout of tools/prepare_tinyface.py, tinyface_stats.json with align_mode
"adaface_official", which tools/run_experiment.py requires).
The AdaFace archive is not public: request it with AdaFace's Google form, https://forms.gle/Mz1LNrQwn1Bwjvo86, then
pass the Drive file ID (or the whole link) you receive with --adaface_id or the env variable ADAFACE_FILE_ID.
Never commit that link; keep the data and the tar PRIVATE (group only).
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ADAFACE_FORM = "https://forms.gle/Mz1LNrQwn1Bwjvo86"  # request form of the AdaFace authors
ADAFACE_FILE_ID = os.environ.get("ADAFACE_FILE_ID", "")  # Drive file ID or link received from the form, never committed
EXT = (".jpg", ".jpeg", ".png")
SPLITS = ("Probe", "Gallery_Match", "Gallery_Distractor")
TEMP_DIRS = ("_download", "_raw_tinyface", "_adaface")
# what a finished data folder must hold (checked before training and before packing)
REQUIRED = ("tinyface_stats.json", "iqa_threshold.json", "tinyface/Testing_Set", "tinyface_train_112",
            "tinyface_aligned_112/Probe", "tinyface_aligned_112/Gallery_Match",
            "tinyface_aligned_112/Gallery_Distractor", "HQ_val")


def sh(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def stem(f):
    return os.path.splitext(os.path.basename(f))[0]


def images(root):
    return sorted(f for f in glob.glob(f"{root}/**/*", recursive=True) if f.lower().endswith(EXT))


DRIVE_URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"


def fetch_drive(file_id, out, tries=3, wait=30, url=DRIVE_URL):
    """Google Drive file -> out. gdown first; when it is refused ("too many users"), Drive's direct download address."""
    part = out + ".part"
    for k in range(tries):
        for how in ("gdown", "direct"):
            try:
                if how == "gdown":
                    import gdown
                    gdown.download(id=file_id, output=part, quiet=False)
                else:
                    print("trying the direct Drive address ...", flush=True)
                    with urllib.request.urlopen(url.format(file_id), timeout=60) as r, open(part, "wb") as f:
                        shutil.copyfileobj(r, f, 1 << 20)
                if os.path.exists(part) and (zipfile.is_zipfile(part) or tarfile.is_tarfile(part)):
                    os.replace(part, out)
                    print(f"downloaded {out} ({os.path.getsize(out) / 2**20:.0f} MB)", flush=True)
                    return
                print(f"[{how}] Drive sent a web page or a cut file, not the archive", flush=True)
            except Exception as e:  # noqa: BLE001  (quota page, network): try the other way
                print(f"[{how}] failed: {str(e).strip()[:200]}", flush=True)
            if os.path.exists(part):
                os.remove(part)
        if k + 1 < tries:
            time.sleep(wait)
    raise SystemExit("Google Drive still refuses the AdaFace file: try again in a few hours, or put the archive at " + out)


# --------------------------------------------------------------------------------------------
def check(data_root, quiet=False):
    """Return a list of problems (empty = the folder is ready for run_experiment.py)."""
    problems = [p for p in REQUIRED if not os.path.exists(os.path.join(data_root, p))]
    sp = os.path.join(data_root, "tinyface_stats.json")
    if os.path.exists(sp):
        st = json.load(open(sp))
        if st.get("align_mode") != "adaface_official":
            problems.append(f"align_mode={st.get('align_mode')} (need adaface_official)")
        if not st.get("num_classes") or not st.get("num_image"):
            problems.append("tinyface_stats.json has no num_classes / num_image")
        elif (st["num_classes"], st["num_image"]) != (2570, 7804) and not quiet:
            print(f"NOTE: train set {st['num_classes']} classes / {st['num_image']} images (paper: 2570 / 7804): "
                  "report it")
    hq = sorted(os.listdir(os.path.join(data_root, "HQ_val"))) if os.path.isdir(os.path.join(data_root, "HQ_val")) else []
    if len([f for f in hq if f.endswith(".bin")]) < 6:
        problems.append(f"HQ_val holds {hq} (need 6 .bin)")
    if not quiet:
        print("data", data_root, "OK" if not problems else "NOT READY:\n  " + "\n  ".join(problems))
    return problems


def drive_id(link):
    """Drive file ID from an ID or a full share link."""
    m = re.search(r"(?:/d/|[?&]id=)([\w-]+)", link)
    return m.group(1) if m else link.strip()


def build(data_root, weights, adaface_id, keep_temp=False):
    arc = f"{data_root}/_download/adaface_tinyface.bin"
    if not adaface_id and not (os.path.exists(arc) and os.path.getsize(arc) > 0):
        raise SystemExit(f"The aligned TinyFace needs a request: fill in {ADAFACE_FORM}, then pass the Drive link you "
                         f"receive with --adaface_id or env ADAFACE_FILE_ID (or put the archive at {arc})")
    os.makedirs(data_root, exist_ok=True)
    py = sys.executable
    # 1) raw TinyFace (protocol .mat + MTCNN fallback for the train set) + the 6 HQ .bin files.
    #    No checkpoint here: the runners download the ones RUN_LIST needs.
    sh([py, f"{HERE}/download_assets.py", "--data_root", data_root, "--weights", weights, "--models"])
    # protocol files only (Testing_Set copied, no image conversion); stats are rewritten below
    sh([py, f"{HERE}/prepare_tinyface.py", "--src", f"{data_root}/_raw_tinyface", "--out", data_root,
        "--skip_test", "--skip_train"])

    # 2) official aligned set (AdaFace)
    import scipy.io
    dl, off = f"{data_root}/_download", f"{data_root}/_adaface"
    os.makedirs(dl, exist_ok=True)
    if not (os.path.exists(arc) and os.path.getsize(arc) > 0):
        fetch_drive(drive_id(adaface_id), arc)
    if not os.path.isdir(off) or not os.listdir(off):
        os.makedirs(off, exist_ok=True)
        if zipfile.is_zipfile(arc):
            zipfile.ZipFile(arc).extractall(off)
        elif tarfile.is_tarfile(arc):
            tarfile.open(arc).extractall(off)
        else:
            raise SystemExit("the AdaFace download is not a zip/tar: check the link (access rights?)")
    root = next((dp for dp, dn, _ in os.walk(off) if set(SPLITS) <= set(dn)), None)
    if not root:
        raise SystemExit(f"no folder with {SPLITS} inside the AdaFace archive ({off})")
    print("official test folder:", root)

    # 3) every protocol image must be in the official set
    have = {s: {stem(f) for f in images(f"{root}/{s}")} for s in SPLITS}
    T = f"{data_root}/tinyface/Testing_Set"
    need = {"Probe": {stem(p[0].item()) for p in scipy.io.loadmat(f"{T}/probe_img_ID_pairs.mat")["probe_set"]},
            "Gallery_Match": {stem(p[0].item())
                              for p in scipy.io.loadmat(f"{T}/gallery_match_img_ID_pairs.mat")["gallery_set"]}}
    for s in SPLITS:
        miss = len(need[s] - have[s]) if s in need else 0
        print(f"  {s:20s} {len(have[s]):7d} images | missing vs protocol: {miss}")
    if any(need[s] - have[s] for s in need):
        raise SystemExit("the official set misses protocol images")
    if len(have["Gallery_Distractor"]) != 153428:
        print("NOTE: distractors", len(have["Gallery_Distractor"]), "!= 153428 of the original set: report it")

    dst = f"{data_root}/tinyface_aligned_112"
    shutil.rmtree(dst, ignore_errors=True)
    for s in SPLITS:
        shutil.copytree(f"{root}/{s}", f"{dst}/{s}")

    # 4) train set: official one if present, MTCNN otherwise (not recommended: different alignment)
    sys.path.insert(0, HERE)
    from prepare_tinyface import identity_of
    tr = next((os.path.join(dp, n) for dp, dn, _ in os.walk(off) for n in ("Train", "Training_Set") if n in dn), None)
    tr_imgs = images(tr) if tr else []
    TR = f"{data_root}/tinyface_train_112"
    shutil.rmtree(TR, ignore_errors=True)
    if len(tr_imgs) >= 7000:
        ids = set()
        for p in tr_imgs:
            i = identity_of(p, tr)
            ids.add(i)
            os.makedirs(f"{TR}/{i}", exist_ok=True)
            shutil.copy(p, f"{TR}/{i}/{os.path.basename(p)}")
        stats = dict(num_classes=len(ids), num_image=len(tr_imgs), train_align="adaface_official",
                     mtcnn_fallback_ratio=None)
        print("official train set:", tr, len(ids), "identities,", len(tr_imgs), "images")
    else:
        print("no aligned train set in the archive -> MTCNN alignment of the raw train set", (len(tr_imgs), tr))
        sh([py, "-m", "pip", "install", "-q", "facenet-pytorch", "--no-deps"])
        sh([py, f"{HERE}/prepare_tinyface.py", "--src", f"{data_root}/_raw_tinyface", "--out", data_root,
            "--mode", "mtcnn", "--skip_test"])
        stats = json.load(open(f"{data_root}/tinyface_stats.json"))
        stats.update(train_align="mtcnn")
    stats.update(align_mode="adaface_official", test_align="adaface_official",
                 adaface_root=os.path.relpath(root, off))
    json.dump(stats, open(f"{data_root}/tinyface_stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=1))

    # 5) IQA threshold (GPU)
    sh([py, f"{HERE}/compute_iqa_threshold.py", "--train_dir", TR, "--out", f"{data_root}/iqa_threshold.json",
        "--iqa", "cnniqa", "brisque"])
    if not keep_temp:
        for d in TEMP_DIRS:
            shutil.rmtree(os.path.join(data_root, d), ignore_errors=True)
    if check(data_root):
        raise SystemExit("data folder incomplete, see above")


def pack(data_root, tar_path):
    """data_root -> one uncompressed tar (written locally first, then copied: Drive/FUSE dislikes random writes)."""
    if check(data_root):
        raise SystemExit("refusing to pack an incomplete data folder")
    tmp = os.path.join(os.path.dirname(os.path.abspath(data_root)), "_pack_" + os.path.basename(tar_path))
    members = [m for m in sorted(os.listdir(data_root)) if m not in TEMP_DIRS]
    sh(["tar", "-cf", tmp, "-C", data_root, *members])
    os.makedirs(os.path.dirname(os.path.abspath(tar_path)), exist_ok=True)
    shutil.move(tmp, tar_path + ".part")      # a cut session never leaves a half tar under the real name
    os.replace(tar_path + ".part", tar_path)
    print(f"packed {data_root} -> {tar_path} ({os.path.getsize(tar_path) / 2**30:.2f} GB)")


def unpack(data_root, tar_path):
    """Copy the tar to local disk first (reading 160k small files from Drive is very slow), then extract."""
    os.makedirs(data_root, exist_ok=True)
    local = os.path.join(os.path.dirname(os.path.abspath(data_root)), "_" + os.path.basename(tar_path))
    if not os.path.exists(local) or os.path.getsize(local) != os.path.getsize(tar_path):
        print("copying", tar_path, "->", local, flush=True)
        shutil.copy(tar_path, local)
    sh(["tar", "-xf", local, "-C", data_root])
    os.remove(local)
    if check(data_root):
        raise SystemExit("unpacked data incomplete: delete the tar and rebuild")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data_root", required=True)
    b.add_argument("--weights", required=True)
    b.add_argument("--adaface_id", default=ADAFACE_FILE_ID)
    b.add_argument("--keep_temp", action="store_true")
    for name in ("pack", "unpack"):
        p = sub.add_parser(name)
        p.add_argument("--data_root", required=True)
        p.add_argument("--tar", required=True)
    c = sub.add_parser("check")
    c.add_argument("--data_root", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.data_root, a.weights, a.adaface_id, a.keep_temp)
    elif a.cmd == "pack":
        pack(a.data_root, a.tar)
    elif a.cmd == "unpack":
        unpack(a.data_root, a.tar)
    else:
        sys.exit(1 if check(a.data_root) else 0)


if __name__ == "__main__":
    main()
