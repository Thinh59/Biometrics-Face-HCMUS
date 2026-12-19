"""
Chép kết quả tải về từ Kaggle / molab vào thư mục results/ của repo, chỉ giữ số liệu và biểu đồ.

    python tools/import_results.py <thư mục hoặc file .zip tải về> --nb PF02 [--who "Như Quỳnh"] [--dry-run]

--nb: SN01 SN02 SN03 SN04 SN05 | PF00 PF01 PF02 PF03 PF04 PF05 | molab

Quy tắc (không đẩy dữ liệu sinh trắc, trọng số hay file điểm lớn lên GitHub):
  * chỉ nhận .json .csv .xlsx .txt .md .log, và .png/.pdf có tên là biểu đồ (roc, det, cmc, fig, alpha...);
  * bỏ mọi ảnh khuôn mặt (demo_cases.png, .jpg), trọng số (.pt), đặc trưng (.npy/.npz), file nén;
  * bỏ file điểm của ScoreNorm (*_raw.csv, *_normed.csv) và thư mục dữ liệu (data/, output/, code/...);
  * file > 5 MB bị bỏ, riêng file log chỉ giữ 3000 dòng cuối và alpha_*.csv được lấy mẫu đều
    (tên file thêm .sampled_everyN).

Thư mục đích:
  SNxx           -> results/scorenorm/SNxx/
  PF00/03/04/05  -> results/petalface/PFxx/
  mỗi thư mục run (có metrics.json) -> results/petalface/run_metrics/<tên run>/
Mỗi lần nhập ghi thêm một dòng vào results/INDEX.csv.
"""
import argparse
import csv
import datetime
import os
import re
import shutil
import sys
import tempfile
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
MAX = 5 * 1024 * 1024
OK_EXT = {".json", ".csv", ".xlsx", ".txt", ".md", ".log"}
FIG_EXT = {".png", ".pdf", ".svg"}
FIG_NAME = re.compile(r"(fig|roc|det|cmc|alpha|hist|plot|curve|dist|bar|delta|werm|seed|p3)", re.I)
SKIP_DIRS = {"data", "output", "code", "weights", "embedding", "protocol", "datasets", "_ckpt", "wandb",
             ".git", "__pycache__", ".ipynb_checkpoints", "Biometrics-Face-HCMUS", "survface", "tinyface",
             "bundle", "wheels", "torchhome", "pyiqa", "hf_cache"}
SKIP_FILE = re.compile(r"(_raw\.csv|_normed\.csv|demo_cases\.png|fig_faces[^/]*\.png|pairs\.csv|BUNDLE\.json)$", re.I)
NOTEBOOKS = ["SN01", "SN02", "SN03", "SN04", "SN05", "PF00", "PF01", "PF02", "PF03", "PF04", "PF05", "molab"]


def keep(path, nb):
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    if SKIP_FILE.search(name):
        return False, "file điểm / ảnh mặt / dữ liệu"
    if nb == "PF04" and ext != ".json":
        return False, "PF04 chỉ giữ json (hình demo có mặt người)"
    if ext in FIG_EXT:
        return (True, "") if FIG_NAME.search(name) else (False, "ảnh không phải biểu đồ")
    if ext not in OK_EXT:
        return False, f"đuôi {ext or '(không có)'} không nhận"
    if os.path.getsize(path) > MAX and ext != ".log" and not name.startswith("alpha_"):
        return False, "lớn hơn 5 MB"
    return True, ""


def copy(src, dst, dry):
    if dry:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if src.endswith(".log") and os.path.getsize(src) > MAX:
        lines = open(src, encoding="utf-8", errors="replace").readlines()[-3000:]
        open(dst, "w", encoding="utf-8").writelines(["# (chỉ giữ 3000 dòng cuối)\n"] + lines)
    elif os.path.basename(src).startswith("alpha_") and os.path.getsize(src) > MAX:
        # log α theo từng ảnh có thể rất lớn: giữ header + lấy mẫu đều các dòng cho vừa ~5 MB
        lines = open(src, encoding="utf-8", errors="replace").readlines()
        step = -(-os.path.getsize(src) // MAX)
        root, ext = os.path.splitext(dst)
        open(f"{root}.sampled_every{step}{ext}", "w", encoding="utf-8").writelines(lines[:1] + lines[1::step])
    else:
        shutil.copy2(src, dst)


def walk(src):
    for d, dirs, files in os.walk(src):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            yield os.path.join(d, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--nb", required=True, choices=NOTEBOOKS)
    ap.add_argument("--who", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    tmp = None
    src = os.path.abspath(a.src)
    if zipfile.is_zipfile(src):
        tmp = tempfile.mkdtemp(prefix="import_results_")
        zipfile.ZipFile(src).extractall(tmp)  # extractall bỏ các đường dẫn '..' nguy hiểm
        src = tmp
    if not os.path.isdir(src):
        sys.exit(f"Không thấy thư mục: {src}")

    # thư mục run = thư mục có metrics.json (PF01, PF02, PF03, molab đều tạo dạng này)
    run_dirs = sorted({os.path.dirname(p) for p in walk(src) if os.path.basename(p) == "metrics.json"})
    base = os.path.join(RES, "scorenorm" if a.nb.startswith("SN") else "petalface", a.nb)
    copied, skipped = [], []
    for p in walk(src):
        ok, why = keep(p, a.nb)
        if not ok:
            skipped.append((os.path.relpath(p, src), why))
            continue
        run = next((r for r in run_dirs if p.startswith(r + os.sep)), None)
        if run:
            dst = os.path.join(RES, "petalface", "run_metrics", os.path.basename(run), os.path.relpath(p, run))
        elif a.nb in ("PF02", "molab"):
            continue  # file ngoài thư mục run của PF02/molab: không cần
        else:
            rel = os.path.relpath(p, src)
            rel = re.sub(r"^(kaggle/working/|working/|runs/)", "", rel)
            dst = os.path.join(base, rel)
        copy(p, dst, a.dry_run)
        copied.append(os.path.relpath(dst, ROOT))

    print(f"Chép {len(copied)} file" + (" (dry-run, chưa chép gì)" if a.dry_run else "") + ":")
    for c in copied:
        print("  +", c)
    if skipped:
        print(f"Bỏ {len(skipped)} file (10 file đầu):")
        for s, why in skipped[:10]:
            print(f"  - {s}  [{why}]")
    if copied and not a.dry_run:
        idx = os.path.join(RES, "INDEX.csv")
        new = not os.path.exists(idx)
        with open(idx, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["imported_at", "notebook", "who", "source", "n_files", "runs"])
            w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), a.nb, a.who,
                        os.path.basename(os.path.abspath(a.src)), len(copied),
                        " ".join(os.path.basename(r) for r in run_dirs)])
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
