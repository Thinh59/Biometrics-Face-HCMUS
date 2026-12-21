"""
Copy a data folder from the read-only Kaggle input mount to local disk with many threads.

Reading ~161k small TinyFace images straight from /kaggle/input is slow on a freshly created
dataset (each file is fetched on first access, ~0.35 s per image with 4 dataloader workers, so one
TinyFace evaluation takes ~4 h). Copying once in parallel and reading from local disk avoids that.

    python tools/fast_copy.py --src /kaggle/input/.../data --dst /kaggle/working/data_local --threads 64

Files that already exist at the destination with the same size are skipped, so it can be re-run.

Images under --placeholder (default tinyface/Testing_Set) are created as EMPTY files: the eval code
(validation_lq/tinyface_helper.py, tools/bio_metrics.py) only lists their file names and reads the
pixels from tinyface_aligned_112, so copying them would only double the copy time (~161k files).
"""
import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--placeholder", nargs="*", default=["tinyface/Testing_Set"],
                    help="sub-folders whose images are created empty (only their names are used)")
    a = ap.parse_args()

    t0 = time.time()
    jobs = []
    n_empty = 0
    for d, _, files in os.walk(a.src):
        rel = os.path.relpath(d, a.src).replace(os.sep, "/")
        out = os.path.join(a.dst, rel)
        os.makedirs(out, exist_ok=True)
        empty = any(rel == p or rel.startswith(p + "/") for p in a.placeholder)
        for f in files:
            if empty and f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                t = os.path.join(out, f)
                if not os.path.exists(t):
                    open(t, "wb").close()
                n_empty += 1
            else:
                jobs.append((os.path.join(d, f), os.path.join(out, f)))
    print(f"{len(jobs)} files to copy, {n_empty} name-only placeholders, listed in {time.time() - t0:.0f} s", flush=True)

    def copy(job):
        s, t = job
        if os.path.exists(t) and os.path.getsize(t) == os.path.getsize(s):
            return 0
        shutil.copyfile(s, t)
        return 1

    done = copied = 0
    with ThreadPoolExecutor(a.threads) as ex:
        for r in ex.map(copy, jobs, chunksize=64):
            done += 1
            copied += r
            if done % 20000 == 0:
                print(f"  {done}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"copied {copied}, skipped {done - copied}, total {time.time() - t0:.0f} s -> {a.dst}", flush=True)
    if done != len(jobs):
        sys.exit("copy incomplete")


if __name__ == "__main__":
    main()
