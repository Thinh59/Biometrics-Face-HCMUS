"""
Kiểm tra các file đã được bỏ comment đúng như bản gốc chưa.

Mỗi thành viên bỏ comment các file của mình (xem docs/restore_check.json, khóa "owner"),
rồi chạy lệnh này TRƯỚC KHI commit:

    python tools/check_restore.py --who "Thuý Quy"     # chỉ file của mình
    python tools/check_restore.py                       # toàn bộ repo (trưởng nhóm chạy)

File docs/restore_check.json chỉ chứa mã băm của từng dòng bản gốc (không chứa code).
So sánh bỏ qua khoảng trắng cuối dòng và kiểu xuống dòng (CRLF/LF), nên editor tự xóa
khoảng trắng cuối dòng vẫn được tính là đúng. Notebook chỉ so phần code cell, không so
markdown, output hay metadata.

Thoát với mã 1 nếu còn file chưa khớp.
"""
import argparse
import hashlib
import json
import os
import sys
import unicodedata

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REF = os.path.join(ROOT, "docs", "restore_check.json")


def line_hash(s):
    return hashlib.sha1(s.rstrip().encode("utf-8")).hexdigest()[:12]


def norm_lines(text):
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def file_units(path, kind):
    """py -> [lines]; ipynb -> [[lines of code cell 1], [cell 2], ...]."""
    if kind == "ipynb":
        nb = json.load(open(path, encoding="utf-8"))
        cells = []
        for c in nb.get("cells", []):
            if c.get("cell_type") == "code":
                src = c.get("source", "")
                src = "".join(src) if isinstance(src, list) else src
                cells.append(norm_lines(src))
        return cells
    return [norm_lines(open(path, encoding="utf-8").read())]


def commented_ratio(lines):
    body = [l for l in lines if l.strip()]
    if not body:
        return 0.0
    return sum(l.startswith("# ") or l.strip() == "#" for l in body) / len(body)


def check(path, ref):
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        return "THIẾU FILE", []
    try:
        units = file_units(full, ref["kind"])
    except Exception as e:  # notebook JSON hỏng
        return f"KHÔNG ĐỌC ĐƯỢC ({e.__class__.__name__})", []
    want = ref["units"]
    if len(units) != len(want):
        return f"LỆCH SỐ CODE CELL ({len(units)} so với {len(want)})", []
    problems = []
    for ui, (got, exp) in enumerate(zip(units, want)):
        got_h = [line_hash(l) for l in got]
        if got_h == exp:
            continue
        bad = [i + 1 for i in range(max(len(got_h), len(exp)))
               if i >= len(got_h) or i >= len(exp) or got_h[i] != exp[i]]
        where = f"cell {ui + 1}" if ref["kind"] == "ipynb" else "file"
        hint = "còn comment" if commented_ratio(got) > 0.9 else f"{len(got)} dòng, bản gốc {len(exp)} dòng"
        problems.append(f"{where}: {hint}; dòng lệch đầu tiên: {bad[:6]}")
    if not problems:
        return "OK", []
    status = "CÒN COMMENT" if all("còn comment" in p for p in problems) else "LỆCH"
    return status, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--who", default="", help="một phần tên thành viên, ví dụ 'Quy' hoặc 'Như Quỳnh'")
    a = ap.parse_args()
    ref = json.load(open(REF, encoding="utf-8"))
    who = unicodedata.normalize("NFC", a.who).lower()
    rows = [(p, r) for p, r in sorted(ref["files"].items(), key=lambda kv: (kv[1]["owner"], kv[0]))
            if who in unicodedata.normalize("NFC", r["owner"]).lower()]
    if not rows:
        sys.exit(f"Không có file nào của '{a.who}'. Tên trong danh sách: "
                 + ", ".join(sorted({r['owner'] for r in ref['files'].values()})))
    n_bad = 0
    owner = None
    for path, r in rows:
        if r["owner"] != owner:
            owner = r["owner"]
            print(f"\n== {owner}")
        status, problems = check(path, r)
        n_bad += status != "OK"
        print(f"  [{status:^11}] {path}")
        for p in problems[:5]:
            print(f"                {p}")
    print(f"\n{len(rows) - n_bad}/{len(rows)} file khớp bản gốc.")
    if n_bad:
        print("Sửa: mở file, chọn toàn bộ (từng code cell với notebook), bấm Cmd+/ (macOS) hoặc Ctrl+/ "
              "(Windows/Linux). Làm hỏng thì chạy `git checkout -- <file>` rồi làm lại.")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
