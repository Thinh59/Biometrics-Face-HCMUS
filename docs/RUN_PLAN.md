# Kế hoạch chạy thực nghiệm – Nhóm 05

Cập nhật 16/12. Code và notebook trong repo đã đủ cho toàn bộ kế hoạch. Mọi thời gian ghi cho PETALface là **ước tính**: sau run đầu tiên trên mỗi loại GPU, người chạy sửa lại số trong file này.

## 1. Quy ước chung

- **Kaggle dataset** do nhóm tự tạo từ output notebook (*Save Version → Output → New Dataset*), để **private** và share cho 5 tài khoản còn lại. Tên cố định:

  | Dataset | Tạo bởi | Nội dung |
  |---|---|---|
  | `scorenorm-data` | SN00 | protocol + đặc trưng E1–E5 |
  | `scorenorm-sn01`, `scorenorm-sn02`, `scorenorm-sn04` | SN01/02/04 | `output/` (file điểm csv) |
  | `petalface-data` | PF00 | TinyFace đã chuẩn bị, 6 file `.bin`, `iqa_threshold.json` |
  | `petalface-data-adaface` | PF00b | **Bản dùng thật:** TinyFace đã căn chính thức (AdaFace, xin qua form), 6 file `.bin`, `iqa_threshold.json`. `petalface-data` (PF00) chỉ giữ để so sánh |
  | `petalface-offline` | PF90 | wheel, torch cu128, cache pyiqa, checkpoint HF, code – cho máy **không Internet** |
  | `petalface-runs-<tên>-<đợt>` | PF01/PF02/molab | `runs/<RUN>/…` (metrics, log, `lora_only.pt`, đặc trưng TinyFace) |
  | `survface-pairs` | PF05 (lần đầu) | QMUL-SurvFace đã chuẩn bị (**chỉ dùng cho nghiên cứu**, bắt buộc private) |

- **Code trên Kaggle:** Châu Thịnh tải repo (GitHub → Code → Download ZIP) và upload thành dataset `biometric-hcmus`; **mọi notebook đều add dataset này**, không cần GitHub token. Repo đổi code → Châu Thịnh tạo New Version của `biometric-hcmus`. (Tên `biometric-hcmus` xếp trước `petalface-offline` nên notebook dùng code mới nhất khi add cả hai.)
- **Ai tạo dataset gốc:** Châu Thịnh tạo `biometric-hcmus`, `petalface-data` (chạy PF00), `petalface-offline` (PF90); Gia Bảo tạo `scorenorm-data` (chạy SN00).
- **Sau mỗi run:** tạo dataset `petalface-runs-…`, rồi ghi một dòng vào Google Sheet của nhóm: run, người chạy, GPU, số giờ train/eval, Rank-1, lỗi gặp phải.
- **Thứ tự bắt buộc:** chưa qua **mốc kiểm tra** (mục 4, Giai đoạn 1) thì không train hàng loạt.
- **Đổi tài khoản giữa chừng:** checkpoint lưu theo GPU (`checkpoint_gpu_<rank>.pt`), nên run phải tiếp tục với **cùng số GPU**.

## 2. Notebook: chạy ở đâu, cần gì, bao lâu

| Notebook | Việc | Nền tảng | Internet | Attach | Ra dataset | Thời gian |
|---|---|---|---|---|---|---|
| SN00 | Tải protocol + đặc trưng | Kaggle CPU | Bật | – | `scorenorm-data` | 10–20 ph |
| SN01 | Bảng 3, 4 (M1–M5) | Kaggle CPU | Bật | `scorenorm-data` | `scorenorm-sn01` | ~3–4 h (đo trên laptop) |
| SN02 | Protocol cân bằng (5 seed) + FSN | Kaggle CPU | Bật | `scorenorm-data`, `scorenorm-sn01` | `scorenorm-sn02` | ~1 h |
| SN03 | Hình 2, 3, 4 | Kaggle CPU | Bật | `scorenorm-sn01` | – | ~10 ph |
| SN04 | Cải tiến I1–I3 | Kaggle CPU | Bật | `scorenorm-data` (+ `scorenorm-sn01` nếu có: thêm 1 dòng so sánh) | `scorenorm-sn04` | ~2 h |
| **SN05** | **C3:** EER, DET theo nhóm, ngưỡng chọn trên nửa dev (3 cách chia) | Kaggle CPU | Bật | `scorenorm-sn01`, `scorenorm-sn02` | – | 10–20 ph |
| PF00 | Tải + chuẩn bị TinyFace, `.bin`, ngưỡng IQA, smoke test 1 epoch | Kaggle **T4** | Bật | – | `petalface-data` | 30–60 ph |
| **PF00b** | Tải TinyFace đã căn chính thức của AdaFace (test + train), kiểm tra với protocol, ngưỡng IQA, smoke test | Kaggle **T4** | Bật | – | `petalface-data-adaface` (private) | ~30 ph |
| **PF90** | **C6:** gói offline | Kaggle **T4**, session mới | Bật | – | `petalface-offline` | 20–40 ph |
| PF01 | Đánh giá checkpoint có sẵn + **C5** (test tương đương) + **C2** | Kaggle T4 | Bật | `petalface-data-adaface` | `petalface-runs-quy-pf01` | lần 1 chỉ `T1-REL-ARC` (~40 ph, mốc); lần 2 đủ 6 run (~3–3,5 h), dataset tạo từ output lần 2 |
| PF02 | Train + eval theo `RUN_LIST` | T4×2 / RTX Pro 6000 | Bật, **hoặc tắt** nếu attach `petalface-offline` | `petalface-data-adaface` (+ `petalface-offline`) | `petalface-runs-<tên>-<đợt>` | LoRA/PETALface ~1,5–2 h/run, Full-FT ~2–2,5 h/run trên T4×2. RTX: chưa đo |
| `molab_PF_runner.py` (**dự phòng**, chỉ dùng khi hết quota Kaggle) | Như PF00 + PF02 + PF03 trong một notebook marimo | molab RTX Pro 6000 | Bật | – (tự tải) | file zip `runs/…` → tải lên Kaggle thành `petalface-runs-<tên>-molab` | lần đầu thêm ~30 ph chuẩn bị dữ liệu |
| PF03 | Gom kết quả, bảng so với paper, sheet SEEDS, ROC/DET/CMC, phân tích α, P3 | Kaggle T4 | Bật | `petalface-data-adaface` + **mọi** `petalface-runs-*` | `petalface-results` | ~1 h |
| **PF04** | **C4:** demo enroll → verify (genuine, impostor, ca sai, 1:N, làm mờ) | Kaggle T4 (hoặc CPU với `LIVE=False`) | Bật | `petalface-data-adaface`, runs có `T1-PETAL-ARC` và `T1-PRE-ARC` | – (lấy hình cho video) | ~10 ph |
| **PF05** | Cross-dataset QMUL-SurvFace (thay BRIAR/IJB-S) | Kaggle T4 | Bật (lần đầu) | `petalface-data-adaface`, các runs (+ `survface-pairs` từ lần 2) | `survface-pairs` (lần đầu) | ~30 ph chuẩn bị + 3–6 ph/model |

Giới hạn Kaggle: tối đa 12 h/session, khoảng 30 h GPU/tuần/tài khoản, `/kaggle/working` tối đa 20 GB. Nhóm có 6 tài khoản nên chạy song song được.

**Không attach cùng lúc `petalface-data` và `petalface-data-adaface`:** notebook lấy dataset tìm thấy đầu tiên; `run_experiment.py` từ chối bản resize.

**Máy Kaggle RTX Pro 6000 (Internet tắt):** attach `petalface-offline` + `petalface-data-adaface`. Cell `env_setup.setup` tự cài wheel, khôi phục cache pyiqa, link checkpoint và kiểm tra GPU có `sm_120` không. Nếu báo lỗi Python khác phiên bản: build lại PF90 trên image cùng phiên bản Python.

## 3. Danh sách run (`petalface/tools/experiments.py`)

| Ưu tiên | Run | Ghi chú |
|---|---|---|
| Kiểm tra | `T1-PRE-COS/ARC`, `T1-REL-COS/ARC`, `OURS-REL-ARC` (PF01, chỉ eval) | `T1-REL-ARC` là mốc kiểm tra. `OURS-REL-ARC` phải trùng `T1-REL-ARC` |
| 1 | `T1-FFT-COS/ARC`, `T1-LORA-COS/ARC`, `T1-PETAL-COS/ARC`, `T3-ATT-FEAT`, `IMP-P1a-UNIT`, `IMP-P1b-SIGMOID` | Bảng 1, 3 và cải tiến chính |
| 1 (seed) | `T1-PETAL-ARC@7`, `@42`; `T1-LORA-ARC@7`, `@42`; `IMP-P1b-SIGMOID-ARC@7`, `@42` | ≥ 3 seed (19 + 7 + 42) cho các dòng so sánh chính |
| 2 | `T1-PETAL-ARC12M`, `T3-ATT-MLP-FEAT`, `T3-ATT-MLP-PROJ-FEAT`, `T3-ATT-MLP-PROJ-RED-FEAT`, `T4-R2/R16/R64`, `T5-BRISQUE`, `IMP-P1c-CLIP`, `IMP-LR-4e-5`, `IMP-P1b-SIGMOID-ARC`, `OURS-PETAL-COS/ARC` | |
| 3 | `T4-R4/R32/R128`, `IMP-P2-MEDIAN`, `T1-PRE-COS12M`, `XD-BRIAR-COS4M/12M` | Làm nếu còn quota |

Tổng cộng khoảng 32 run train. Ước tính 55–65 giờ GPU T4×2, chia cho 6 tài khoản.

## 4. Ai chạy gì, khi nào

### Bước chuẩn bị (16–17/12): mỗi người đưa phần mã của mình lên repo

Bảng file của từng người: README mục 7. Mỗi người bỏ comment và commit từng file sau khi đọc hiểu, chạy `python tools/check_restore.py --who "<tên>"` để kiểm tra. Một notebook chỉ chạy được khi các file nó dùng đã được commit và Châu Thịnh đã cập nhật dataset `biometric-hcmus`; thứ tự theo các giai đoạn bên dưới.

**Sau mỗi lần chạy:** tải output về, chạy `python tools/import_results.py <file.zip> --nb <notebook> --who "<tên>"` rồi push thư mục `results/` (xem `results/README.md`).

### Giai đoạn 0 (18–19/12): dữ liệu và môi trường. Các giai đoạn sau đều cần phần này

| Người | Việc | Kiểm tra trước khi coi là xong |
|---|---|---|
| Châu Thịnh | Dataset `biometric-hcmus` (Download ZIP repo → upload) | add vào notebook, cell 1 in `code from offline dataset` |
| Gia Bảo | SN00 → `scorenorm-data`, share cả nhóm | có `protocol/` + `embedding/` |
| Châu Thịnh | PF00 → `petalface-data`, share | `tinyface_stats.json`: 2570 lớp / 7804 ảnh; smoke test 1 epoch chạy hết |
| Châu Thịnh | PF90 → `petalface-offline`; mở PF02 trên **Kaggle RTX** (Internet tắt) chạy `T1-PETAL-COS` với `EXTRA="--epochs 1"`. **Mọi run PETALface (trừ `T4-R*`) chạy trên Kaggle RTX offline**, nên bước này phải xong trước 21/12. code lấy từ `biometric-hcmus` nên không cần build lại PF90 khi code đổi | `env_setup` không cảnh báo sm_120. **Ghi thời gian/epoch thật** của RTX vào mục 2 |
| Gia Bảo | Chạy `python petalface/ours/test_equivalence.py` trên máy mình (CPU, 1 phút); đọc `petal_ours.py` để viết phần đối chiếu | in ra `OK: … numerically equivalent` |

### Giai đoạn 1 (19–21/12): mốc kiểm tra

| Người | Việc |
|---|---|
| Thuý Quy | PF01: 5 run kiểm tra + C5 + C2. **Mốc:** `T1-REL-ARC` Rank-1 ≈ 75,72 ± 1. Dữ liệu: `petalface-data-adaface` (bản resize cũ cho Rank-1 ~40). Nếu vẫn lệch: kiểm tra ngưỡng IQA. Báo cả nhóm trước khi chạy giai đoạn 2 |
| Trọng Hoà | SN01 (Kaggle CPU) |
| Như Quỳnh | SN03 sau khi có `scorenorm-sn01` |

### Giai đoạn 2 (22–31/12): run ưu tiên 1, song song viết báo cáo Seminar 2

| Người | Nền tảng | `RUN_LIST` / notebook |
|---|---|---|
| Châu Thịnh | Kaggle RTX offline | `T1-PETAL-COS`, `T1-PETAL-ARC`, `T1-FFT-COS`, `T1-FFT-ARC` |
| Như Quỳnh | Kaggle RTX offline | `T1-LORA-COS`, `T1-LORA-ARC`, `T3-ATT-FEAT` |
| Hồng Thanh | Kaggle RTX offline | `IMP-P1a-UNIT`, `IMP-P1b-SIGMOID` |
| Trọng Hoà | Kaggle CPU | SN02 |
| Gia Bảo | Kaggle CPU | SN04 |
| Như Quỳnh | Kaggle CPU | SN05 (sau SN01 + SN02) |

### Giai đoạn 3 (01–10/01): ưu tiên 2–3, nhiều seed, tổng hợp, demo

| Người | Nền tảng | Việc |
|---|---|---|
| Trọng Hoà | Kaggle RTX offline | `T1-PETAL-ARC@7`, `T1-PETAL-ARC@42`, `T1-LORA-ARC@7`, `T1-LORA-ARC@42`, `T5-BRISQUE` |
| Châu Thịnh | Kaggle RTX offline | `T1-PETAL-ARC12M`, `IMP-P1b-SIGMOID-ARC@7`, `IMP-P1b-SIGMOID-ARC@42` |
| Thuý Quy | Kaggle T4×2 / RTX | `T4-R2`, `T4-R16`, `T4-R64` (+ `R4`, `R32`, `R128` nếu còn quota) |
| Như Quỳnh | Kaggle RTX offline | `T3-ATT-MLP-FEAT`, `T3-ATT-MLP-PROJ-FEAT`, `T3-ATT-MLP-PROJ-RED-FEAT` |
| Hồng Thanh | Kaggle RTX offline | `IMP-P1c-CLIP`, `IMP-P1b-SIGMOID-ARC`, `IMP-LR-4e-5`, `IMP-P2-MEDIAN`; sau đó **PF04** (demo cho video) |
| Gia Bảo | Kaggle RTX offline | `OURS-PETAL-COS`, `OURS-PETAL-ARC`; P3 trong PF03 (gửi Thuý Quy cấu hình) |
| Như Quỳnh | Kaggle T4 | **PF05** QMUL-SurvFace (sau khi có `T1-PETAL-*`, `T1-LORA-*`) |
| Thuý Quy | Kaggle T4 | **PF03** gom mọi kết quả (chạy lại mỗi khi có run mới) |

### 11–17/01: chốt kết quả, quay video ở đúng commit nộp bài, nộp đồ án

## 5. Nguồn dữ liệu

Notebook tự tải từ các nguồn này. Nhóm không lưu sẵn bản sao nào ngoài các Kaggle dataset private ở mục 1.

| Dataset | Dùng cho | Link | Giấy phép / điều kiện |
|---|---|---|---|
| Protocol + cohort VGGFace2/RFW | ScoreNorm | https://seafile.ifi.uzh.ch/f/c1623c5b26004f56b5ba/ | theo repo tác giả (MIT cho code); ảnh gốc không dùng |
| Đặc trưng E1–E5 | ScoreNorm | https://seafile.ifi.uzh.ch/d/46473c78a796425a8022/ | như trên |
| TinyFace | PETALface | https://drive.google.com/file/d/1xTZc7lNmWN33ECO2AKH6FycGdiqIK7W0 (trang: https://qmul-tinyface.github.io/) | nghiên cứu |
| LFW, CFP-FP, CFP-FF, CPLFW, AgeDB-30, CALFW (`.bin`) | PETALface | link trong `petalface/tools/download_assets.py` (theo README PETALface) | theo từng bộ: người viết mục dữ liệu kiểm tra trang gốc |
| Checkpoint Swin-B | PETALface | https://huggingface.co/kartiknarayan/PETALface | MIT |
| **QMUL-SurvFace** | thay BRIAR / IJB-S | https://qmul-survface.github.io/ (Google Drive id `13ch6BPaexlKt8gXB_I8aX7p1G3yPm2Bl`) | **chỉ dùng cho nghiên cứu**, bản quyền ảnh thuộc chủ sở hữu |

Không xin được trước 17/01: BRIAR (IARPA), IJB-S. IJB-B/C: NIST đã ngừng phát hành IJB-A/B/C từ 14/03/2023, không còn đường xin chính thức. Chỉ ghi vào phần hạn chế.
