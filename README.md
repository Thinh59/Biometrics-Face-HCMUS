# Nhóm 05 – Sinh trắc học: Nhận dạng khuôn mặt (Chương 3, Handbook of Biometrics)

Kho mã tái lập thực nghiệm cho Seminar 2 và Đồ án cuối kỳ. Một kho chứa cả hai bài báo; kho này thay cho thư mục `Source/` khi nộp đồ án.

## 1. Mô tả và trích dẫn bài báo gốc

| Thư mục | Bài báo | Mã gốc |
|---|---|---|
| [scorenorm/](scorenorm/) | Y. Linghu, T. de Freitas Pereira, C. Ecabert, S. Marcel, M. Günther, "Score Normalization for Demographic Fairness in Face Recognition," in *Proc. IEEE Int. Joint Conf. Biometrics (IJCB)*, 2024. arXiv:2407.14087 | https://github.com/AIML-IfI/score-norm-fairness (MIT) |
| [petalface/](petalface/) | K. Narayan, N. G. Nair, J. Xu, R. Chellappa, V. M. Patel, "PETALface: Parameter Efficient Transfer Learning for Low-resolution Face Recognition," in *Proc. IEEE/CVF Winter Conf. Applications of Computer Vision (WACV)*, 2025, pp. 804–814. arXiv:2412.07771 | https://github.com/Kartik-3004/PETALface (MIT) |

- **ScoreNorm**: chuẩn hóa điểm so khớp theo nhóm nhân khẩu học (Z/T-norm, M1–M5) để giảm chênh lệch FMR/FNMR giữa các nhóm, không huấn luyện lại mô hình. Chạy CPU trên đặc trưng tác giả trích sẵn.
- **PETALface**: hai nhánh LoRA (ảnh chất lượng cao / thấp) trộn theo điểm chất lượng ảnh (CNN-IQA), tinh chỉnh Swin-B cho ảnh khuôn mặt độ phân giải thấp (TinyFace). Chạy GPU.

### Phần kế thừa và phần nhóm tự viết

| Đường dẫn | Nguồn |
|---|---|
| `scorenorm/score-norm-fairness/` | Mã gốc của tác giả (giữ nguyên `License`) |
| `scorenorm/sn_extras/` | Nhóm viết: vá lỗi repo gốc, chế độ chạy nhanh, FSN, protocol cân bằng, cải tiến I1–I3, EER/DET theo nhóm với ngưỡng chọn trên nửa dev (`bio_plots.py`) |
| `petalface/PETALface/` | Mã gốc của tác giả (giữ nguyên `LICENSE`); nhóm chỉ sửa qua `tools/patch_petalface.py`, các dòng sửa có nhãn `[patched-for-kaggle]` |
| `petalface/tools/` | Nhóm viết: tải dữ liệu, chuẩn bị TinyFace, ngưỡng IQA, runner thực nghiệm (nhiều seed), gom kết quả, độ đo sinh trắc (`bio_metrics.py`), demo (`demo_verify.py`), đánh giá chéo QMUL-SurvFace, môi trường offline (`env_setup.py`), cải tiến P1–P3 |
| `petalface/ours/` | Nhóm tự cài đặt lại lõi PETALface (twin-LoRA trộn theo α, α từ IQA) + kiểm tra tương đương số với mã gốc |
| `*/notebooks/` | Nhóm viết: notebook chạy trên Kaggle / Colab / molab |

## 2. Cấu trúc thư mục

```
.
├── README.md
├── requirements.txt
├── scorenorm/
│   ├── score-norm-fairness/   mã gốc (upstream)
│   ├── sn_extras/             mã nhóm: patch, metrics, FSN, balanced, I1-I3
│   └── notebooks/             SN00 tải dữ liệu → SN01 Bảng 3, 4 → SN02 balanced + FSN → SN03 hình → SN04 cải tiến
│                              → SN05 EER / DET theo nhóm, ngưỡng chọn trên tập riêng
├── petalface/
│   ├── PETALface/             mã gốc (upstream)
│   ├── ours/                  mã nhóm tự cài đặt lõi PETALface + test_equivalence.py
│   ├── tools/                 mã nhóm: download, prepare, IQA threshold, runner, collect, bio_metrics,
│   │                          demo, SurvFace, env_setup (offline), P1-P3
│   └── notebooks/             PF00 dữ liệu → PF01 đánh giá checkpoint → PF02 train + eval → PF03 tổng hợp + P3
│                              → PF04 demo → PF05 QMUL-SurvFace (Kaggle)
│   ├── colab/                 PF02_colab.ipynb: PF02 trên Google Colab
│   ├── molab/                 PF02_molab.py: PF02 trên molab, một file
├── tools/                     import_results.py (đưa kết quả Kaggle/molab vào results/), check_restore.py
├── results/                   kết quả đã chạy: chỉ số liệu + biểu đồ (xem results/README.md)
└── docs/RUN_PLAN.md           ai chạy notebook nào, ở đâu, attach gì, bao lâu
```

## 3. Cài đặt

- Python 3.10 hoặc 3.11.
- `pip install -r requirements.txt`
- Trên Kaggle/Colab, torch, torchvision, timm đã có sẵn. Notebook gọi `petalface/tools/env_setup.py`: cài `pyiqa gdown huggingface_hub` (online).
- GPU RTX Pro 6000 (Blackwell, sm_120) cần PyTorch ≥ 2.7 bản CUDA 12.8; `env_setup` tự kiểm tra và cài bản cu128 nếu cần.
- Trước khi chạy PETALface, notebook tự gọi `python petalface/tools/patch_petalface.py` để vá repo gốc (bỏ phụ thuộc mxnet, sửa alias numpy, nạp pretrained cho Full-FT). Patch chạy lại nhiều lần không sao.

## 4. Tải và chuẩn bị dữ liệu

Kho này **không** chứa dữ liệu sinh trắc, đặc trưng hay trọng số mô hình. Dữ liệu được tải từ nguồn công khai, riêng bản TinyFace đã căn chỉnh phải xin qua biểu mẫu của AdaFace. Link nhận được đặt vào biến môi trường (hoặc Kaggle Secret) `ADAFACE_FILE_ID`, không ghi vào code:

| Bài | Dữ liệu | Nguồn | Giấy phép / điều kiện | Lệnh / notebook |
|---|---|---|---|---|
| ScoreNorm | Protocol VGGFace2 / RFW + cohort BUPT | https://seafile.ifi.uzh.ch/f/c1623c5b26004f56b5ba/ | theo repo tác giả | `SN00_setup_download.ipynb` |
| ScoreNorm | Đặc trưng E1–E5 trích sẵn | https://seafile.ifi.uzh.ch/d/46473c78a796425a8022/ | theo repo tác giả | như trên |
| PETALface | TinyFace (169.403 ảnh LR, 5.139 danh tính; train 2.570 danh tính / 7.804 ảnh) | https://qmul-tinyface.github.io/ (Google Drive `1xTZc7lNmWN33ECO2AKH6FycGdiqIK7W0`) | nghiên cứu | `tools/download_assets.py`, `PF00` |
| PETALface | TinyFace đã căn chỉnh sẵn của AdaFace | xin qua biểu mẫu của tác giả AdaFace: https://forms.gle/Mz1LNrQwn1Bwjvo86 | chỉ dùng cho nghiên cứu, không chia sẻ lại | `PF00b`, `tools/prepare_data_adaface.py` |
| PETALface | 6 tập HQ `.bin`: LFW, CFP-FP, CFP-FF, CPLFW, AgeDB-30, CALFW | Google Drive, link trong README PETALface (`tools/download_assets.py`) | theo từng bộ | như trên |
| PETALface | Checkpoint Swin-B WebFace4M/12M, bản fine-tune TinyFace và BRIAR | https://huggingface.co/kartiknarayan/PETALface | MIT | như trên |
| **Thay thế** | **QMUL-SurvFace**: 463.507 ảnh / 15.573 danh tính, ảnh camera giám sát thật (~24×20 px), giao thức xác minh 1:1 | https://qmul-survface.github.io/ (Google Drive `13ch6BPaexlKt8gXB_I8aX7p1G3yPm2Bl`, 389 MB) | **chỉ dùng cho nghiên cứu**; dataset Kaggle phải private | `tools/prepare_survface.py`, `PF05` |

**Dữ liệu thay thế cho phần ảnh giám sát.** Bảng 2, 6 của PETALface dùng BRIAR (IARPA) và IJB-S (NIST). Hai bộ này không công khai và không xin kịp trước hạn nộp. Nhóm dùng **QMUL-SurvFace** (Z. Cheng, X. Zhu, S. Gong, "Surveillance Face Recognition Challenge," arXiv:1804.09691, 2018) làm đánh giá chéo bộ dữ liệu:
- báo cáo theo giao thức của SurvFace: TAR@FAR = 30%, 10%, 1%, 0,1%, AUC, cộng thêm EER;
- đo FMR/FNMR khi dùng lại ngưỡng đã chọn trên TinyFace;
- so sánh mô hình pretrained, mô hình fine-tune và các cải tiến của nhóm với 2 checkpoint tác giả fine-tune trên BRIAR (`XD-BRIAR-*`).

Kết quả này **không thay thế** số của Bảng 2, 6 và được ghi rõ là sai khác so với bài báo. IJB-B/C: NIST đã ngừng phát hành cả IJB-A/B/C từ 14/03/2023 (https://www.nist.gov/programs-projects/face-challenges), nên không xin được nữa. Cột IJB-B/C của Bảng 1 được nêu trong phần hạn chế.

Chuẩn bị: `python petalface/tools/prepare_tinyface.py` (align + chia train/gallery/probe) và `python petalface/tools/compute_iqa_threshold.py` (ngưỡng t = μ + σ). Notebook `PF00b_adaface_aligned.ipynb` chuẩn bị bản dùng thật (TinyFace căn sẵn của AdaFace) và lưu `data/` thành Kaggle Dataset để cả nhóm dùng chung.

**Chạy ở đâu:** Kaggle T4/CPU, riêng `petalface/colab/` chạy trên Google Colab, `petalface/molab/` chạy trên molab. Không dùng Kaggle RTX Pro 6000. Bảng đầy đủ: [petalface/notebooks/README.md](petalface/notebooks/README.md) và [docs/RUN_PLAN.md](docs/RUN_PLAN.md).

## 5. Lệnh chạy

```bash
# ScoreNorm (CPU): mở lần lượt SN00 → SN04, hoặc gọi trực tiếp
cd scorenorm && python sn_extras/patch_scorenorm.py
python -m sn_extras.fast -s train test -m M1.1 M3 -e E3 -n race -d vgg2 -p short-demo -P PROTO -D EMB -o OUT

# PETALface (GPU): mỗi run ứng với 1 dòng bảng của bài báo (danh sách trong petalface/tools/experiments.py)
python petalface/tools/run_experiment.py --run T1-PETAL-ARC \
       --data_root DATA --weights WEIGHTS --out RUNS --ngpu 2
python petalface/tools/run_experiment.py --run T1-PETAL-ARC --seed 7 ...   # lặp lại với seed khác -> runs/T1-PETAL-ARC-s7
python petalface/tools/collect_results.py --runs RUNS        # bảng nhóm vs bài báo vs chênh lệch + sheet SEEDS (mean ± std)
python petalface/tools/bio_metrics.py --runs RUNS --data_root DATA   # EER, TAR@FAR, FMR/FNMR tại ngưỡng chọn trên nửa dev, ROC/DET/CMC

# Kiểm tra cài đặt của nhóm (CPU, ~1 phút): cùng trọng số -> cùng embedding với mã gốc
python petalface/ours/test_equivalence.py
PETAL_IMPL=ours python petalface/tools/run_experiment.py --run OURS-PETAL-ARC ...   # train bằng mã của nhóm

# Demo enroll -> verify (genuine, impostor, ca sai, 1:N; ảnh làm mờ)
python petalface/tools/demo_verify.py --run_dir RUNS/T1-PETAL-ARC --compare_run RUNS/T1-PRE-ARC \
       --weights WEIGHTS --data_root DATA --out RUNS/demo

# Đánh giá chéo QMUL-SurvFace
python petalface/tools/prepare_survface.py --download --out DATA/survface
python petalface/tools/eval_pairs.py --pairs DATA/survface/pairs.csv --runs RUNS --weights WEIGHTS \
       --data_root DATA --run_names T1-PRE-ARC T1-PETAL-ARC XD-BRIAR-COS4M
```

**Ngưỡng quyết định** luôn được chọn trên một tập riêng, không trùng danh tính với tập báo cáo:
- TinyFace: danh tính nhãn chẵn là dev, nhãn lẻ là test.
- 6 tập HQ: fold 1–5 là dev, fold 6–10 là test.
- ScoreNorm (SN05): chủ thể chia đôi theo hash, chạy 3 cách chia.

**Random seed:**
- PETALface dùng `seed=19` như script gốc. Các dòng chính chạy thêm seed 7 và 42 (`--seed`).
- Protocol cân bằng của ScoreNorm dùng 5 seed `0..4`.

## 6. Trạng thái hiện tại và việc còn lại

- [x] Gộp hai kho cũ (`FaceScoreNorm-hcmus`, `FacePetal-hcmus`) thành kho này, giữ lịch sử commit.
- [x] Vá mã gốc để chạy được trên Kaggle (Python 3.11, không mxnet).
- [x] Độ đo xác thực (EER, TAR@FAR, ROC/DET, ngưỡng chọn trên tập riêng), CMC, nhiều seed (mean ± std), DET theo nhóm nhân khẩu học, demo enrollment/verification, tự cài đặt lõi PETALface, gói offline, đánh giá chéo QMUL-SurvFace. Đã kiểm tra trên CPU với dữ liệu giả lập, chưa chạy trên GPU.
- [ ] Chạy SN00 và PF00, chia sẻ dataset cho cả nhóm.
- [ ] Kiểm tra pipeline bằng checkpoint tác giả (PF01) trước khi huấn luyện.
- [ ] Tái lập Bảng 3, 4 (ScoreNorm) và Bảng 1, 3, 4, 5 (PETALface); chạy cải tiến; QMUL-SurvFace.

## 7. Phân công thành viên

| Thành viên | Mã nguồn phụ trách | Notebook | Run PETALface |
|---|---|---|---|
| Phan Huỳnh Châu Thịnh | `petalface/tools/`: `patch_petalface.py`, `mx_compat.py`, `experiments.py`, `run_experiment.py`, `env_setup.py`, `prepare_data_adaface.py` | PF02, PF90, `petalface/molab/`, `petalface/colab/` | `T1-PETAL-*`, `T1-FFT-*`, `T1-PETAL-ARC12M`, seed `IMP-P1b-SIGMOID-ARC` (molab, Colab dự phòng) |
| Nguyễn Trọng Hoà | `scorenorm/sn_extras/`: `metrics.py`, `fast.py`, `paper_numbers.py`, `patch_scorenorm.py` | SN01, SN02 | `T5-BRISQUE`, seed `T1-PETAL-ARC`, `T1-LORA-ARC` |
| Nguyễn Gia Bảo | `scorenorm/sn_extras/core.py`, `petalface/tools/quality_score_norm.py`, `petalface/ours/` | SN04 (+ phần P3 trong PF03) | `OURS-PETAL-COS/ARC` (Kaggle T4×2) |
| Lại Nguyễn Hồng Thanh | `petalface/tools/`: `petal_ext.py`, `infer_lib.py`, `demo_verify.py` | PF04 | `IMP-*` (Kaggle T4×2) |
| Nguyễn Ngọc Như Quỳnh | `scorenorm/sn_extras/bio_plots.py`, `petalface/tools/`: `prepare_survface.py`, `eval_pairs.py` | SN00, SN03, SN05, PF05 | `T1-LORA-*`, `T3-*` (Kaggle T4×2) |
| Phạm Thuý Quy | `petalface/tools/`: `prepare_tinyface.py`, `compute_iqa_threshold.py`, `download_assets.py`, `bio_metrics.py`, `collect_results.py` | PF00, PF01, PF03 | `T4-R*` |

Chi tiết theo giai đoạn: [docs/RUN_PLAN.md](docs/RUN_PLAN.md). Mỗi thành viên commit bằng tài khoản GitHub của mình.
