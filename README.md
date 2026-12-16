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
| `scorenorm/sn_extras/` | Nhóm viết: vá lỗi repo gốc, chế độ chạy nhanh, FSN, protocol cân bằng, cải tiến I1–I3 |
| `petalface/PETALface/` | Mã gốc của tác giả (giữ nguyên `LICENSE`); nhóm chỉ sửa qua `tools/patch_petalface.py`, các dòng sửa có nhãn `[patched-for-kaggle]` |
| `petalface/tools/` | Nhóm viết: tải dữ liệu, chuẩn bị TinyFace, ngưỡng IQA, runner thực nghiệm, gom kết quả, cải tiến P1–P3 |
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
└── petalface/
    ├── PETALface/             mã gốc (upstream)
    ├── tools/                 mã nhóm: download, prepare, IQA threshold, runner, collect, P1-P3
    └── notebooks/             PF00 dữ liệu → PF01 đánh giá checkpoint → PF02 train + eval → PF03 tổng hợp + P3
```

## 3. Cài đặt

- Python 3.10 hoặc 3.11.
- `pip install -r requirements.txt`
- Trên Kaggle/Colab, torch, torchvision, timm đã có sẵn; notebook chỉ cài thêm `pyiqa gdown huggingface_hub`.
- GPU RTX Pro 6000 (Blackwell) cần PyTorch ≥ 2.7 bản CUDA 12.8.
- Trước khi chạy PETALface, notebook tự gọi `python petalface/tools/patch_petalface.py` để vá repo gốc (bỏ phụ thuộc mxnet, sửa alias numpy, nạp pretrained cho Full-FT). Patch chạy lại nhiều lần không sao.

## 4. Tải và chuẩn bị dữ liệu

Kho này **không** chứa dữ liệu sinh trắc, đặc trưng hay trọng số mô hình. Mọi thứ được tải từ nguồn công khai:

| Bài | Dữ liệu | Nguồn | Lệnh / notebook |
|---|---|---|---|
| ScoreNorm | Protocol VGGFace2 / RFW + đặc trưng E1–E5 trích sẵn | Seafile UZH của tác giả | `scorenorm/notebooks/SN00_setup_download.ipynb` |
| PETALface | TinyFace (169.403 ảnh LR, 5.139 danh tính; tập train 2.570 danh tính / 7.804 ảnh) | Google Drive chính thức | `python petalface/tools/download_assets.py --data_root DATA --weights WEIGHTS` |
| PETALface | 6 tập HQ `.bin`: LFW, CFP-FP, CFP-FF, CPLFW, AgeDB-30, CALFW | Link trong README PETALface | như trên |
| PETALface | Checkpoint Swin-B WebFace4M/12M | https://huggingface.co/kartiknarayan/PETALface | như trên |

Sau đó: `python petalface/tools/prepare_tinyface.py` (align + chia train/gallery/probe) và `python petalface/tools/compute_iqa_threshold.py` (ngưỡng t = μ + σ). Notebook `PF00_setup_data.ipynb` chạy đủ chuỗi này và lưu `data/` thành Kaggle Dataset để các thành viên dùng chung.

**Máy không có Internet (Kaggle RTX Pro 6000):** tải kho này (zip) và dataset `petalface-data`, wheel `pyiqa` lên Kaggle Datasets rồi attach; notebook tự nhận mã ở `/kaggle/input/*/petalface/`.

## 5. Lệnh chạy

```bash
# ScoreNorm (CPU): mở lần lượt SN00 → SN04, hoặc gọi trực tiếp
cd scorenorm && python sn_extras/patch_scorenorm.py
python -m sn_extras.fast -s train test -m M1.1 M3 -e E3 -n race -d vgg2 -p short-demo -P PROTO -D EMB -o OUT

# PETALface (GPU): mỗi run ứng với 1 dòng bảng của bài báo (danh sách trong petalface/tools/experiments.py)
python petalface/tools/run_experiment.py --run T1-PETAL-ARC \
       --data_root DATA --weights WEIGHTS --out RUNS --ngpu 2
python petalface/tools/collect_results.py --runs RUNS        # bảng nhóm vs bài báo vs chênh lệch
```

Random seed: PETALface dùng `seed=19` như script gốc (`petalface/tools/experiments.py`); protocol cân bằng của ScoreNorm dùng 5 seed `0..4`.

## 6. Trạng thái hiện tại và việc còn lại

- [x] Gộp hai kho cũ (`FaceScoreNorm-hcmus`, `FacePetal-hcmus`) thành kho này, giữ lịch sử commit.
- [x] Vá mã gốc để chạy được trên Kaggle (Python 3.11, không mxnet).
- [ ] Chạy SN00 và PF00, chia sẻ dataset cho cả nhóm.
- [ ] Kiểm tra pipeline bằng checkpoint tác giả (PF01) trước khi huấn luyện.
- [ ] Tái lập Bảng 3, 4 (ScoreNorm) và Bảng 1, 3, 4, 5 (PETALface); chạy cải tiến.
- [ ] Bổ sung độ đo xác thực (EER, TAR@FAR, ROC/DET), CMC, nhiều seed, demo enrollment/verification.

## 7. Phân công thành viên

| Thành viên | Phụ trách chính |
|---|---|
| Phan Huỳnh Châu Thịnh | (cập nhật) |
| Nguyễn Trọng Hoà | (cập nhật) |
| Nguyễn Gia Bảo | (cập nhật) |
| Lại Nguyễn Hồng Thanh | (cập nhật) |
| Nguyễn Ngọc Như Quỳnh | (cập nhật) |
| Phạm Thuý Quy | (cập nhật) |

Mỗi thành viên commit bằng tài khoản GitHub của mình.
