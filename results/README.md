# Kết quả thực nghiệm (chỉ số liệu và biểu đồ)

Thư mục này chứa kết quả **đã chạy xong** của các notebook, dùng để viết báo cáo đồ án. Không chứa ảnh khuôn mặt, đặc trưng, file điểm lớn hay trọng số mô hình.

## Cách đưa kết quả vào

1. Trên Kaggle: mở version đã chạy xong → tab *Output* → *Download All* (được file `.zip`). molab: tải file zip notebook xuất ra.
2. Trên máy (đã `git pull`):

   ```bash
   python tools/import_results.py ~/Downloads/<file>.zip --nb PF02 --who "Tên"
   git add results && git commit -m "results: PF02 T1-PETAL-COS, T1-PETAL-ARC" && git push
   ```

   Thêm `--dry-run` để xem trước sẽ chép những file nào.

## Cấu trúc

| Thư mục | Notebook | Nội dung chính |
|---|---|---|
| `scorenorm/SN01/` | SN01 | `SN01_table3.csv`, `SN01_table4.xlsx` |
| `scorenorm/SN02/` | SN02 | `SN02_balanced.csv`, `SN02_fsn.csv` |
| `scorenorm/SN03/` | SN03 | `fig2_rfw.png`, `fig3_vgg2_race.png`, `fig4_delta.png`, `SN03_delta.csv` |
| `scorenorm/SN04/` | SN04 | `SN04_improvements.csv` |
| `scorenorm/SN05/` | SN05 | `SN05_summary.csv`, `SN05_groups.csv`, `SN05_dev_test.csv`, `SN05_det_*.png` |
| `petalface/PF00/` | PF00 | `tinyface_stats.json`, `iqa_threshold.json` |
| `petalface/PF01/` | PF01 | kết quả C5, C2 |
| `petalface/run_metrics/<RUN>[-s<seed>]/` | PF01, PF02, molab | `metrics.json`, `bio_metrics.json`, `config.json`, `figures/*.png`, log |
| `petalface/PF03/` | PF03 | `results_petalface.xlsx` (sheet theo bảng + `SEEDS`), `bio_summary.csv`, `P3_quality_score_norm.csv`, phân tích α |
| `petalface/PF04/` | PF04 | `demo_cases.json` (hình demo có mặt người: **không** đưa lên) |
| `petalface/PF05/` | PF05 | `survface_summary.csv`, `survface_roc_det.png` |

`INDEX.csv` ghi lại mỗi lần nhập: notebook, người chạy, file nguồn, các run.
