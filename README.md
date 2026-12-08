# Data-driven analysis and AI prediction for CAR-T cell therapy

Mã nguồn của đồ án *Đồ án cơ sở trong Khoa học dữ liệu* (AS3183, Trường Đại học Bách khoa – ĐHQG-HCM, học kỳ 261).

Đồ án dùng dữ liệu 16 bệnh nhân điều trị CAR-T tại Vinmec để thực hiện các bài toán sau:

- dự đoán hội chứng giải phóng cytokine (CRS) bằng Logistic Regression, Decision Tree, Random Forest và XGBoost;
- giải thích các mô hình đó bằng SHAP;
- dự báo động học CAR-T và tế bào B sau D30 bằng mô hình theo ý tưởng SCOPE;
- dự đoán đáp ứng tại D90 từ diễn biến đến D60 (SCOPE-Response).

## Dữ liệu

Dữ liệu bệnh nhân thuộc Vinmec và **không được công khai**. Repo này chỉ chứa mã nguồn, không có dữ liệu và không có kết quả theo từng bệnh nhân. Các notebook chỉ chạy được khi có file dữ liệu gốc.

## Cấu trúc

```
notebooks/
  01_data_cleaning.ipynb             gộp 4 sheet Excel, làm sạch, chuyển sang dạng dài
  02_exploratory_data_analysis.ipynb phân tích khám phá
  03_crs_prediction.ipynb            4 mô hình phân loại CRS, nested CV
  04_shap_explanation.ipynb          giải thích mô hình bằng SHAP
  05_scope.ipynb                     SCOPE: dự báo CAR-T, tế bào B sau D30 và dự đoán CRS
  06_scope_response.ipynb            SCOPE-Response: dự đoán đáp ứng tại D90
scripts/
  figstyle.py                        kiểu chữ chung cho hình (Latin Modern Roman)
  plot_confusion_normalized.py       ma trận nhầm lẫn theo tỷ lệ hàng
  plot_f1_bars.py                    biểu đồ cột F1 CRS và Macro F1
```

## Cách chạy

1. Cài môi trường: `pip install -r requirements.txt`. Đã chạy với Python 3.13.
2. Đặt file Excel gốc vào `data/raw/`. Thư mục gốc của dự án được nhận ra nhờ có thư mục `data/raw`.
3. Notebook 01 cần mã bệnh viện của một bệnh nhân để thống nhất mã giữa các sheet. Mã này không công khai, cần đặt trong biến môi trường trước khi chạy: `export CART_BN03_PID=<mã>`.
4. Chạy các notebook theo thứ tự 01 → 06. Mỗi notebook đọc kết quả của notebook trước.

| Notebook | Kết quả ghi ra |
|---|---|
| 01 | `data/processed/cart_cleaned_Nguyễn Quốc Hưng_2411370.csv`, `data/processed/events_source.csv` |
| 02 | `results/02_eda/` |
| 03 | `results/03_crs/` |
| 04 | `results/04_shap/` |
| 05 | `results/05_scope/` |
| 06 | `results/06_scope_response/` |

5. Vẽ lại ma trận nhầm lẫn và biểu đồ F1 từ các bảng đã lưu (không chạy lại mô hình):

```
python scripts/plot_confusion_normalized.py
python scripts/plot_f1_bars.py
```

## Cấu hình đánh giá

- Nested cross-validation theo bệnh nhân.
- Vòng ngoài: stratified 3-fold, lặp 10 lần. Vòng trong: stratified 2-fold.
- Chọn cấu hình bằng Brier có trọng số lớp. Ngưỡng phân loại 0,5.
- Chỉ số được tính trên 160 dự đoán ngoài mẫu gộp lại (16 bệnh nhân × 10 lần lặp).

Notebook 03 và 04 cho kết quả trùng khớp giữa các lần chạy. Notebook 05 và 06 dùng PyTorch, nên từng dự báo có thể lệch nhỏ giữa các máy do làm tròn số thực. Với notebook 05, độ lệch giữa Windows và Linux là vài phần trăm ở từng dự báo, còn các chỉ số tổng hợp và kết luận không đổi.

## Tài liệu tham khảo chính

1. Nguyen, L. T. et al. *Outcomes of point-of-care manufactured CAR T cell therapy for B cell acute lymphoblastic leukemia and non-Hodgkin lymphoma in Vietnam*. Molecular Therapy – Oncology 34, 201156 (2026). https://doi.org/10.1016/j.omton.2026.201156. Đây là bài báo công bố kết quả điều trị của nhóm 16 bệnh nhân CAR-T tại Vinmec, nguồn dữ liệu của đồ án.
2. Hussain, Z. et al. *Joint AI-driven event prediction and longitudinal modeling in newly diagnosed and relapsed multiple myeloma*. npj Digital Medicine 7, 200 (2024). https://doi.org/10.1038/s41746-024-01189-3. Mã nguồn SCOPE gốc: https://github.com/clinicalml/SCOPE
