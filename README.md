# Data-driven analysis and AI prediction for CAR-T cell therapy

Mã nguồn của đồ án *Đồ án cơ sở trong Khoa học dữ liệu* (AS3183, Trường Đại học Bách khoa – ĐHQG-HCM, học kỳ 261).

Đồ án dùng dữ liệu 16 bệnh nhân điều trị CAR-T tại Vinmec để thực hiện các bài toán sau:

- dự đoán hội chứng giải phóng cytokine (CRS) bằng Logistic Regression, Decision Tree, Random Forest và XGBoost;
- giải thích các mô hình đó bằng SHAP;
- dự báo động học CAR-T và tế bào B sau D30 bằng mô hình theo ý tưởng SCOPE;
- dự đoán đáp ứng tại D90 từ diễn biến đến D60 (SCOPE-Response).

Cùng quy trình được chạy lại trên bộ dữ liệu công khai của Good và cộng sự (68 bệnh nhân LBCL điều trị axi-cel, Stanford Digital Repository) để kiểm chứng, kèm khoảng tin cậy bootstrap, kiểm định hoán vị có huấn luyện lại, đường cong học và phép thử học một nhóm kiểm tra nhóm kia.

## Dữ liệu

Đồ án dùng hai bộ dữ liệu cho hai mục đích khác nhau. Repo này **không chứa bộ nào trong hai bộ đó**, cũng không chứa kết quả theo từng bệnh nhân; chỉ có mã nguồn.

### Bộ Vinmec — dữ liệu chính của đồ án

16 bệnh nhân ALL và NHL điều trị CAR-T tại Vinmec, có thông tin nền trước truyền và chuỗi đo CAR-T cùng tế bào B từ D0 đến D180. Đây là bộ dữ liệu mà cả ba bài toán của đồ án được xây dựng trên đó.

Dữ liệu thuộc Vinmec và **không được công khai**. Không có file này thì không chạy được `notebooks/` và các script Vinmec trong `analysis/`. Nếu có, đặt file Excel gốc vào `data/raw/`.

### Bộ Stanford — dùng để kiểm chứng

68 bệnh nhân u lympho tế bào B lớn điều trị axicabtagene ciloleucel, chia sẵn thành hai nhóm theo thời gian điều trị (discovery 32 người, validation 36 người). Bộ này **công khai**, tải tại https://purl.stanford.edu/qb215vz6111, kèm bài báo của Good và cộng sự.

Mục đích của bộ này không phải để có kết quả tốt hơn, mà để trả lời một câu hỏi mà 16 bệnh nhân không trả lời được: chạy đúng quy trình ấy trên cỡ mẫu lớn hơn gấp bốn lần thì kết luận nào còn đứng vững. Vì hai nhóm được thu ở hai giai đoạn khác nhau, bộ này còn cho phép huấn luyện trọn vẹn trên một nhóm rồi mở nhóm kia đúng một lần, phép thử mà dữ liệu Vinmec không làm được.

Hai bộ khác nhau về bệnh, về sản phẩm CAR-T và về lịch đo, nên chỉ **đối chiếu** với nhau chứ không gộp chung. Bộ Stanford cũng không theo dõi tế bào B, nên bài dự báo nồng độ ở đó chỉ dự báo CAR-T.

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
analysis/
  vinmec_data.py                     dựng bộ biến và chuỗi đo Vinmec từ file Excel gốc
  run_vinmec_nested.py               bài 1: CRS, nested CV, kèm SHAP của Random Forest
  run_vinmec_nested23.py             bài 2 và bài 3: dự báo nồng độ và dự đoán đáp ứng
  run_vinmec_scope_resp.py           SCOPE làm bộ phân loại cho bài 3
  c6_bosung.py                       SCOPE-CRS, Shapley chính xác, MAE trên đơn vị gốc
  c6_hinh.py                         toàn bộ hình của chương kết quả Vinmec
  c5_vidu.py                         in ra số liệu từng bước của một fold để đối chiếu
  common.py                          mô hình, lưới siêu tham số, nhãn cho bộ Stanford
  run_crosscohort.py                 học một nhóm, kiểm tra nhóm kia (phân loại)
  run_cross_forecast.py              học một nhóm, kiểm tra nhóm kia (dự báo nồng độ)
  run_scope_cross.py                 SCOPE ở phép thử chéo nhóm
  run_shap.py                        SHAP cho bộ Stanford
  fix_ci.py, fix_ci_prior.py         tính lại khoảng tin cậy bootstrap theo bệnh nhân
  style.py                           màu, nét và nhãn dùng chung cho hình
```

Thư mục `analysis/` là phần chạy lại và mở rộng sau khi có thêm bộ dữ liệu Stanford, viết dưới dạng script thay vì notebook. Đường dẫn trong các script là đường dẫn tương đối: dữ liệu gốc đặt ở `data/raw/`, kết quả ghi vào `results/`, hình ghi vào `figures/`.

Chưa đưa lên repo phần sinh kết quả nested CV, kiểm định hoán vị và đường cong học của bộ Stanford; các bảng trong báo cáo lấy từ kết quả đã lưu của những lần chạy đó.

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
- Vinmec: vòng ngoài stratified 3-fold, vòng trong 2-fold. Stanford: 5-fold và 3-fold. Cả hai lặp 10 lần.
- Chọn cấu hình bằng Brier có trọng số lớp. Ngưỡng phân loại 0,5.
- Chỉ số tính trên toàn bộ dự đoán ngoài mẫu gộp lại (Vinmec: 16 bệnh nhân × 10 lần lặp).
- Khoảng tin cậy 95% của ROC-AUC: bootstrap 2000 lần, rút lại danh sách bệnh nhân có hoàn lại và giữ nguyên tỷ lệ hai lớp; mỗi bệnh nhân được rút mang theo toàn bộ dự đoán của mình qua 10 lần lặp.

Notebook 03 và 04 cho kết quả trùng khớp giữa các lần chạy. Notebook 05 và 06 dùng PyTorch, nên từng dự báo có thể lệch nhỏ giữa các máy do làm tròn số thực. Với notebook 05, độ lệch giữa Windows và Linux là vài phần trăm ở từng dự báo, còn các chỉ số tổng hợp và kết luận không đổi.

## Tài liệu tham khảo chính

1. Nguyen, L. T. et al. *Outcomes of point-of-care manufactured CAR T cell therapy for B cell acute lymphoblastic leukemia and non-Hodgkin lymphoma in Vietnam*. Molecular Therapy – Oncology 34, 201156 (2026). https://doi.org/10.1016/j.omton.2026.201156. Đây là bài báo công bố kết quả điều trị của nhóm 16 bệnh nhân CAR-T tại Vinmec, nguồn dữ liệu của đồ án.
2. Hussain, Z. et al. *Joint AI-driven event prediction and longitudinal modeling in newly diagnosed and relapsed multiple myeloma*. npj Digital Medicine 7, 200 (2024). https://doi.org/10.1038/s41746-024-01189-3. Mã nguồn SCOPE gốc: https://github.com/clinicalml/SCOPE
3. Good, Z. et al. *Post-infusion CAR T_Reg cells identify patients resistant to CD19-CAR therapy*. Nature Medicine 28, 1860–1871 (2022). https://doi.org/10.1038/s41591-022-01960-7. Bộ dữ liệu công khai dùng để kiểm chứng: https://purl.stanford.edu/qb215vz6111
