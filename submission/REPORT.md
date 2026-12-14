# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603379
- **Họ và tên:** Hoàng Ngọc Minh Trí
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa trên tập kiểm định sẽ **tăng ảo** (dự đoán cao hơn bản chia theo cảnh khoảng +15 đến +30 điểm %, tức `optimism_gap` dương). Các khung liền kề của cùng một cảnh gần như giống nhau, nhất là các kênh bối cảnh tĩnh của đoạn video, nên khi một phần khung của cảnh nằm ở train thì model đã "thuộc" cảnh đó và các khung val còn lại được đoán đúng nhờ ghi nhớ cảnh chứ không nhờ khả năng tổng quát hoá. Vì đêm mưa có ít cảnh và ít mẫu nhất nên ảnh hưởng lớn nhất ở nhóm này, còn `day_clear` vốn đã cao nên gần như không đổi. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Lợi ích bị bào mòn, thậm chí có thể phản tác dụng. Khoảng 30 % mẫu sinh bị lỗi nhãn (thiếu vật, lệch hộp, vật ma), cộng với mẫu trùng lặp và mẫu rò rỉ từ tập kiểm định. Dự đoán Recall đêm mưa chỉ tăng vừa phải (hoặc tăng không ổn định, thấp hơn rõ so với bản đã lọc) vì nhãn sai kéo ranh giới quyết định lệch, còn Recall và F1 ban ngày sẽ giảm nhẹ đến vừa (khoảng 1 đến 5 điểm %) do nhiều nhãn dương giả làm tăng báo động giả. Điểm kiểm định còn bị thổi phồng bởi các mẫu rò rỉ. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | **Không.** Nhân bản chỉ lặp lại cùng 24 điểm dữ liệu nên không thêm thông tin mới. Cỡ mẫu hiệu dụng Kish `ESS = (Σw)² / Σw²` bị trần thấp hơn nhiều so với số lượt danh nghĩa. Với 24 khung trọng số 15 trong tổng thể gồm khoảng vài trăm khung trọng số 1, `ESS` chỉ tăng nhẹ so với số mẫu gốc và thấp hơn rõ so với tổng trọng số 360 + phần còn lại. Oversample còn dễ làm model quá khớp 24 khung đó và đẩy báo động giả lên. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Cách thêm nhiễu **khớp thống kê của log đêm mưa thật chưa gán nhãn** (Targeted DR) sẽ tốt hơn rõ. Nó ước lượng tỷ lệ rớt tín hiệu `dropout_p` (dự đoán khoảng 16 đến 28 %) và trung bình, độ lệch chuẩn theo kênh từ dữ liệu thật, nên đặc trưng sim sau biến đổi nằm gần phân phối thật. Cấu hình nhiễu rộng (rớt 78 %, biên độ ±340 %) phá huỷ tín hiệu phân biệt, nên dự đoán Recall đêm mưa của nó chỉ ngang hoặc kém `raw_sim`. `raw_sim` thất bại vì lệch thang đo và thiếu hiện tượng rớt tín hiệu. Dự đoán Targeted DR vượt `raw_sim` ít nhất +25 điểm % ở Recall đêm mưa. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Chỉ số cảnh báo chính là **`day_clear_f1`** (cùng với Precision ban ngày) trên tập kiểm định thật. Dự đoán ở `α = 0,85` Recall đêm mưa vẫn cao nhưng `day_clear_f1` tụt mạnh (vượt ngưỡng bảo vệ `max_day_drop`) vì báo động giả ban ngày tăng, trong khi Recall ban ngày có thể còn nguyên và che giấu vấn đề. Ngoài ra `day_occluded_recall` và `macro_recall` có thể giảm, và `ECE` tăng vì model dần lệch về phân phối tổng hợp. Điểm trên tập test lẫn ảnh sinh (`corrupted_synth_test_recall`) sẽ vẫn đẹp và không phản ánh sự quên này. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0,961 (360 mẫu), đêm mưa `night_rain` = 0,650 (120 mẫu), `macro_recall` = 0,881.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 0,864 (44 mẫu), độ thổi phồng `optimism_gap` = +0,214 (21,4 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): `overall recall` của bản chia đúng là 0,899 và của bản chia sai là 0,963, đều cao vì `day_clear` chiếm 360/612 mẫu (khoảng 59 %), nên con số tổng bị ban ngày kéo lên và lát đêm mưa (0,650) chìm trong trung bình. Bản chia sai theo khung còn tệ hơn: `leaky_leakage_check` cho thấy 216 `scene_id` nằm ở cả train và val (100 % khung val bị rò rỉ), trong khi bản chia đúng có 0 cảnh dùng chung. Các khung liền kề của một cảnh gần như giống nhau (kể cả các kênh bối cảnh tĩnh), nên model "thuộc" cảnh qua train và đoán đúng val, làm Recall đêm mưa tăng ảo từ 0,650 lên 0,864. Lát đêm mưa vốn ít cảnh và khó nhất nên chịu ảnh hưởng rõ nhất, trong khi `day_clear` gần như không đổi (0,961 so với 0,979).

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Toàn bộ mẫu AI sinh cho ca đêm mưa, chưa kiểm chứng nhãn |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | còn 416 (`retention_rate` = 0,65); loại 74 thiếu vật + 74 lệch hộp + 76 vật ma = 224 | Precision mẫu sạch trên tập kiểm tay = 1,00 (37 mẫu được giữ trong 60 mẫu kiểm tay; `dirty_rejection_recall` = 1,00). Kiểm tay chỉ có 60 mẫu nên đây là ước lượng nhỏ, chưa chắc bền |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | còn 301; loại 26 rò rỉ sang val + 89 trùng lặp = 115 | Bước khử rò rỉ chạy trước khử trùng. Sau đó chọn theo ngân sách còn 140 mẫu bất định nhất (`min_class_ratio` = 0,40) |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215,3 | So với số lượt danh nghĩa = 852 (chỉ bằng khoảng 25 %); 852 mẫu độc lập mới sẽ có `ESS` = 852 |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0,190, khoảng cách chuẩn L2 `mean_l2_gap` = 8,13. Bước làm sạch đã loại 9 khung chứa NaN/Inf và 4 khung có gai nhiễu (|x| > 20), giữ 407/420 khung sim.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):

| Cấu hình | Recall đêm mưa | Recall `day_clear` | F1 `day_clear` |
|---|---|---|---|
| `real_only` | 0,650 | 0,961 | 0,966 |
| `raw_sim` | 0,700 | 0,461 | 0,568 |
| `wide_dr` | 0,783 | 0,922 | 0,946 |
| `targeted_dr` | 1,000 | 0,922 | 0,935 |

  `raw_sim` thất bại vì đặc trưng sim lệch thang đo và thiếu rớt tín hiệu: Recall đêm mưa chỉ nhích lên 0,700 trong khi Recall ban ngày sập từ 0,961 xuống 0,461 (model học từ phân phối sim sạch nên lệch khỏi miền thật). `wide_dr` (rớt 78 %, nhiễu ±340 %) đỡ hơn `raw_sim` nhưng quá rộng nên làm hỏng đặc trưng, chỉ đạt 0,783 ở đêm mưa. `targeted_dr` căn chỉnh theo thống kê log thật nên đạt 1,000 ở đêm mưa (+30 điểm % so với `raw_sim`, +35 điểm % so với `real_only`) và giữ Recall ban ngày ở 0,922 (giảm 3,9 điểm % so với `real_only`). Lát đêm mưa chỉ có 120 mẫu nên giá trị 1,000 cần được đọc kèm cỡ mẫu này.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0,30; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): 0,45, 0,65 và 0,85 (F1 ban ngày lần lượt 0,925, 0,908 và 0,844 so với mức sàn 0,926 tính từ gốc 0,966). Các tỷ lệ 0,10, 0,20 và 0,30 đều hợp lệ; `α` = 0,30 là mức nhỏ nhất đạt Recall đêm mưa 1,000.
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0,55 (FPR ban ngày = 0,050, đúng bằng giới hạn `max_day_fpr`), sai số hiệu chuẩn `ECE` = 0,036.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 0,650, F1 ban ngày = 0,966.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 0,567, F1 ban ngày = 0,737.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 1,000, F1 ban ngày = 0,941 (0,935 khi dùng ngưỡng 0,55; `candidate_v2.json` ghi precision ban ngày 0,949, recall 0,922).
  - Tham chiếu thêm: oversample ×15 mẫu thật cho đêm mưa 0,900 và F1 ban ngày 0,950.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Tập test đó gồm 240 mẫu sinh/sim cộng 60 mẫu thật, nên phần lớn là chính loại dữ liệu mà model được huấn luyện thêm. Đường này tăng đơn điệu theo `α` (0,622 ở `α` = 0 lên 0,993 ở `α` = 0,65) vì model càng khớp phân phối tổng hợp thì càng "đoán đúng" tập test tổng hợp, trong khi trên tập kiểm định thật `day_clear_f1` giảm từ 0,966 xuống 0,844 và `day_occluded_recall` giảm từ 0,944 xuống 0,861. Nếu chọn theo đường này thì sẽ chọn `α` rất cao và phát hành một model tệ hơn ở ban ngày. Tập kiểm định thật mới là thước đo hợp lệ.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? (Phần hậu quả dưới đây là suy ra từ mã, tôi không chạy lại pipeline với các lỗi chưa sửa.)
  - `B1` (`optimism_gap` trong `starter/audit.py`): đảo dấu (`honest - leaky`), nên độ thổi phồng +0,214 sẽ hiện thành -0,214 và báo cáo kết luận ngược rằng chia theo khung là bi quan.
  - `B2` (`box_area` trong `starter/label_trust.py`): nhân hai chiều âm cho ra diện tích dương, nên hai hộp rời nhau có thể có IoU lớn hơn 0 và hộp suy biến không bị coi là thiếu vật, khiến mẫu lỗi lọt qua cổng `Label Trust`.
  - `B3` (`channel_mean_std` trong `starter/sim_adapt.py`): trả về một mean/std toàn cục thay vì theo từng kênh, nên bước chuẩn hoá và Targeted DR dùng thống kê sai, làm mất hiệu quả căn chỉnh miền.
  - `B4` (`expected_calibration_error` trong `starter/mixing.py`): lấy trung bình đều qua các bin thay vì theo trọng số `n_b / N`, nên một bin rất thưa có sai số lớn làm ECE lệch mạnh (ví dụ test cho 0,23 thay vì một giá trị bị thổi phồng).

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Đúng.** Dự đoán thổi phồng +15 đến +30 điểm %; đo được +21,4 điểm % (0,650 lên 0,864), do rò rỉ cảnh (216 cảnh dùng chung).
  2. **Đúng hướng nhưng nhẹ hơn thực tế.** Tôi dự đoán lợi ích bị bào mòn và F1 ban ngày giảm 1 đến 5 điểm %. Thực tế trộn bừa chưa lọc ở `α` = 0,30 làm Recall đêm mưa giảm xuống 0,567 (thấp hơn cả `v1` = 0,650) và F1 ban ngày giảm 22,9 điểm % (0,966 xuống 0,737). Nhãn sai và mẫu rò rỉ gây hại lớn hơn tôi dự đoán.
  3. **Đúng về hướng, sai về con số.** Oversample không cho lượng thông tin tương đương; `ESS` = 215,3 so với 852 lượt danh nghĩa. Tôi đã mô tả sai bối cảnh là "24 khung": trọng số ×15 áp dụng cho toàn bộ khung đêm mưa của tập train (852 là tổng trọng số danh nghĩa).
  4. **Đúng một phần.** Targeted DR là cách tốt hơn (Recall đêm mưa 1,000 so với 0,700 của `raw_sim`, hơn +25 điểm %) và `dropout_p` = 0,190 nằm trong khoảng 0,16 đến 0,28 tôi dự đoán. Nhưng tôi dự đoán `wide_dr` chỉ ngang hoặc kém `raw_sim`; thực tế `wide_dr` tốt hơn `raw_sim` (0,783 so với 0,700 ở đêm mưa, và F1 ban ngày 0,946 so với 0,568). Điều làm hại nhất ở `raw_sim` là sự sụp đổ ban ngày, không phải Recall đêm mưa.
  5. **Đúng một phần.** `day_clear_f1` đúng là chỉ số cảnh báo: ở `α` = 0,85 nó tụt xuống 0,844 (vượt ngưỡng) và `day_occluded_recall` giảm xuống 0,861. Nhưng tôi dự đoán Recall ban ngày có thể còn nguyên và ECE tăng; thực tế Recall `day_clear` cũng giảm (0,811) và ECE không tăng (0,036 ở `α` = 0 và 0,036 ở `α` = 0,85).
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: (a) phát lại nhật ký đêm mưa thật chưa dùng để huấn luyện hay chọn ngưỡng, vì mọi con số ở trên (kể cả `α*` và ngưỡng) đều được chọn trên cùng một tập kiểm định; (b) lát đêm mưa chỉ có 120 mẫu và Recall = 1,000, nên cần khoảng tin cậy (ví dụ bootstrap theo cảnh) trước khi tin vào con số này; (c) ngưỡng 0,55 nằm đúng tại giới hạn FPR ban ngày 0,05, nên cần kiểm tra độ nhạy của FPR trên dữ liệu mới; (d) chạy kiểm thử vòng kín để xem Recall đêm mưa có giữ được khi bật báo động giả ban ngày thực tế, và theo dõi `day_occluded_recall` (tăng từ 0,944 lên 0,972 ở `α` = 0,30 nhưng giảm xuống 0,861 ở `α` ≥ 0,65).
