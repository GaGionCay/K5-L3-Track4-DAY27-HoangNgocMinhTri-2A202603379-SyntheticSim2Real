# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): **Claude Code** (mô hình Claude Sonnet 5.5) chạy trong VS Code. Đây là một tác tử lập trình có thể đọc repo, sửa tệp và chạy lệnh, không chỉ là trợ lý hỏi đáp. Phần lớn mã và văn bản trong bài nộp do Claude Code viết theo yêu cầu của tôi.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Claude Code đã hỗ trợ các việc sau.
  - **Cài đặt mã:** quét repo và lập kế hoạch từng checkpoint; viết mã cho các hàm trong `starter/*.py` (CP1 đến CP5, kể cả sửa 4 lỗi `B1`–`B4`) và thử thách mở `build_v2_recipe`.
  - **Script mở rộng:** viết `stretch/tune_trust.py` (ST1) và `stretch/hard_mining.py` (ST2).
  - **Soạn văn bản:** soạn và cập nhật `submission/REPORT.md` (kể cả bản nháp 5 dự đoán ở CP0), `submission/STRETCH.md` và `submission/REFLECTION.md` từ kết quả chạy thật trong `results/*.json`.
  - **Chạy lệnh:** chạy các lệnh CLI và kiểm thử (`pytest`, `python run.py all`, `check`, `submit-check`, `python evaluate.py`, `git`), kể cả các lượt chạy thử trên `P1`, `P2` và các giá trị MSHV khác.
- Vai trò của tôi: tôi giao việc, xem lại kết quả đầu ra và các con số do công cụ báo, và chịu trách nhiệm về bài nộp. Tôi phải hiểu và tự giải thích được phương pháp, các số liệu trong báo cáo và từng hàm trong `starter/` khi giảng viên gọi vấn đáp; việc công cụ viết mã không thay thế trách nhiệm này.

## 2. Kiểm chứng độc lập

- **Test và chấm thử công khai:** `pytest tests` (25 test đạt), `python run.py check CP1`–`CP5` đều đạt, `python run.py submit-check` in `SẴN SÀNG NỘP`. `python evaluate.py` cho **70,0/70** điểm máy chấm thử công khai. **Con số này không phải ước lượng đáng tin cho 15 điểm thử thách mở:** bản xem trước công khai chấm trên `real_val` và `build_v2_recipe` của tôi lại huấn luyện cả trên `real_val`, nên điểm xem trước bị thổi phồng. Điểm thật trên gói Release `E1–E5` (dữ liệu ẩn) có thể thấp hơn nhiều.
- **Ước lượng trung thực hơn cho `build_v2_recipe`:** ngoài repo, tôi tự dựng 6 gói dữ liệu (3 theo khoảng mặc định của bộ sinh, 3 khó hơn về tỷ lệ ảo giác, mức hỏng của sim và rớt cảm biến), kèm các tập kiểm tra tạo từ seed khác, rồi chấm bằng cùng công thức của `evaluate.py`. Điểm trung bình khoảng 0,91 trên thang 0 đến 1 (tương đương khoảng 13,7/15) khi điều kiện bình thường, nhưng chỉ khoảng 0,63 khi tôi cố tình bỏ 75 % mẫu dương ở mọi nguồn dữ liệu. Các script đánh giá này nằm ở thư mục tạm, không có trong repo nên người khác không chạy lại được; đây là bằng chứng nội bộ chứ không phải kết quả có thể kiểm chứng từ repo. Tôi không biết gói `E1–E5` thật khó đến mức nào.
- **Kiểm chứng bằng số đo và ca biên:** đối chiếu các ví dụ trong docstring (ví dụ `check_scene_leakage` ra tỷ lệ 0,25, `ESS` = 467,25, IoU = 1/3), các ca biên (đầu vào rỗng, `val_embs` rỗng, một cảnh duy nhất), và chạy toàn bộ pipeline `python run.py all --data` trên hai bộ mẫu `P1`, `P2` (`α*` = 0,20 ở cả hai; Recall đêm mưa tăng +0,35 và +0,30). Trên một bản sao repo ở thư mục tạm, tôi thử thêm 6 giá trị MSHV khác (`gen-data` rồi `all`): không có lỗi, Recall đêm mưa tăng từ +0,25 đến +0,37 và F1 ban ngày luôn nằm trong ngưỡng bảo vệ. Sau đó đã xoá bản sao và chạy lại `all` trên MSHV của tôi để `results/` khớp dữ liệu của mình.
- **Chỗ AI dự đoán sai và cách phát hiện:** bản nháp dự đoán CP0 do AI soạn đã lệch so với số đo thật. Dự đoán 4 cho rằng `wide_dr` chỉ ngang hoặc kém `raw_sim`, nhưng `results/cp4_sim_adapt.json` cho thấy `wide_dr` tốt hơn (đêm mưa 0,783 so với 0,700). Dự đoán 2 đánh giá thấp mức tác hại của dữ liệu sinh chưa lọc: F1 ban ngày giảm 22,9 điểm % thay vì 1 đến 5 điểm %. Dự đoán 3 mô tả sai bối cảnh oversample là "24 khung" trong khi nominal là 852 lượt. Tôi phát hiện các chỗ lệch này bằng cách đối chiếu từng dự đoán với `cp3_curation.json`, `cp4_sim_adapt.json` và `cp5_mixing.json`, và ghi lại ở mục 6 của `REPORT.md` thay vì sửa lại dự đoán.

## 3. Thử thách mở `build_v2_recipe`

- Công thức: chọn ngưỡng Label Trust từ tập kiểm tay (trung vị vùng đạt `clean_precision_kept >= 0,98`), khử rò rỉ và trùng lặp so với `real_val`, làm sạch sim theo thang từng kênh rồi Targeted DR, sau đó chọn `α`, ngưỡng và hiệu chuẩn bằng dự đoán ngoài-mẫu (5 fold) trên dữ liệu thật; bản cuối huấn luyện trên toàn bộ dữ liệu thật cộng tổng hợp tại `α*`.
- **Điều cần lưu ý khi chấm:** hàm dùng cả `real_val` để huấn luyện (hợp lệ theo đầu vào của hàm nhưng vượt khỏi ý "chỉ dùng val để chọn `α`"), và giả định mỗi cảnh là 6 khung liên tiếp để chia fold. Nếu gói Release xếp khung khác đi thì ước lượng ngoài-mẫu sẽ lạc quan hơn. Ràng buộc F1 ban ngày là yếu tố giới hạn điểm: dữ liệu tổng hợp luôn làm tăng F1 đêm mưa nhưng làm giảm F1 ban ngày.

## 4. Phần mở rộng (chi tiết trong `submission/STRETCH.md`)

- **ST1 (`stretch/tune_trust.py`):** quét lưới 11 × 11 cặp `(min_iou, min_score)` trong [0,30; 0,80] và chọn cặp giữ nhiều mẫu nhất với `clean_precision_kept >= 0,98`. Kết quả: cả 121 cặp đều đạt precision 1,000 trên 60 mẫu kiểm tay, 81 cặp cùng giữ tối đa 416 mẫu; cặp đã chỉnh `(0,70; 0,70)` cho cùng mặt nạ giữ như mặc định `(0,60; 0,55)` nên Recall đêm mưa ở CP5 không đổi (+0,000). Bootstrap 2000 lần cho precision 1,000 đến 1,000 và chọn lại đúng cặp gốc 100 % số lần. Kết luận yếu hơn vẻ ngoài vì tập kiểm tay chỉ 60 mẫu và các mẫu bẩn rất dễ tách; trên P1 và P2 cũng không đổi.
- **ST2 (`stretch/hard_mining.py`):** giữ 50 % mẫu tổng hợp có `|p − 0,5|` nhỏ nhất theo `det-v1` và so với chọn ngẫu nhiên 50 % (20 seed) ở cùng ngân sách. Hard-mining không tăng Recall đêm mưa (bằng hoặc kém nhẹ, chênh lệch tối đa 1 đến 2 mẫu dương), nhưng F1 ban ngày cao hơn ở 20/20 seed (khoảng 1,2 đến 1,5 điểm % ở `α` trung gian), và trên P1, P2 cho phép chọn `α*` lớn hơn (0,45 so với 0,20). Cơ chế giải thích chưa được kiểm chứng.

## 5. Ghi chú môi trường Windows (không có `make`, `uv`)

- Không có `make` và `uv`: tạo môi trường bằng `py -3.12 -m venv .venv` rồi `.venv\Scripts\python -m pip install --require-hashes -r requirements.lock`. Python mặc định của máy (3.13) thiếu `matplotlib` và `pytest`, nên `preflight` chưa đạt cho đến khi dùng đúng venv.
- Lỗi `UnicodeEncodeError` (bảng mã `cp1252`) khi `run.py` in tiếng Việt: đặt `$env:PYTHONUTF8 = "1"` trong PowerShell trước khi chạy.
- Gọi trực tiếp `.venv\Scripts\python run.py ...` để khỏi phải kích hoạt venv.
- Git báo cảnh báo CRLF/LF với các tệp JSON trong `results/`: `.gitattributes` ép LF, và `run.py` chuẩn hoá xuống dòng khi băm tệp nên `submit-check` vẫn đạt.
