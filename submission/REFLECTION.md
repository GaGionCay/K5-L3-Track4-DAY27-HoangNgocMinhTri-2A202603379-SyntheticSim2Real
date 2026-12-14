# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code (mô hình Claude Sonnet 5.5) chạy trong VS Code.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): quét repo và lập kế hoạch từng checkpoint; viết mã cho các hàm trong `starter/` (CP1 đến CP5, kể cả sửa 4 lỗi `B1`–`B4`); chạy pytest, `run.py all`, `evaluate.py`; soạn bản nháp 5 dự đoán ở CP0 và các mục số liệu trong `submission/REPORT.md` từ các tệp `results/*.json`. Tôi chưa làm thử thách mở `build_v2_recipe` và phần stretch. Tôi chịu trách nhiệm đọc lại và giải thích được mọi dòng mã cùng số liệu nếu được gọi vấn đáp.

## 2. Kiểm chứng độc lập

- Kiểm chứng bằng test và số đo: chạy `pytest tests` (25 test đạt), `python run.py check CP1`–`CP5` và `python evaluate.py` (55,0/70 điểm máy chấm thử công khai; 15 điểm còn lại là thử thách mở chưa làm). Ngoài test công khai, đối chiếu thêm các ví dụ trong docstring (ví dụ `check_scene_leakage` ra tỷ lệ 0,25, `ESS` = 467,25, IoU = 1/3) và các ca biên (đầu vào rỗng, `val_embs` rỗng, một cảnh duy nhất), đồng thời chạy cổng lọc trên cả `data/my_data`, `P1` và `P2`.
- Chỗ AI dự đoán sai và cách phát hiện: bản nháp dự đoán CP0 do AI soạn đã lệch so với số đo thật. Dự đoán 4 cho rằng `wide_dr` chỉ ngang hoặc kém `raw_sim`, nhưng `results/cp4_sim_adapt.json` cho thấy `wide_dr` tốt hơn (đêm mưa 0,783 so với 0,700). Dự đoán 2 đánh giá thấp mức tác hại của dữ liệu sinh chưa lọc: F1 ban ngày giảm 22,9 điểm % thay vì 1 đến 5 điểm %. Dự đoán 3 mô tả sai bối cảnh oversample là "24 khung" trong khi nominal là 852 lượt. Tôi phát hiện các chỗ lệch này bằng cách đối chiếu từng dự đoán với `cp3_curation.json`, `cp4_sim_adapt.json` và `cp5_mixing.json`, và ghi lại ở mục 6 của `REPORT.md` thay vì sửa lại dự đoán.
