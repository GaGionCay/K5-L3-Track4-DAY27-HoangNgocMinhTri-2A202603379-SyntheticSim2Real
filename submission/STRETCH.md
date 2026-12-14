# Phần mở rộng ST1 và ST2

## ST1 · Hiệu chỉnh ngưỡng Label Trust từ tập kiểm tay

- **MSHV:** 2A202603379
- **Mã nguồn:** `stretch/tune_trust.py` (chỉ dùng NumPy và các hàm trong `starter/`). Chạy `python stretch/tune_trust.py`; thêm `--data tests/fixtures/P1` để chạy trên dữ liệu mẫu khác.

### 1. Phương pháp

1. Quét lưới `(min_iou, min_score)` gồm 11 × 11 = 121 cặp trong `[0,30; 0,80]`, bước 0,05, với `max_ghosts = 0`. Mỗi cặp gọi `filter_label_trust` và `audit_filter_quality` trên 60 mẫu kiểm tay.
2. Chọn cặp giữ nhiều mẫu nhất trong các cặp có `clean_precision_kept >= 0,98`; hoà thì chọn cặp chặt hơn (tổng hai ngưỡng lớn hơn). Nếu không cặp nào đạt 0,98, dùng cặp có precision cao nhất rồi giữ nhiều nhất (có in cảnh báo).
3. Bootstrap 2000 lần trên 60 mẫu kiểm tay (`seed = 0`): khoảng 2,5 % đến 97,5 % của precision, và chạy lại **chính phép chọn cặp ngưỡng** trên mỗi mẫu bootstrap để xem cặp được chọn có ổn định không.
4. Chạy lại chuỗi CP2 → CP5 giống `run.py all` (`max_day_drop = 0,04`, lưới `α` như `run.py`) với ngưỡng mặc định `(0,60; 0,55)` và ngưỡng đã chỉnh, rồi so Recall đêm mưa.

### 2. Kết quả trên dữ liệu MSHV 2A202603379

| Chỉ số | Mặc định `(0,60; 0,55)` | Đã chỉnh `(0,70; 0,70)` |
|---|---|---|
| Mẫu giữ / 640 | 416 (65,0 %) | 416 (65,0 %) |
| `clean_precision_kept` (37 mẫu giữ trong kiểm tay) | 1,000 | 1,000 |
| `dirty_rejection_recall` | 1,000 | 1,000 |
| Mẫu `gen_pool` sau khử rò rỉ và trùng lặp | 301 | 301 |
| `α*` | 0,30 | 0,30 |
| Recall đêm mưa tại `α*` | 1,000 | 1,000 |
| F1 ban ngày tại `α*` | 0,941 | 0,941 |
| Recall đêm mưa tại `α = 0,30` | 1,000 | 1,000 |

- **Thay đổi Recall đêm mưa: +0,000** (0 mẫu trên lát 120 mẫu). Hai cặp cho cùng mặt nạ giữ nên cho cùng kết quả CP5.
- Trên toàn lưới, số mẫu giữ nằm trong `[253; 416]` (9 giá trị khác nhau); **cả 121 cặp** đều đạt precision 1,000 trên tập kiểm tay. 81 cặp cùng đạt mức giữ tối đa 416, với `min_iou` từ 0,30 đến 0,70 và `min_score` từ 0,30 đến 0,70. Cặp `(0,70; 0,70)` chỉ được chọn nhờ quy tắc hoà (cặp chặt hơn).
- **Bootstrap:** precision của cả hai cặp đều là 1,000 – 1,000 (khoảng 2,5 % đến 97,5 %), tỷ lệ lần dưới 0,98 là 0,0 %. Phép chọn lại cặp ngưỡng trên mỗi mẫu bootstrap luôn ra đúng `(0,70; 0,70)` (100 % số lần) và số mẫu giữ cố định 416.

### 3. Đối chiếu trên hai bộ dữ liệu mẫu

| Bộ | Cặp đã chỉnh | Mẫu giữ (mặc định → đã chỉnh) | `α*` | Recall đêm mưa tại `α*` (mặc định → đã chỉnh) |
|---|---|---|---|---|
| P1 | `(0,75; 0,70)` | 417 → 417 | 0,20 | 0,950 → 0,950 |
| P2 | `(0,65; 0,70)` | 444 → 444 | 0,20 | 0,967 → 0,967 |

Bootstrap trên P1 và P2 cũng cho precision 1,000 – 1,000 và chọn lại đúng cặp gốc 100 % số lần.

### 4. Nhận xét và hạn chế

- **ST1 không cải thiện được gì trên dữ liệu này.** Tín hiệu của detector độc lập tách rất rõ (mẫu lỗi có điểm verifier thấp hoặc hộp rỗng, mẫu sạch có điểm cao và IoU cao), nên có một vùng ngưỡng rộng mà mọi cặp giữ cùng tập mẫu. Ngưỡng mặc định đã nằm trong vùng này, nên chỉnh ngưỡng không đổi được dữ liệu huấn luyện, và kết quả CP5 giống hệt.
- **Bootstrap không lộ dấu hiệu overfit, nhưng kết luận này yếu hơn vẻ ngoài.** Khoảng 1,000 – 1,000 một phần vì tập kiểm tay nhỏ (60 mẫu, 23 mẫu bẩn, chỉ 37 mẫu được giữ) và các mẫu bẩn đều bị loại rất rõ. Bootstrap chỉ đo biến thiên do lấy mẫu trong chính 60 mẫu đó; nó không cho biết độ chính xác trên 640 mẫu vì ta không có nhãn sạch của toàn bộ `gen_pool`.
- **Giới hạn của kết luận:** các bộ ẩn hoặc gói Release có thể có nhiễu nhãn khó tách hơn (điểm verifier và IoU chồng lấn), khi đó vùng phẳng sẽ hẹp lại và việc chỉnh ngưỡng mới có thể tạo khác biệt. Tôi không kiểm chứng điều này trên dữ liệu thật; hàm `build_v2_recipe` trong `starter/mixing.py` dùng cùng cách chọn ngưỡng theo tập kiểm tay (lấy trung vị vùng đạt 0,98) cho trường hợp đó.
- Lát đêm mưa của tập kiểm định chỉ có 120 mẫu, nên một khác biệt Recall dưới khoảng 1 điểm % (khoảng 1 mẫu) nằm trong nhiễu lấy mẫu.

## ST2 · Tuyển chọn mẫu khó (Hard-Example Curation) ở cùng ngân sách

- **Mã nguồn:** `stretch/hard_mining.py`. Chạy `python stretch/hard_mining.py` (thêm `--data tests/fixtures/P1` cho dữ liệu mẫu khác). Biểu đồ: `stretch/fig_st2_hard_mining.png`.
- **Tất định:** nhánh ngẫu nhiên dùng `np.random.default_rng(seed + i)` với 20 seed (0 đến 19); chạy lại hai lần cho tệp PNG giống hệt từng byte.

### 1. Phương pháp

1. Kho tổng hợp đã làm sạch dựng như `run.py all`: `gen_pool` qua Label Trust và khử rò rỉ/trùng lặp (301 mẫu) cộng sim đã làm sạch và Targeted DR (407 mẫu), tổng 708 mẫu.
2. Chấm điểm kho bằng `det-v1` (huấn luyện chỉ trên `real_train`, không dùng dữ liệu kiểm định) và giữ 354 mẫu (50 %) có `|p − 0,5|` nhỏ nhất (hoà thì chỉ số nhỏ trước).
3. So sánh ba nhánh qua `make_same_budget_mix` trên lưới `α` của `run.py`: hard-mining 50 %, ngẫu nhiên 50 % (20 seed) và toàn kho 100 % (tham chiếu). Tổng trọng số tại mọi `α` đều bằng 684, tức số mẫu thật huấn luyện (có kiểm tra bằng `assert`).
4. Chọn `α*` bằng `select_mix_ratio` với `max_day_drop = 0,04`, như `run.py`.

### 2. Kết quả trên dữ liệu MSHV 2A202603379

| `α` | Đêm mưa: hard | Đêm mưa: ngẫu nhiên (trung bình) | Đêm mưa: toàn kho | F1 ban ngày: hard | F1 ban ngày: ngẫu nhiên (trung bình) | F1 ban ngày: toàn kho |
|---|---|---|---|---|---|---|
| 0,00 | 0,650 | 0,650 | 0,650 | 0,966 | 0,966 | 0,966 |
| 0,10 | 0,950 | 0,948 | 0,950 | 0,958 | 0,954 | 0,953 |
| 0,20 | 0,950 | 0,982 | 0,983 | 0,956 | 0,948 | 0,950 |
| 0,30 | 1,000 | 0,999 | 1,000 | 0,953 | 0,939 | 0,941 |
| 0,45 | 1,000 | 1,000 | 1,000 | 0,942 | 0,926 | 0,925 |
| 0,65 | 1,000 | 1,000 | 1,000 | 0,926 | 0,908 | 0,908 |
| 0,85 | 1,000 | 1,000 | 1,000 | 0,894 | 0,840 | 0,844 |

- **Chọn `α*`:** hard-mining cho `α*` = 0,30 với Recall đêm mưa 1,000 và F1 ban ngày 0,953 (loại 0,65 và 0,85). Toàn kho cho `α*` = 0,30 với F1 ban ngày 0,941 (loại 0,45, 0,65, 0,85). Ngẫu nhiên 50 % có `α*` trung vị 0,30 (từ 0,20 đến 0,45) và Recall đêm mưa 1,000 ở mọi seed.
- **F1 ban ngày (trung bình qua `α` 0,10 đến 0,65):** hard 0,947 so với ngẫu nhiên 0,935 (khoảng 0,932 đến 0,939); hard cao hơn ở **20/20 seed**.
- **Recall đêm mưa (cùng khoảng `α`):** hard 0,980 so với ngẫu nhiên 0,986 (khoảng 0,980 đến 0,990); hard cao hơn ở **0/20 seed**, nhưng chênh lệch lớn nhất chỉ là 1 đến 2 mẫu dương trên 60 mẫu dương (một mẫu dương bằng 0,017 Recall).

### 3. Đối chiếu trên P1 và P2 (cùng cách chạy)

| Bộ | `α*` hard / toàn kho / ngẫu nhiên (trung vị) | Recall đêm mưa tại `α*` (hard / ngẫu nhiên trung bình) | F1 ban ngày trung bình qua `α` trung gian (hard / ngẫu nhiên) | Số seed hard hơn về F1 ban ngày |
|---|---|---|---|---|
| P1 | 0,45 / 0,20 / 0,20 | 0,967 / 0,947 | 0,943 / 0,928 | 20/20 |
| P2 | 0,45 / 0,20 / 0,20 | 0,983 / 0,968 | 0,952 / 0,937 | 20/20 |

### 4. Nhận xét và hạn chế

- **Kết luận chính:** ở cùng ngân sách, hard-mining 50 % **không tăng Recall đêm mưa** so với chọn ngẫu nhiên 50 % (bằng hoặc kém nhẹ), nhưng **bảo vệ ban ngày tốt hơn rõ rệt** ở mọi `α` trung gian và trên cả ba bộ dữ liệu: F1 ban ngày cao hơn khoảng 1,2 đến 1,5 điểm % ở `α` trung gian và cao hơn tới 5 điểm % tại `α` = 0,85. Nhờ vậy ngưỡng bảo vệ cho phép `α*` lớn hơn trên P1 và P2 (0,45 so với 0,20) với Recall đêm mưa cao hơn (0,967 so với 0,947 trên P1; 0,983 so với 0,968 trên P2). Trên dữ liệu MSHV của tôi `α*` không đổi (0,30).
- **Giả thuyết giải thích (chưa kiểm chứng):** các mẫu xa biên quyết định của `det-v1` là các mẫu cực đoan, có biên độ lớn, và chúng kéo ranh giới về phía đêm mưa nhiều hơn mức cần; bỏ chúng đi giảm áp lực lên nhóm ban ngày. Tôi chưa chạy thí nghiệm riêng để xác nhận cơ chế này.
- **Giới hạn của bằng chứng:** Recall đêm mưa đã bão hoà ở khoảng 1,000 trong phần lớn lưới nên khó phân biệt hai nhánh; một mẫu dương trên lát 120 mẫu đã là 0,017. `α*` và so sánh đều đo trên cùng tập kiểm định (như quy trình của lab), nên con số tại `α*` hơi lạc quan. Nhánh ngẫu nhiên có độ phân tán nhỏ do chỉ 20 seed trên cùng một kho 708 mẫu.
- **Cân bằng lớp:** tỷ lệ nhãn dương của nhóm hard là 0,51 (cả kho 0,49), nên lợi thế không đến từ việc lệch lớp.

