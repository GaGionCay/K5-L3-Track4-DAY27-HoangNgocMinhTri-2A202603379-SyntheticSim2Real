"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            ece += (n_b / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận được {alpha}")
    real_X = np.asarray(real_X)
    real_y = np.asarray(real_y)
    synth_X = np.asarray(synth_X)
    synth_y = np.asarray(synth_y)
    n_real, n_synth = len(real_y), len(synth_y)
    if alpha <= 0.0 or n_synth == 0:
        return real_X.copy(), real_y.copy(), np.ones(n_real, dtype=float)

    budget = float(n_real)
    w_real = np.full(n_real, (1.0 - alpha) * budget / n_real, dtype=float)
    w_synth = np.full(n_synth, alpha * budget / n_synth, dtype=float)
    X = np.vstack([real_X, synth_X])
    y = np.concatenate([real_y, synth_y])
    return X, y, np.concatenate([w_real, w_synth])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    rows = sorted(sweep_rows, key=lambda r: float(r["alpha"]))
    base = rows[0]

    def _guard(r: dict) -> float:
        return float(r["day_clear_f1"]) if "day_clear_f1" in r else float(r["day_clear_recall"])

    base_guard = _guard(base)
    base_recall = float(base["day_clear_recall"])
    min_allowed = base_guard - max_day_drop

    eligible, rejected = [], []
    for r in rows:
        ok = (_guard(r) + 1e-12 >= min_allowed
              and float(r["day_clear_recall"]) + 1e-12 >= base_recall - max_day_drop)
        (eligible if ok else rejected).append(r)

    # Dòng gốc luôn hợp lệ, nên eligible không bao giờ rỗng
    best = eligible[0]
    for r in eligible[1:]:
        if float(r["night_rain_recall"]) > float(best["night_rain_recall"]) + 1e-9:
            best = r  # hoà (<= 1e-9) thì giữ alpha nhỏ hơn vì đã duyệt tăng dần

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": min_allowed,
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": _guard(best),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).ravel().astype(int)
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids).ravel()
    nr, dc = sl == 3, sl == 0

    cands = []
    for th in np.round(np.arange(0.15, 0.85 + 1e-9, 0.05), 2):
        pred = (p >= th).astype(int)
        # night_rain: F1 và recall
        yt, yp = y[nr], pred[nr]
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        # day_clear: FPR
        yt_d, yp_d = y[dc], pred[dc]
        fp_d = int(np.sum((yt_d == 0) & (yp_d == 1)))
        tn_d = int(np.sum((yt_d == 0) & (yp_d == 0)))
        fpr = fp_d / (fp_d + tn_d) if (fp_d + tn_d) > 0 else 0.0
        cands.append({"threshold": float(th), "night_rain_f1": float(f1),
                      "night_rain_recall": float(rec), "day_clear_fpr": float(fpr)})

    ok = [c for c in cands if c["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if not ok:
        min_fpr = min(c["day_clear_fpr"] for c in cands)
        ok = [c for c in cands if c["day_clear_fpr"] <= min_fpr + 1e-9]

    best = None
    for c in ok:
        if best is None:
            best = c
            continue
        if c["night_rain_f1"] > best["night_rain_f1"] + 1e-9:
            best = c
        elif (abs(c["night_rain_f1"] - best["night_rain_f1"]) <= 1e-9
              and abs(c["threshold"] - 0.5) < abs(best["threshold"] - 0.5) - 1e-12):
            best = c
    return best


# --- Hằng số và hàm phụ trợ riêng cho build_v2_recipe -------------------------------------------
_V2_ALPHAS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65)
_V2_L2 = 10.0
_V2_DAY_MARGIN = 0.015  # chừa biên an toàn so với mức sụt F1 ban ngày 0.025 mà bộ chấm cho phép


def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _choose_trust_thresholds(gen_pack: dict, label_trust) -> tuple[float, float]:
    """Chọn (min_iou, min_score) từ tập kiểm tay: ngưỡng trung vị trong vùng đạt clean_precision >= 0.98."""
    default = (0.60, 0.55)
    audit_mask, audit_clean = gen_pack.get("audit_mask"), gen_pack.get("audit_is_clean")
    if audit_mask is None or audit_clean is None or int(np.sum(audit_mask)) == 0:
        return default
    grid = np.round(np.arange(0.30, 0.80 + 1e-9, 0.05), 2)
    feasible, fallback = [], []
    for min_iou in grid:
        for min_score in grid:
            keep, rep = label_trust.filter_label_trust(gen_pack, float(min_iou), float(min_score), 0)
            q = label_trust.audit_filter_quality(keep, audit_mask, audit_clean)
            prec = q["clean_precision_kept"] if q["kept_in_audit"] > 0 else 0.0
            fallback.append((prec, rep["kept"], float(min_iou), float(min_score)))
            if q["kept_in_audit"] > 0 and prec >= 0.98:
                feasible.append((float(min_iou), float(min_score), rep["kept"]))
    if not feasible:
        best = max(fallback, key=lambda r: (r[0], r[1]))
        return best[2], best[3]
    mid = (float(np.median([f[0] for f in feasible])), float(np.median([f[1] for f in feasible])))
    keep, _ = label_trust.filter_label_trust(gen_pack, mid[0], mid[1], 0)
    q = label_trust.audit_filter_quality(keep, audit_mask, audit_clean)
    if q["kept_in_audit"] > 0 and q["clean_precision_kept"] >= 0.98:
        return mid
    loosest = max(feasible, key=lambda r: r[2])
    return loosest[0], loosest[1]


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import train_detector_head
    from . import curation, label_trust, sim_adapt

    Xtr = np.asarray(real_train_X, dtype=float)
    ytr = np.asarray(real_train_y).astype(int).ravel()
    Xva = np.asarray(real_val_X, dtype=float)
    yva = np.asarray(real_val_y).astype(int).ravel()
    slva = np.asarray(real_val_slices).ravel()
    l2 = _V2_L2

    # 1. Làm sạch dữ liệu AI sinh: ngưỡng Label Trust suy ra từ tập kiểm tay, rồi khử rò rỉ val + khử trùng
    min_iou, min_score = _choose_trust_thresholds(gen_pack, label_trust)
    keep, _ = label_trust.filter_label_trust(gen_pack, min_iou=min_iou, min_score=min_score, max_ghosts=0)
    keep, _ = curation.dedup_and_decontaminate(gen_pack["emb"], keep, Xva, dup_thresh=0.95, leak_thresh=0.95)
    parts_X = [np.asarray(gen_pack["emb"], dtype=float)[keep]]
    parts_y = [np.asarray(gen_pack["label"]).astype(int)[keep]]

    # 2. Sim: bỏ NaN/Inf rồi gai nhiễu theo thang riêng của từng kênh, đo gap từ log thật và áp Targeted DR
    unl = np.asarray(real_unlabeled_nr, dtype=float)
    sX, sy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=np.inf)
    if len(sX) >= 10:
        med = np.median(sX, axis=0)
        sig = np.maximum(1.4826 * np.median(np.abs(sX - med), axis=0), 1e-6)
        ok = (np.abs(sX - med) / sig).max(axis=1) <= 8.0
        sX, sy = sX[ok], sy[ok]
    if len(sX) > 0 and unl.ndim == 2 and len(unl) > 0:
        gap = sim_adapt.estimate_real_gap(sX, unl)
        parts_X.append(sim_adapt.apply_targeted_dr(sX, gap, seed=12))
        parts_y.append(np.asarray(sy).astype(int))
    synth_X = np.vstack([p for p in parts_X if len(p)]) if any(len(p) for p in parts_X) else np.zeros((0, Xtr.shape[1]))
    synth_y = np.concatenate([p for p in parts_y if len(p)]) if len(synth_X) else np.zeros(0, dtype=int)
    alphas = _V2_ALPHAS if len(synth_y) > 0 else (0.0,)

    # 3. Chọn alpha, ngưỡng và hiệu chuẩn bằng dự đoán ngoài-mẫu (out-of-fold) trên tập kiểm định thật.
    #    Mỗi fold huấn luyện trên real_train + các fold còn lại của real_val + dữ liệu tổng hợp.
    #    Fold chia theo khối 6 khung liên tiếp (một cảnh) để hạn chế rò rỉ cảnh giữa train/val của fold.
    nr, dc = slva == 3, slva == 0
    base = train_detector_head(Xtr, ytr)
    base_dc_f1 = _binary_f1(yva[dc], (base.predict_proba(Xva[dc]) >= 0.5).astype(int))
    fold = (np.arange(len(yva)) // 6) % 5
    n_fold = int(fold.max()) + 1 if len(fold) else 1
    grid = np.round(np.arange(0.15, 0.85 + 1e-9, 0.05), 2)

    def _oof_probs(alpha: float) -> np.ndarray:
        probs = np.zeros(len(yva))
        for k in range(n_fold):
            te = fold == k
            Xm, ym, wm = make_same_budget_mix(
                np.vstack([Xtr, Xva[~te]]), np.concatenate([ytr, yva[~te]]), synth_X, synth_y, alpha
            )
            probs[te] = train_detector_head(Xm, ym, wm, l2_reg=l2).predict_proba(Xva[te])
        return probs

    best = None
    for alpha in alphas:
        z = _logit(_oof_probs(alpha))
        slope, icpt = 1.0, 0.0
        if len(np.unique(yva)) == 2:
            pm = train_detector_head(z[:, None], yva, l2_reg=1e-3)
            if float(pm.w[0]) > 0.05:
                slope, icpt = float(pm.w[0]), float(pm.b)
        pc = _sigmoid(slope * z + icpt)
        ece = expected_calibration_error(yva, pc)
        objs = np.zeros(len(grid))
        for j, th in enumerate(grid):
            pred = (pc >= th).astype(int)
            nr_f1 = _binary_f1(yva[nr], pred[nr])
            dc_f1 = _binary_f1(yva[dc], pred[dc])
            objs[j] = (
                float(np.clip((nr_f1 - 0.55) / 0.38, 0.0, 1.0)) + 0.1 * nr_f1
                - 12.0 * max(0.0, (base_dc_f1 - _V2_DAY_MARGIN) - dc_f1)
                - 0.3 * max(0.0, base_dc_f1 - dc_f1)
                - 5.0 * max(0.0, ece - 0.05)
            )
        pad = np.concatenate([[objs[0]], objs, [objs[-1]]])
        smooth = (pad[:-2] + pad[1:-1] + pad[2:]) / 3.0  # làm mượt theo ngưỡng để tránh chọn đỉnh may rủi
        j = int(np.argmax(smooth - 1e-6 * np.abs(grid - 0.5)))
        cand = {"alpha": float(alpha), "obj": float(smooth[j]), "threshold": float(grid[j]), "slope": slope, "icpt": icpt}
        # alpha tăng dần: chỉ đổi khi vượt rõ rệt, hoà thì giữ alpha nhỏ hơn
        if best is None or cand["obj"] > best["obj"] + 0.004:
            best = cand

    # 4. Huấn luyện bản cuối trên toàn bộ dữ liệu thật + tổng hợp tại alpha*, gộp phép hiệu chuẩn vào (w, b)
    Xm, ym, wm = make_same_budget_mix(
        np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]), synth_X, synth_y, best["alpha"]
    )
    head = train_detector_head(Xm, ym, wm, l2_reg=l2)
    return {
        "w": np.asarray(best["slope"] * head.w, dtype=float).ravel(),
        "b": float(best["slope"] * head.b + best["icpt"]),
        "threshold": float(best["threshold"]),
    }
