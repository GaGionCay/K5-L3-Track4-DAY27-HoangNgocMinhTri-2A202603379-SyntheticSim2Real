"""ST1 · Hiệu chỉnh ngưỡng Label Trust (min_iou, min_score) từ tập kiểm tay 60 mẫu.

Chạy:  python stretch/tune_trust.py [--data data/my_data] [--boot 2000] [--seed 0]

Các bước:
  1. Quét lưới (min_iou, min_score) trong [0.30, 0.80] bước 0.05 (max_ghosts = 0).
  2. Chọn cặp giữ lại nhiều mẫu nhất trong số cặp đạt clean_precision_kept >= 0.98 trên tập kiểm tay.
  3. Bootstrap trên 60 mẫu kiểm tay: khoảng tin cậy của precision, và độ ổn định của chính phép chọn cặp ngưỡng.
  4. Chạy lại pipeline CP5 (giống `run.py all`) với ngưỡng mặc định và ngưỡng đã chỉnh để so Recall đêm mưa.

Chỉ dùng NumPy và các hàm trong starter/, không sửa tệp FROZEN.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import numpy as np  # noqa: E402

from lib.io import load_pack  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

DEFAULT = (0.60, 0.55)  # ngưỡng cố định của filter_label_trust
GRID = np.round(np.arange(0.30, 0.80 + 1e-9, 0.05), 2)
PRECISION_TARGET = 0.98
ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)  # như run.py
MAX_DAY_DROP = 0.04  # như run.py


def scan_grid(gen: dict) -> list[dict]:
    """Đánh giá mọi cặp ngưỡng: số mẫu giữ, chất lượng trên tập kiểm tay và mặt nạ giữ trên tập kiểm tay."""
    audit_mask = gen["audit_mask"].astype(bool)
    rows = []
    for mi in GRID:
        for ms in GRID:
            keep, rep = label_trust.filter_label_trust(gen, float(mi), float(ms), 0)
            q = label_trust.audit_filter_quality(keep, audit_mask, gen["audit_is_clean"])
            rows.append({
                "min_iou": float(mi), "min_score": float(ms),
                "kept": int(rep["kept"]), "retention": float(rep["retention_rate"]),
                "precision": float(q["clean_precision_kept"]), "kept_in_audit": int(q["kept_in_audit"]),
                "dirty_rejection": float(q["dirty_rejection_recall"]),
                "audit_keep": keep[audit_mask].copy(),
            })
    return rows


def pick(rows: list[dict]) -> tuple[dict, bool]:
    """Cặp giữ nhiều mẫu nhất mà precision >= 0.98; hoà thì chọn cặp chặt hơn. Trả (hàng, đạt_mục_tiêu)."""
    ok = [r for r in rows if r["kept_in_audit"] > 0 and r["precision"] >= PRECISION_TARGET]
    if ok:
        return max(ok, key=lambda r: (r["kept"], r["min_iou"] + r["min_score"])), True
    # Dự phòng: precision cao nhất, rồi giữ nhiều nhất
    return max(rows, key=lambda r: (r["precision"], r["kept"])), False


def bootstrap(rows: list[dict], audit_clean: np.ndarray, chosen: dict, n_boot: int, seed: int) -> dict:
    """Bootstrap trên 60 mẫu kiểm tay."""
    rng = np.random.default_rng(seed)
    keep_aud = np.stack([r["audit_keep"] for r in rows])        # (P, 60)
    retention = np.array([r["kept"] for r in rows])
    strict = np.array([r["min_iou"] + r["min_score"] for r in rows])
    clean = np.asarray(audit_clean).astype(int)
    m = len(clean)
    default_i = next(i for i, r in enumerate(rows) if (r["min_iou"], r["min_score"]) == DEFAULT)
    chosen_i = next(i for i, r in enumerate(rows) if r is chosen)

    prec_chosen, prec_default, picked, picked_true_prec = [], [], [], []
    full_prec = np.array([r["precision"] for r in rows])
    for _ in range(n_boot):
        idx = rng.integers(0, m, size=m)
        kept = keep_aud[:, idx].sum(axis=1)
        clean_kept = (keep_aud[:, idx] & (clean[idx] == 1)).sum(axis=1)
        prec = np.where(kept > 0, clean_kept / np.maximum(kept, 1), 0.0)
        prec_chosen.append(prec[chosen_i])
        prec_default.append(prec[default_i])
        feasible = (kept > 0) & (prec >= PRECISION_TARGET)
        if feasible.any():
            score = np.where(feasible, retention * 1000 + strict, -1.0)
            j = int(np.argmax(score))
        else:
            j = int(np.argmax(prec * 1000 + retention / 1000.0))
        picked.append(j)
        picked_true_prec.append(full_prec[j])

    picked = np.array(picked)
    pi = np.array([rows[j]["min_iou"] for j in picked])
    ps = np.array([rows[j]["min_score"] for j in picked])
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))  # noqa: E731
    return {
        "chosen_precision_ci": q(prec_chosen), "default_precision_ci": q(prec_default),
        "chosen_precision_below_target": float(np.mean(np.array(prec_chosen) < PRECISION_TARGET)),
        "picked_min_iou_ci": q(pi), "picked_min_score_ci": q(ps),
        "picked_same_as_chosen": float(np.mean(picked == chosen_i)),
        "picked_retention_ci": q(retention[picked]),
        "picked_full_audit_precision_ci": q(picked_true_prec),
    }


def cp5(pack, min_iou: float, min_score: float) -> dict:
    """Chạy lại các bước CP2 -> CP5 của run.py với cặp ngưỡng cho trước."""
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    keep, rep = label_trust.filter_label_trust(G, min_iou, min_score, 0)
    gen_keep, _ = curation.dedup_and_decontaminate(G["emb"], keep, X_va)
    sX, sy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gap = sim_adapt.estimate_real_gap(sX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(sX, gap, seed=12)
    cur_X = np.vstack([G["emb"][gen_keep], sim_dr])
    cur_y = np.concatenate([G["label"][gen_keep], sy])

    sweep = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        head = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, head.predict_proba(X_va), sl_va)
        sweep.append({
            "alpha": a,
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
        })
    sel = mixing.select_mix_ratio(sweep, max_day_drop=MAX_DAY_DROP)
    at = {r["alpha"]: r for r in sweep}
    return {
        "gen_after_trust": int(rep["kept"]), "gen_curated": int(np.sum(gen_keep)),
        "alpha_star": sel["selected_alpha"], "nr_recall_star": sel["selected_night_rain_recall"],
        "dc_f1_star": sel["selected_day_clear_f1"],
        "nr_recall_a0": at[0.0]["night_rain_recall"], "nr_recall_a30": at[0.30]["night_rain_recall"],
        "dc_f1_a30": at[0.30]["day_clear_f1"],
        "n_nr_val": int(np.sum(sl_va == 3)),
    }


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="ST1: hiệu chỉnh ngưỡng Label Trust từ tập kiểm tay")
    ap.add_argument("--data", default=str(LAB / "data" / "my_data"), help="thư mục gói dữ liệu (mặc định data/my_data)")
    ap.add_argument("--boot", type=int, default=2000, help="số lần bootstrap")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    pack = load_pack(Path(args.data))
    gen = pack.gen
    n_audit = int(np.sum(gen["audit_mask"]))
    print(f"Gói dữ liệu: {args.data}  (MSHV {pack.meta.get('mshv')}) · gen_pool = {len(gen['label'])} · kiểm tay = {n_audit}"
          f" ({int(np.sum(gen['audit_is_clean'] == 0))} mẫu bẩn)")

    rows = scan_grid(gen)
    chosen, reached = pick(rows)
    default = next(r for r in rows if (r["min_iou"], r["min_score"]) == DEFAULT)
    n_ok = sum(1 for r in rows if r["kept_in_audit"] > 0 and r["precision"] >= PRECISION_TARGET)
    print(f"\n[1] Lưới {len(GRID)}x{len(GRID)} = {len(rows)} cặp; {n_ok} cặp đạt precision >= {PRECISION_TARGET}")
    kept_all = [r["kept"] for r in rows]
    n_masks = len({r["audit_keep"].tobytes() for r in rows})
    print(f"    Số mẫu giữ trên toàn lưới: {min(kept_all)} – {max(kept_all)} ({len(set(kept_all))} giá trị khác nhau); "
          f"{n_masks} mặt nạ giữ khác nhau trên tập kiểm tay")
    if not reached:
        print(f"    CẢNH BÁO: không cặp nào đạt {PRECISION_TARGET}; dùng cặp có precision cao nhất.")
    fmt = "    {name:8s} min_iou={mi:.2f} min_score={ms:.2f}  giữ {kept:3d}/{tot} ({ret:5.1%})  precision kiểm tay={p:.3f} ({ka} mẫu)  dirty_rejection={dr:.3f}"
    for name, r in (("mặc định", default), ("đã chỉnh", chosen)):
        print(fmt.format(name=name, mi=r["min_iou"], ms=r["min_score"], kept=r["kept"], tot=len(gen["label"]),
                         ret=r["retention"], p=r["precision"], ka=r["kept_in_audit"], dr=r["dirty_rejection"]))
    same_keep = np.array_equal(default["audit_keep"], chosen["audit_keep"])
    print(f"    Hai cặp cho cùng mặt nạ giữ trên tập kiểm tay: {same_keep}")

    bs = bootstrap(rows, gen["audit_is_clean"], chosen, args.boot, args.seed)
    print(f"\n[2] Bootstrap {args.boot} lần trên {n_audit} mẫu kiểm tay (khoảng 2.5%–97.5%)")
    print(f"    precision cặp đã chỉnh : {bs['chosen_precision_ci'][0]:.3f} – {bs['chosen_precision_ci'][1]:.3f}"
          f"  (tỷ lệ lần < {PRECISION_TARGET}: {bs['chosen_precision_below_target']:.1%})")
    print(f"    precision cặp mặc định : {bs['default_precision_ci'][0]:.3f} – {bs['default_precision_ci'][1]:.3f}")
    print(f"    cặp được chọn lại      : min_iou {bs['picked_min_iou_ci'][0]:.2f}–{bs['picked_min_iou_ci'][1]:.2f}, "
          f"min_score {bs['picked_min_score_ci'][0]:.2f}–{bs['picked_min_score_ci'][1]:.2f}; "
          f"trùng cặp gốc {bs['picked_same_as_chosen']:.1%}")
    print(f"    số mẫu giữ của cặp chọn lại: {bs['picked_retention_ci'][0]:.0f} – {bs['picked_retention_ci'][1]:.0f}; "
          f"precision của chúng trên toàn tập kiểm tay: {bs['picked_full_audit_precision_ci'][0]:.3f} – {bs['picked_full_audit_precision_ci'][1]:.3f}")

    print("\n[3] Ảnh hưởng lên CP5 (cùng pipeline `run.py all`, max_day_drop = 0.04)")
    out = {}
    for name, r in (("mặc định", default), ("đã chỉnh", chosen)):
        out[name] = cp5(pack, r["min_iou"], r["min_score"])
        o = out[name]
        print(f"    {name:8s} gen sau trust={o['gen_after_trust']:3d} sau khử trùng={o['gen_curated']:3d} | "
              f"α*={o['alpha_star']:.2f}: Recall đêm mưa={o['nr_recall_star']:.3f}, F1 ban ngày={o['dc_f1_star']:.3f} | "
              f"α=0.30: Recall đêm mưa={o['nr_recall_a30']:.3f}, F1 ban ngày={o['dc_f1_a30']:.3f}")
    d = out["đã chỉnh"]["nr_recall_star"] - out["mặc định"]["nr_recall_star"]
    d30 = out["đã chỉnh"]["nr_recall_a30"] - out["mặc định"]["nr_recall_a30"]
    n_nr = out["mặc định"]["n_nr_val"]
    print(f"    Thay đổi Recall đêm mưa: tại α* {d:+.3f} ({d * n_nr:+.1f} mẫu), tại α=0.30 {d30:+.3f}; lát đêm mưa chỉ có {n_nr} mẫu")
    return 0


if __name__ == "__main__":
    sys.exit(main())
