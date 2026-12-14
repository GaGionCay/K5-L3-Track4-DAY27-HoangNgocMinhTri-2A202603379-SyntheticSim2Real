"""ST2 · Tuyển chọn mẫu khó (Hard-Example Curation) ở cùng ngân sách.

Chạy:  python stretch/hard_mining.py [--data data/my_data] [--n-random 20] [--seed 0] [--out stretch/fig_st2_hard_mining.png]

Các bước:
  1. Dựng kho tổng hợp đã làm sạch như `run.py all` (gen_pool qua Label Trust + khử trùng/rò rỉ, cộng sim đã Targeted DR).
  2. Chấm điểm kho đó bằng det-v1 (huấn luyện chỉ trên real_train) và giữ 50 % mẫu có |p − 0.5| nhỏ nhất.
  3. So sánh đường cong trộn theo α giữa: hard-mining 50 %, ngẫu nhiên 50 % (nhiều seed), và toàn kho 100 % (tham chiếu),
     đều qua `make_same_budget_mix` nên tổng trọng số bằng nhau tại mỗi α.

Tất định: mọi ngẫu nhiên đều dùng `np.random.default_rng(seed + i)`. Chỉ dùng NumPy và matplotlib (đã có trong môi trường).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # không mở cửa sổ, chỉ lưu tệp
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lib.io import load_pack  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)  # như run.py
MAX_DAY_DROP = 0.04  # như run.py
KEEP_FRAC = 0.50


def build_pool(pack):
    """Kho tổng hợp đã làm sạch: giống bước CP5 của run.py."""
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_va = R["emb"][hv]
    keep, _ = label_trust.filter_label_trust(G)
    gen_keep, _ = curation.dedup_and_decontaminate(G["emb"], keep, X_va)
    sX, sy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gap = sim_adapt.estimate_real_gap(sX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(sX, gap, seed=12)
    X = np.vstack([G["emb"][gen_keep], sim_dr])
    y = np.concatenate([G["label"][gen_keep], sy])
    return X, y, int(np.sum(gen_keep)), int(len(sy))


def hard_subset(v1_probs: np.ndarray, frac: float) -> np.ndarray:
    """Chỉ số của `frac` mẫu gần biên quyết định nhất (|p − 0.5| nhỏ nhất); hoà thì chỉ số nhỏ trước."""
    k = int(round(len(v1_probs) * frac))
    order = np.lexsort((np.arange(len(v1_probs)), np.abs(v1_probs - 0.5)))
    return np.sort(order[:k])


def random_subset(n: int, frac: float, seed: int) -> np.ndarray:
    k = int(round(n * frac))
    return np.sort(np.random.default_rng(seed).choice(n, size=k, replace=False))


def sweep_for(X_tr, y_tr, X_va, y_va, sl_va, sX, sy) -> list[dict]:
    rows = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, sX, sy, a)
        head = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, head.predict_proba(X_va), sl_va)
        rows.append({
            "alpha": a,
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "night_rain_f1": sm["per_slice"]["night_rain"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "macro_recall": sm["macro_recall"],
            "total_weight": float(np.sum(wm)),
        })
    return rows


def curve(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows], dtype=float)


def plot(res: dict, out_path: Path) -> None:
    """Hai bảng như `plot_mixing_curve` trong lib/plots.py: Recall đêm mưa và ràng buộc F1 ban ngày."""
    alphas = np.array(ALPHAS) * 100
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.1), dpi=130)

    nr_r = np.array([curve(r, "night_rain_recall") for r in res["random"]]) * 100
    ax1.fill_between(alphas, nr_r.min(axis=0), nr_r.max(axis=0), color="#d97706", alpha=0.18,
                     label=f"Ngẫu nhiên 50 % (min–max, {len(nr_r)} seed)")
    ax1.plot(alphas, nr_r.mean(axis=0), "s--", color="#d97706", lw=1.6, label="Ngẫu nhiên 50 % (trung bình)")
    ax1.plot(alphas, curve(res["hard"], "night_rain_recall") * 100, "o-", color="#1f5aa6", lw=2, label="Hard-mining 50 %")
    ax1.plot(alphas, curve(res["full"], "night_rain_recall") * 100, ":", color="#6b7280", lw=1.5, label="Toàn kho 100 % (tham chiếu)")
    ax1.set_xlabel("Tỷ lệ dữ liệu tổng hợp α (%)")
    ax1.set_ylabel("Recall đêm mưa (%)")
    ax1.set_title("ST2 · Hard-mining vs ngẫu nhiên, cùng ngân sách")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7, loc="lower right")

    dc_r = np.array([curve(r, "day_clear_f1") for r in res["random"]]) * 100
    base = curve(res["hard"], "day_clear_f1")[0] * 100
    ax2.fill_between(alphas, dc_r.min(axis=0), dc_r.max(axis=0), color="#d97706", alpha=0.18)
    ax2.plot(alphas, dc_r.mean(axis=0), "s--", color="#d97706", lw=1.6, label="Ngẫu nhiên 50 % (trung bình)")
    ax2.plot(alphas, curve(res["hard"], "day_clear_f1") * 100, "o-", color="#1f5aa6", lw=2, label="Hard-mining 50 %")
    ax2.plot(alphas, curve(res["full"], "day_clear_f1") * 100, ":", color="#6b7280", lw=1.5, label="Toàn kho 100 %")
    ax2.axhline(base - MAX_DAY_DROP * 100, color="#c94a4a", ls="--", lw=1.5,
                label=f"Ngưỡng bảo vệ (−{MAX_DAY_DROP * 100:.1f} điểm %)")
    ax2.set_xlabel("Tỷ lệ dữ liệu tổng hợp α (%)")
    ax2.set_ylabel("F1 ban ngày (%)")
    ax2.set_title("Ràng buộc bảo vệ nhóm ban ngày")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7, loc="lower left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="ST2: hard-example mining 50 % vs ngẫu nhiên 50 % ở cùng ngân sách")
    ap.add_argument("--data", default=str(LAB / "data" / "my_data"))
    ap.add_argument("--n-random", type=int, default=20, help="số seed cho nhánh ngẫu nhiên")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(LAB / "stretch" / "fig_st2_hard_mining.png"))
    args = ap.parse_args(argv)

    pack = load_pack(Path(args.data))
    R = pack.real
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    pool_X, pool_y, n_gen, n_sim = build_pool(pack)
    v1 = train_detector_head(X_tr, y_tr)
    p = v1.predict_proba(pool_X)
    idx_hard = hard_subset(p, KEEP_FRAC)
    print(f"Gói dữ liệu: {args.data} (MSHV {pack.meta.get('mshv')})")
    print(f"[1] Kho tổng hợp đã làm sạch: {len(pool_y)} mẫu = {n_gen} gen + {n_sim} sim (Targeted DR); "
          f"giữ {len(idx_hard)} mẫu ({KEEP_FRAC:.0%})")
    m = np.abs(p - 0.5)
    print(f"    |p − 0.5| của det-v1: trung vị cả kho = {np.median(m):.3f}; "
          f"nhóm hard ≤ {m[idx_hard].max():.3f}; nhóm còn lại ≥ {np.delete(m, idx_hard).min():.3f}")
    print(f"    tỷ lệ nhãn dương: cả kho {pool_y.mean():.2f}, hard {pool_y[idx_hard].mean():.2f}")

    res = {
        "full": sweep_for(X_tr, y_tr, X_va, y_va, sl_va, pool_X, pool_y),
        "hard": sweep_for(X_tr, y_tr, X_va, y_va, sl_va, pool_X[idx_hard], pool_y[idx_hard]),
        "random": [],
    }
    pos_rand = []
    for i in range(args.n_random):
        idx = random_subset(len(pool_y), KEEP_FRAC, args.seed + i)
        pos_rand.append(pool_y[idx].mean())
        res["random"].append(sweep_for(X_tr, y_tr, X_va, y_va, sl_va, pool_X[idx], pool_y[idx]))
    print(f"    tỷ lệ nhãn dương nhóm ngẫu nhiên: {np.mean(pos_rand):.2f} (min {np.min(pos_rand):.2f}, max {np.max(pos_rand):.2f})")

    wt = {k: {round(r["total_weight"], 6) for r in v} for k, v in (("hard", res["hard"]), ("full", res["full"]))}
    assert wt["hard"] == wt["full"], "tổng trọng số phải bằng nhau"
    print(f"    tổng trọng số theo α giống nhau giữa các nhánh: {sorted(wt['hard'])} (= số mẫu thật huấn luyện {len(y_tr)})")

    nr_rand = np.array([curve(r, "night_rain_recall") for r in res["random"]])
    dc_rand = np.array([curve(r, "day_clear_f1") for r in res["random"]])
    print("\n[2] Recall đêm mưa / F1 ban ngày theo α (hard | ngẫu nhiên trung bình [min–max] | toàn kho)")
    print("    α     hard NR  hard DC-F1 | rand NR [min–max]        rand DC-F1 | full NR  full DC-F1")
    for j, a in enumerate(ALPHAS):
        print(f"    {a:4.2f}  {res['hard'][j]['night_rain_recall']:.3f}    {res['hard'][j]['day_clear_f1']:.3f}      | "
              f"{nr_rand[:, j].mean():.3f} [{nr_rand[:, j].min():.3f}–{nr_rand[:, j].max():.3f}]   {dc_rand[:, j].mean():.3f}      | "
              f"{res['full'][j]['night_rain_recall']:.3f}    {res['full'][j]['day_clear_f1']:.3f}")

    sel_h = mixing.select_mix_ratio(res["hard"], max_day_drop=MAX_DAY_DROP)
    sel_f = mixing.select_mix_ratio(res["full"], max_day_drop=MAX_DAY_DROP)
    sel_r = [mixing.select_mix_ratio(r, max_day_drop=MAX_DAY_DROP) for r in res["random"]]
    a_r = np.array([s["selected_alpha"] for s in sel_r])
    nr_sel_r = np.array([s["selected_night_rain_recall"] for s in sel_r])
    print(f"\n[3] Chọn α* (max_day_drop = {MAX_DAY_DROP})")
    print(f"    hard      : α* = {sel_h['selected_alpha']:.2f}, Recall đêm mưa = {sel_h['selected_night_rain_recall']:.3f}, "
          f"F1 ban ngày = {sel_h['selected_day_clear_f1']:.3f}, loại {sel_h['rejected_alphas']}")
    print(f"    ngẫu nhiên: α* trung vị = {np.median(a_r):.2f} (min {a_r.min():.2f}, max {a_r.max():.2f}), "
          f"Recall đêm mưa = {nr_sel_r.mean():.3f} [{nr_sel_r.min():.3f}–{nr_sel_r.max():.3f}]")
    print(f"    toàn kho  : α* = {sel_f['selected_alpha']:.2f}, Recall đêm mưa = {sel_f['selected_night_rain_recall']:.3f}, "
          f"F1 ban ngày = {sel_f['selected_day_clear_f1']:.3f}, loại {sel_f['rejected_alphas']}")

    mid = [j for j, a in enumerate(ALPHAS) if 0.0 < a < 0.85]  # α trung gian, nơi hai nhánh có thể khác nhau
    auc_h = np.mean([res["hard"][j]["night_rain_recall"] for j in mid])
    auc_r = nr_rand[:, mid].mean(axis=1)
    wins = int(np.sum(auc_h > auc_r + 1e-12))
    print(f"\n[4] Recall đêm mưa trung bình qua α trung gian (0.10–0.65): hard = {auc_h:.3f}; "
          f"ngẫu nhiên = {auc_r.mean():.3f} [{auc_r.min():.3f}–{auc_r.max():.3f}]; hard hơn {wins}/{len(auc_r)} seed")
    dc_h = np.mean([res["hard"][j]["day_clear_f1"] for j in mid])
    dc_r_mid = dc_rand[:, mid].mean(axis=1)
    wins_dc = int(np.sum(dc_h > dc_r_mid + 1e-12))
    print(f"    F1 ban ngày trung bình qua α trung gian: hard = {dc_h:.3f}; ngẫu nhiên = {dc_r_mid.mean():.3f} "
          f"[{dc_r_mid.min():.3f}–{dc_r_mid.max():.3f}]; hard hơn {wins_dc}/{len(dc_r_mid)} seed")
    n_nr = int(np.sum(sl_va == 3))
    print(f"    Lát đêm mưa trong kiểm định có {n_nr} mẫu ({n_nr // 2} dương): một mẫu dương ≈ {1 / (n_nr // 2):.3f} Recall")

    plot(res, Path(args.out))
    print(f"\nĐã lưu biểu đồ: {Path(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
