"""Draw the project flow diagram for the consolidated report. Logs to runs/.

    .venvs/core/Scripts/python.exe research/scripts/31_report_flow.py

Output: research/analysis/figures/REPORT_flow.png (data -> split -> training -> inference -> selector / labels ->
evaluation -> gate N -> N+1). The selector branch never sees GT or R; GT and R only build the labels that
score the selector (research/docs/preregistration.md).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from hardsel.utils import RunContext, get_paths  # noqa: E402

# one fill per role, text always in ink colours
ROLE = {
    "data": ("#E8EEF7", "#4A6FA5"),
    "train": ("#E9F3EC", "#3E7B50"),
    "infer": ("#F1ECF7", "#6B4FA0"),
    "select": ("#FFF4E0", "#B7791F"),
    "label": ("#F7E9E9", "#A33B3B"),
    "eval": ("#EDEDED", "#444444"),
}
INK, INK2 = "#1F2328", "#57606A"


def box(ax, x, y, w, h, title, body, role, fs=10.5):
    fill, edge = ROLE[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=fill, ec=edge, lw=1.6))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=fs, weight="bold", color=INK)
    if body:
        ax.text(x + w / 2, y + h - 4.6, body, ha="center", va="top", fontsize=fs - 1.6, color=INK2,
                linespacing=1.35)
    return (x, y, w, h)


def arrow(ax, p, q, style="-|>", ls="-", color=INK2, rad=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def bottom(b):
    return (b[0] + b[2] / 2, b[1])


def top(b):
    return (b[0] + b[2] / 2, b[1] + b[3])


def main() -> None:
    with RunContext("report_flow", config={}, tag="report") as run:
        fig, ax = plt.subplots(figsize=(14, 17.5))
        ax.set_xlim(-9, 100)
        ax.set_ylim(-4, 132.5)
        ax.axis("off")

        b_src = box(ax, 25, 121, 50, 9, "1. BDD100K (mirror chính thức dl.yf.io)",
                    "80.000 ảnh train + val, nhãn bản 2018; official test không dùng", "data")
        b_prep = box(ax, 25, 108.5, 50, 9, "2. Chuẩn hoá nhãn",
                     "10 lớp → COCO; GT hợp lệ = hộp ≥ 32×32 px", "data")
        b_split = box(ax, 20, 96, 60, 9, "3. Chia split theo NHÓM (E0, D7)",
                      "nhóm = cùng phiên ghi hoặc ảnh gần trùng (pHash ≤ 4) → 0 cặp rò rỉ", "data")
        sw, sy, sh = 17.2, 84, 8
        names = [("L0", "3.024 ảnh\ntrain ủy ban"), ("Pool", "46.952 ảnh\nkho cần chọn"),
                 ("V", "2.018 ảnh\nhiệu chỉnh"), ("T", "7.943 ảnh\nbáo cáo mAP"),
                 ("R_train", "20.024 ảnh\ntrain R")]
        sb = {}
        for i, (n, d) in enumerate(names):
            sb[n] = box(ax, 3 + i * (sw + 2.2), sy, sw, sh, n, d, "data", fs=10.5)
        b_cmt = box(ax, 2, 67, 44, 12, "4a. Ủy ban (train trên L0)",
                    "M1 RF-DETR-M · M2 Faster R-CNN v2\nM3 YOLOX-m · M4 D-FINE-M (đang train)\n"
                    "thêm dần theo cổng: N = 2 → 3 → 4", "train")
        b_ref = box(ax, 54, 67, 44, 12, "4b. Detector tham chiếu R",
                    "RF-DETR-L, train trên R_train (Kaggle 2×T4)\nmạnh hơn ủy ban; CHỈ dùng để tạo nhãn\n"
                    "không bao giờ là thành viên ủy ban", "train")
        b_inf = box(ax, 15, 53, 70, 9.5, "5. Suy luận một lần → cache dự đoán",
                    "mọi model × Pool / V / T × (ảnh gốc, ảnh lật ngang); box + vector xác suất 10 lớp",
                    "infer")
        # selector branch (left) vs. label branch (right)
        ax.add_patch(FancyBboxPatch((1, 21.5), 49, 28.5, boxstyle="round,pad=0.3,rounding_size=1.5",
                                    fc="none", ec=ROLE["select"][1], lw=1.2, ls="--"))
        ax.text(2.5, 48.8, "BỘ CHỌN: không thấy GT, không thấy R", fontsize=9.5, color=ROLE["select"][1],
                weight="bold", va="top")
        b_cal = box(ax, 3, 36.5, 45, 9.5, "6. Hiệu chỉnh trên V",
                    "mỗi model: (T, b) theo NLL; ngưỡng τ tối ưu F1\n→ mọi model về cùng thang xác suất",
                    "select")
        b_score = box(ax, 3, 23, 45, 10.5, "7. Chấm điểm từng ảnh Pool",
                      "S_cmt = bất đồng (JSD + vị trí), top-5 mean\nphương án A/B/C · S_total · S_TTA (lật)\n"
                      "baseline: BoxCnt, S1 margin, Random", "select")
        ax.add_patch(FancyBboxPatch((52, 21.5), 47, 28.5, boxstyle="round,pad=0.3,rounding_size=1.5",
                                    fc="none", ec=ROLE["label"][1], lw=1.2, ls="--"))
        ax.text(53.5, 48.8, "CHỈ ĐỂ CHẤM ĐIỂM: dùng GT + R", fontsize=9.5, color=ROLE["label"][1],
                weight="bold", va="top")
        b_lab = box(ax, 54, 23, 43, 23, "8. Nhãn \"ảnh khó\" trên Pool",
                    "H_ref (chính): R sót > 3 GT hợp lệ\n→ p = 7,44% (3.492 ảnh)\n\n"
                    "W: số thành viên ủy ban sai (E2b)\nH_struct: lớp hiếm / đêm + thời tiết xấu /\n"
                    "rất đông vật thể (không cần model)", "label")
        b_eval = box(ax, 10, 8, 80, 10, "9. Đánh giá (preregistration)",
                     "E2 lift@1000, AUROC, bootstrap 1.000 lần · E1 kiểm nhãn · E2b lỗi thật, vùng mù\n"
                     "E3 khống chế mật độ · E4 ablation công thức · E4N mọi tập con thành viên, Shapley",
                     "eval")
        b_gate = box(ax, 30, -1.5, 40, 7, "10. Cổng N → N+1",
                     "vùng mù đủ lớn + đủ GPU-giờ + lợi ích biên > nhiễu", "eval", fs=10)

        arrow(ax, bottom(b_src), top(b_prep))
        arrow(ax, bottom(b_prep), top(b_split))
        bus = b_split[1] - 3.5  # one bus line from the split step to the five splits
        xs = [top(sb[n])[0] for n in sb]
        ax.plot([50, 50], [b_split[1], bus], color=INK2, lw=1.4)
        ax.plot([min(xs), max(xs)], [bus, bus], color=INK2, lw=1.4)
        for x in xs:
            arrow(ax, (x, bus), (x, sy + sh))
        arrow(ax, bottom(sb["L0"]), (sb["L0"][0] + sw / 2, b_cmt[1] + b_cmt[3]))
        arrow(ax, bottom(sb["R_train"]), (top(sb["R_train"])[0], b_ref[1] + b_ref[3]))
        arrow(ax, bottom(b_cmt), (35, b_inf[1] + b_inf[3]))
        arrow(ax, bottom(b_ref), (65, b_inf[1] + b_inf[3]))
        arrow(ax, (30, b_inf[1]), top(b_cal))
        arrow(ax, bottom(b_cal), top(b_score))
        arrow(ax, (72, b_inf[1]), top(b_lab))
        arrow(ax, bottom(b_score), (30, b_eval[1] + b_eval[3]))
        arrow(ax, bottom(b_lab), (72, b_eval[1] + b_eval[3]))
        arrow(ax, bottom(b_eval), top(b_gate))
        # gate loop: open -> add a member and retrain/re-evaluate
        g = ROLE["train"][1]
        ax.plot([b_gate[0], -6, -6], [b_gate[1] + 3.5, b_gate[1] + 3.5, b_cmt[1] + 6], color=g, lw=1.8)
        arrow(ax, (-6, b_cmt[1] + 6), (b_cmt[0], b_cmt[1] + 6), color=g, lw=1.8)
        ax.text(-5.2, 36, "cổng mở → thêm thành viên (N=2→3: M3; N=3→4: M4), lặp lại bước 4a–9",
                fontsize=8.5, color=g, rotation=90, ha="left", va="center")
        ax.text(b_gate[0] + b_gate[2] + 1.5, b_gate[1] + 3.5, "cổng đóng → P6\n(so sánh cùng chi phí)",
                fontsize=8.5, color=INK2, va="center")
        ax.text(50, 131.5, "Luồng thí nghiệm: chọn ảnh khó bằng bất đồng của ủy ban detector (BDD100K)",
                ha="center", va="bottom", fontsize=13.5, weight="bold", color=INK)
        out = get_paths()["analysis"] / "figures" / "REPORT_flow.png"
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
        run.log.info("wrote %s", out)
        run.main_metric = str(out)


if __name__ == "__main__":
    main()
