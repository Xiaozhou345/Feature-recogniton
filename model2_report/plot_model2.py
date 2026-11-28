"""
读取 runs/ 下的训练日志与测试集评测结果，生成：
  fig1_short_val_miou.png   短训 4 组 val mIoU 对比曲线
  fig2_formal_training.png  正式训练 loss / val mIoU / val PA 曲线
  fig3_short_ranking.png    短训 4 组最优 val mIoU 排名柱状图
  fig4_test_per_class.png   测试集逐类 IoU / P / R（需先跑 eval.py 生成 _eval.csv）

不调用 plt.show()，直接保存到本脚本同目录的 figures/。
用法：在项目根目录执行  python model2_report/plot_model2.py
"""
import os
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS = os.path.join(ROOT, "runs")
FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)

SHORT = {
    "vgg_d01_log.csv": ("d01  lr=1e-4  AdamW  Dice  ReLU6", "#1f77b4"),
    "vgg_d02_log.csv": ("d02  lr=3e-4  AdamW  Dice  ReLU6", "#d62728"),
    "vgg_d03_log.csv": ("d03  lr=3e-4  AdamW  Dice+WCE(w)  ReLU6", "#2ca02c"),
    "vgg_d04_log.csv": ("d04  lr=3e-4  AdamW  Dice  SiLU", "#ff7f0e"),
}


def read_csv(name):
    rows = []
    with open(os.path.join(RUNS, name), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({k: float(v) for k, v in r.items()})
            except (ValueError, TypeError):
                pass
    return rows


def fig1_short_miou():
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for fn, (label, color) in SHORT.items():
        rows = read_csv(fn)
        ep = [r["epoch"] for r in rows]
        ax.plot(ep, [r["val_mIoU"] * 100 for r in rows], marker="o", label=label, color=color)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val mIoU (%)")
    ax.set_title("模型2 短训 4 组验证集 mIoU 对比（8 epoch，骨干冻结，无调度）")
    ax.set_xticks(range(1, 9))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIG, "fig1_short_val_miou.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[完成]", out)


def fig2_formal():
    rows = read_csv("vgg_d_final_log.csv")
    ep = [r["epoch"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(ep, [r["train_loss"] for r in rows], marker="o", label="train_loss", color="#1f77b4")
    ax1.plot(ep, [r["val_loss"] for r in rows], marker="s", label="val_loss", color="#d62728")
    ax1.axvline(11, color="gray", ls="--", lw=1, alpha=0.7)
    ax1.text(11.1, ax1.get_ylim()[1] * 0.95, "最优 ep11", fontsize=9, color="gray")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss"); ax1.set_title("正式训练 Loss（19/30 epoch 早停）")
    ax1.grid(True, alpha=0.3); ax1.legend()

    ax2.plot(ep, [r["val_mIoU"] * 100 for r in rows], marker="o", label="val mIoU", color="#2ca02c")
    ax2.plot(ep, [r["val_PA"] * 100 for r in rows], marker="s", label="val PA", color="#ff7f0e")
    best = max(rows, key=lambda r: r["val_mIoU"])
    ax2.axvline(best["epoch"], color="gray", ls="--", lw=1, alpha=0.7)
    ax2.scatter([best["epoch"]], [best["val_mIoU"] * 100], color="red", zorder=5,
                label=f"最优 mIoU={best['val_mIoU']*100:.2f}% (ep{int(best['epoch'])})")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("(%)"); ax2.set_title("正式训练验证集指标")
    ax2.grid(True, alpha=0.3); ax2.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIG, "fig2_formal_training.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[完成]", out)


def fig3_ranking():
    names, vals = [], []
    for fn, (label, _) in SHORT.items():
        rows = read_csv(fn)
        best = max(rows, key=lambda r: r["val_mIoU"])
        names.append(label.split("  ")[0])
        vals.append(best["val_mIoU"] * 100)
    order = sorted(range(len(names)), key=lambda i: vals[i], reverse=True)
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(names, vals, color=["#d62728", "#1f77b4", "#ff7f0e", "#2ca02c"][:len(names)])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_ylabel("最优 val mIoU (%)")
    ax.set_title("模型2 短训 4 组最优 val mIoU 排名（取各组最高 epoch）")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIG, "fig3_short_ranking.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[完成]", out)


def fig4_test_per_class():
    csv_path = os.path.join(RUNS, "vgg_d_final_test_eval.csv")
    if not os.path.exists(csv_path):
        print("[跳过] 未找到测试集评测结果:", csv_path)
        return
    data = {}
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            data[r["metric"]] = float(r["value"])
    classes = ["Background", "Building", "Road", "Water", "Wasteland", "Forest", "Farmland"]
    iou = [data[f"IoU_{c}"] * 100 for c in classes]
    p = [data[f"P_{c}"] * 100 for c in classes]
    r = [data[f"R_{c}"] * 100 for c in classes]
    import numpy as np
    x = np.arange(len(classes)); w = 0.27
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, iou, w, label="IoU", color="#1f77b4")
    ax.bar(x, p, w, label="Precision", color="#2ca02c")
    ax.bar(x + w, r, w, label="Recall", color="#ff7f0e")
    ax.set_xticks(x); ax.set_xticklabels(classes, rotation=20)
    ax.set_ylabel("(%)"); ax.set_ylim(0, 100)
    ax.set_title(f"模型2 测试集逐类指标  (mIoU={data['mIoU']*100:.2f}%, PA={data['PA']*100:.2f}%, 无 TTA)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend()
    fig.tight_layout()
    out = os.path.join(FIG, "fig4_test_per_class.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[完成]", out)


if __name__ == "__main__":
    fig1_short_miou()
    fig2_formal()
    fig3_ranking()
    fig4_test_per_class()
