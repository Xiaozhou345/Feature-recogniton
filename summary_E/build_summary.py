"""成员 E:汇总三个模型的训练结果,生成对比图表与 Excel 总表。

只读取仓库里已有的日志/评测 CSV 与 tuning_log.xlsx,不重新训练。
运行:python summary_E/build_summary.py   (在仓库根目录执行)
输出:summary_E/figures/*.png、summary_E/三模型对比总表.xlsx
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "summary_E")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

for name in ("Microsoft YaHei", "SimHei", "SimSun"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [name]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 160

MODELS = {
    "M1": "模型1 ResNet50-SFPN",
    "M2": "模型2 VGG16-UNet",
    "M3": "模型3 MobileNetV3-SFPN",
}
COLOR = {"M1": "#4C78A8", "M2": "#E45756", "M3": "#54A24B"}
CLASSES = ["Background", "Building", "Road", "Water", "Wasteland", "Forest", "Farmland"]
CLASS_CN = ["背景", "建筑物", "道路", "水域", "荒地", "森林", "农田"]

P = lambda *a: os.path.join(ROOT, *a)
FORMAL_LOG = {
    # 模型 1 以 C 最终交付的 6e-4 正式训练为准(见 model1_v2_handoff/README.md);
    # r50_original_v2_final_log.csv 是 3e-4 旧版对照,不再作为正式结果
    "M1": P("model1_v2_handoff", "r50_original_v2_lr6e4_final_log.csv"),
    "M2": P("model2_report", "model2_weights", "vgg_d_final_log.csv"),
    "M3": P("model3_weights", "m3_formal_c03_log.csv"),
}
TEST_CSV = {
    "M1": P("model1_v2_handoff", "r50_original_v2_lr6e4_final_test.csv"),
    "M2": P("model2_report", "model2_weights", "vgg_d_final_test_eval.csv"),
    "M3": P("model3_results", "eval_test", "m3_formal_c03_test_eval.csv"),
}
# 模型 1 原版 v2 的三档学习率短训(原版结构,末段解冻 + 增强,8 轮固定 lr)
M1_LR_SEARCH = {
    1e-4: P("model1_v2_handoff", "r50_original_v2_lr1e4_8e_log.csv"),
    3e-4: P("model1_v2_handoff", "r50_original_v2_8e_log.csv"),
    6e-4: P("model1_v2_handoff", "r50_original_v2_lr6e4_8e_log.csv"),
}
# 参数量/权重大小:M2、M3 来自各自报告;M1 为原版实测 8,816,983 参数、权重 35,292,106 字节
SCALE = {
    "M1": dict(params_M=8.82, size_MB=33.66, src="model1_v2_handoff/README.md"),
    "M2": dict(params_M=24.97, size_MB=99.9, src="模型2报告"),
    "M3": dict(params_M=3.14, size_MB=12.6, src="模型3报告"),
}


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


# ---------------------------------------------------------------- 读取数据
def load_tuning():
    df = pd.read_excel(P("tuning_log.xlsx"), sheet_name=0)
    df.columns = ["模型名称", "配置编号", "负责人", "学习率", "优化器", "损失函数", "激活函数",
                  "epoch数", "val_mIoU", "val_PA", "val_loss", "训练时长(分钟)", "运行平台", "备注"]
    df["model"] = df["配置编号"].str[:2]
    return df


def load_formal():
    return {k: pd.read_csv(v) for k, v in FORMAL_LOG.items()}


def load_test():
    out = {}
    for k, v in TEST_CSV.items():
        d = pd.read_csv(v, encoding="utf-8-sig").set_index("metric")["value"]
        rec = {"PA": d["PA"], "mIoU": d["mIoU"]}
        for c in CLASSES:
            iou, p, r = d[f"IoU_{c}"], d[f"P_{c}"], d[f"R_{c}"]
            rec[f"IoU_{c}"], rec[f"P_{c}"], rec[f"R_{c}"] = iou, p, r
            # 逐类 Dice 即 F1 = 2PR/(P+R);M1 的 CSV 没有 Dice 列,统一用此式计算
            rec[f"Dice_{c}"] = 2 * p * r / (p + r)
        out[k] = rec
    return out


tuning = load_tuning()
formal = load_formal()
test = load_test()

best_short = {k: tuning[tuning.model == k]["val_mIoU"].max() for k in MODELS}
best_formal = {k: formal[k]["val_mIoU"].max() for k in MODELS}
best_ep = {k: int(formal[k]["val_mIoU"].idxmax()) + 1 for k in MODELS}

# ---------------------------------------------------------------- 图1 短训排名
fig, ax = plt.subplots(figsize=(9, 6.2))
d = tuning.sort_values("val_mIoU")
labels = [f"{r.配置编号}  {r.优化器} lr={r.学习率:g} {r.损失函数} {r.激活函数}" for r in d.itertuples()]
bars = ax.barh(labels, d["val_mIoU"] * 100, color=[COLOR[m] for m in d["model"]])
for b, v in zip(bars, d["val_mIoU"]):
    ax.text(v * 100 + 0.3, b.get_y() + b.get_height() / 2, f"{v*100:.2f}", va="center", fontsize=8)
ax.set_xlabel("短训最优 val mIoU (%)")
ax.set_title("16 组短训对照(骨干冻结,8 epoch)按 val mIoU 排序")
ax.set_xlim(0, 58)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOR[k]) for k in MODELS],
          labels=[MODELS[k] for k in MODELS], loc="lower right", fontsize=8)
ax.text(0.01, -0.12, "注:模型1 的 4 组短训使用「浅层跳连变体」结构,与其正式训练的原版结构不同,跨模型比较需谨慎。",
        transform=ax.transAxes, fontsize=8, color="#555")
save(fig, "fig1_short_ranking_all.png")

# ---------------------------------------------------------------- 图2 学习率搜索
fig, ax = plt.subplots(figsize=(7.8, 4.8))
base = tuning[(tuning["优化器"] == "adamw") & (tuning["损失函数"] == "dice") & (tuning["激活函数"] == "relu6")]
for k in MODELS:
    s = base[base.model == k].sort_values("学习率")
    ax.plot(s["学习率"], s["val_mIoU"] * 100, "o-", color=COLOR[k], label=MODELS[k] + "(短训,骨干冻结)")
    for x, y in zip(s["学习率"], s["val_mIoU"] * 100):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
m1_lr = {}
for lr, p in M1_LR_SEARCH.items():
    lg = pd.read_csv(p)
    m1_lr[lr] = (lg["val_mIoU"].max(), int(lg["val_mIoU"].idxmax()) + 1)
ax.plot(list(m1_lr), [v[0] * 100 for v in m1_lr.values()], "s--", color=COLOR["M1"], alpha=0.85,
        label="模型1 原版 v2(末段解冻+增强,8 轮)")
for lr, (v, ep) in m1_lr.items():
    ax.annotate(f"{v*100:.2f}", (lr, v * 100), textcoords="offset points", xytext=(0, -13),
                ha="center", fontsize=8, color=COLOR["M1"])
ax.set_xscale("log")
ax.set_xlabel("初始学习率 (AdamW + Dice + ReLU6)")
ax.set_ylabel("8 轮内最佳 val mIoU (%)")
ax.set_title("学习率搜索对比")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, loc="lower right")
save(fig, "fig2_lr_search.png")

# ---------------------------------------------------------------- 图3 损失/激活/优化器消融(相对各模型 baseline)
rows = []
for k in MODELS:
    t = tuning[tuning.model == k].set_index("配置编号")
    b = t.loc[f"{k}-01", "val_mIoU"]
    for cid, r in t.iterrows():
        if cid == f"{k}-01":
            continue
        rows.append((k, cid, r["优化器"], r["损失函数"], r["激活函数"], r["学习率"], (r["val_mIoU"] - b) * 100))
abl = pd.DataFrame(rows, columns=["model", "cid", "opt", "loss", "act", "lr", "delta"])
fig, ax = plt.subplots(figsize=(9, 5.6))
abl = abl.iloc[::-1]
ax.barh([f"{r.cid}  {r.opt} lr={r.lr:g} {r.loss} {r.act}" for r in abl.itertuples()], abl["delta"],
        color=[COLOR[m] for m in abl["model"]])
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("相对本模型 baseline(第 01 组)的 val mIoU 变化 (百分点)")
ax.set_title("各配置相对 baseline 的增减")
save(fig, "fig3_delta_vs_baseline.png")

# ---------------------------------------------------------------- 图4 正式训练曲线
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for k in MODELS:
    f = formal[k]
    axes[0].plot(f.epoch, f.val_mIoU * 100, color=COLOR[k], label=MODELS[k])
    axes[0].scatter([best_ep[k]], [best_formal[k] * 100], color=COLOR[k], s=60, marker="*", zorder=5)
    axes[1].plot(f.epoch, f.train_loss, color=COLOR[k], label=MODELS[k])
    axes[2].plot(f.epoch, f.val_loss, color=COLOR[k], label=MODELS[k])
axes[0].set_title("验证集 mIoU(★ 为最优轮)")
axes[0].set_ylabel("val mIoU (%)")
axes[1].set_title("训练 loss(Dice)")
axes[2].set_title("验证 loss(Dice)")
for a in axes:
    a.set_xlabel("epoch")
    a.grid(alpha=0.3)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.06))
save(fig, "fig4_formal_curves.png")

# ---------------------------------------------------------------- 图5 总体指标
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ks = list(MODELS)
x = np.arange(len(ks))
w = 0.36
axes[0].bar(x - w / 2, [test[k]["mIoU"] * 100 for k in ks], w, label="test mIoU", color=[COLOR[k] for k in ks])
axes[0].bar(x + w / 2, [test[k]["PA"] * 100 for k in ks], w, label="test PA", color=[COLOR[k] for k in ks], alpha=0.45)
for i, k in enumerate(ks):
    axes[0].text(i - w / 2, test[k]["mIoU"] * 100 + 0.6, f"{test[k]['mIoU']*100:.2f}", ha="center", fontsize=8)
    axes[0].text(i + w / 2, test[k]["PA"] * 100 + 0.6, f"{test[k]['PA']*100:.2f}", ha="center", fontsize=8)
axes[0].set_xticks(x, [MODELS[k].replace(" ", "\n", 1) for k in ks], fontsize=8)
axes[0].set_ylim(0, 85)
axes[0].set_title("独立测试集:mIoU(深色)与 PA(浅色)")
axes[0].grid(axis="y", alpha=0.3)

axes[1].bar(x - w / 2, [best_short[k] * 100 for k in ks], w, label="短训最优 val mIoU(骨干冻结)", color="#BBBBBB")
axes[1].bar(x + w / 2, [best_formal[k] * 100 for k in ks], w, label="正式训练最优 val mIoU(末段解冻+增强)",
            color=[COLOR[k] for k in ks])
for i, k in enumerate(ks):
    axes[1].text(i - w / 2, best_short[k] * 100 + 0.6, f"{best_short[k]*100:.1f}", ha="center", fontsize=8)
    axes[1].text(i + w / 2, best_formal[k] * 100 + 0.6, f"{best_formal[k]*100:.1f}", ha="center", fontsize=8)
axes[1].set_xticks(x, [MODELS[k].replace(" ", "\n", 1) for k in ks], fontsize=8)
axes[1].set_ylim(0, 70)
axes[1].set_title("短训 → 正式训练的 val mIoU 提升")
axes[1].legend(fontsize=7, loc="upper left")
axes[1].grid(axis="y", alpha=0.3)
axes[1].text(0.0, -0.22, "注:模型1 的短训为「浅层跳连变体」,与正式训练的原版结构不同,其提升幅度被高估。",
             transform=axes[1].transAxes, fontsize=7, color="#555")
save(fig, "fig5_overall_metrics.png")

# ---------------------------------------------------------------- 图6 逐类 IoU / P / R
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=False)
for ax, (key, title) in zip(axes, [("IoU", "各类别 IoU (%)"), ("P", "各类别 Precision (%)"), ("R", "各类别 Recall (%)")]):
    w = 0.26
    xs = np.arange(len(CLASSES))
    for i, k in enumerate(MODELS):
        vals = [test[k][f"{key}_{c}"] * 100 for c in CLASSES]
        ax.bar(xs + (i - 1) * w, vals, w, color=COLOR[k], label=MODELS[k])
    ax.set_xticks(xs, CLASS_CN, fontsize=9)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 100)
axes[0].legend(fontsize=7, loc="upper left")
save(fig, "fig6_per_class.png")

# ---------------------------------------------------------------- 图7 逐类 IoU 热力图 + 模型间差值
fig, ax = plt.subplots(figsize=(8.5, 3.6))
mat = np.array([[test[k][f"IoU_{c}"] * 100 for c in CLASSES] for k in MODELS])
im = ax.imshow(mat, cmap="YlGnBu", vmin=20, vmax=75)
ax.set_xticks(range(7), CLASS_CN)
ax.set_yticks(range(3), [MODELS[k] for k in MODELS], fontsize=8)
for i in range(3):
    for j in range(7):
        ax.text(j, i, f"{mat[i,j]:.1f}", ha="center", va="center", fontsize=9,
                color="white" if mat[i, j] > 55 else "black")
ax.set_title("测试集逐类 IoU (%)")
fig.colorbar(im, ax=ax, fraction=0.03)
save(fig, "fig7_iou_heatmap.png")

# ---------------------------------------------------------------- 图8 规模-精度
fig, ax = plt.subplots(figsize=(6.5, 4.6))
for k in MODELS:
    ax.scatter(SCALE[k]["params_M"], test[k]["mIoU"] * 100, s=SCALE[k]["size_MB"] * 8, color=COLOR[k], alpha=0.7)
    ax.annotate(f"{MODELS[k]}\n{SCALE[k]['params_M']}M 参数 / {SCALE[k]['size_MB']}MB",
                (SCALE[k]["params_M"], test[k]["mIoU"] * 100), textcoords="offset points", xytext=(10, -26), fontsize=8)
ax.set_xlabel("参数量 (M)")
ax.set_ylabel("测试集 mIoU (%)")
ax.set_title("模型规模与精度(气泡面积 ∝ 权重文件大小)")
ax.set_xlim(0, 33)
ax.set_ylim(44, 60)
ax.grid(alpha=0.3)
save(fig, "fig8_scale_vs_miou.png")

# ---------------------------------------------------------------- 图9 三模型混淆矩阵
CONF = {
    "M1": P("model1_v2_handoff", "r50_original_v2_lr6e4_final_test_confusion.csv"),
    "M2": P("model2_report", "model2_weights", "vgg_d_final_test_eval_confusion.csv"),
    "M3": P("model3_results", "eval_test", "m3_formal_c03_test_eval_confusion.csv"),
}
MIOU_TXT = {"M1": "51.22%", "M2": "55.76%", "M3": "48.12%"}
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
for ax, k in zip(axes, MODELS):
    conf = np.loadtxt(CONF[k], delimiter=",", skiprows=1)
    cn = conf / conf.sum(axis=1, keepdims=True) * 100
    im = ax.imshow(cn, cmap="Blues", vmin=0, vmax=85)
    ax.set_xticks(range(7), CLASS_CN, fontsize=8)
    ax.set_yticks(range(7), CLASS_CN, fontsize=8)
    ax.set_xlabel("预测类别", fontsize=8)
    ax.set_ylabel("真实类别", fontsize=8)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{cn[i,j]:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if cn[i, j] > 45 else "black")
    ax.set_title(f"{MODELS[k]}\n测试 mIoU {MIOU_TXT[k]}(行归一化,%)", fontsize=9)
fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
save(fig, "fig9_confusion_matrix.png")

# ---------------------------------------------------------------- 图10 训练耗时与每轮耗时
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
tot = [formal[k]["epoch_seconds"].sum() / 3600 for k in MODELS]
axes[0].bar([MODELS[k].split(" ")[0] for k in MODELS], tot, color=[COLOR[k] for k in MODELS])
for i, v in enumerate(tot):
    axes[0].text(i, v + 0.2, f"{v:.2f} h", ha="center")
axes[0].set_title("正式训练总耗时(M3 为 CPU,M1/M2 为 GPU,不可直接比较)", fontsize=9)
axes[0].set_ylabel("小时")
for k in MODELS:
    axes[1].plot(formal[k].epoch, formal[k].epoch_seconds, color=COLOR[k], label=MODELS[k])
axes[1].set_yscale("log")
axes[1].set_title("每轮耗时(对数轴)")
axes[1].set_xlabel("epoch")
axes[1].legend(fontsize=7)
save(fig, "fig10_training_time.png")

# ---------------------------------------------------------------- Excel 总表
overall = pd.DataFrame([{
    "模型": MODELS[k],
    "负责人": {"M1": "C", "M2": "D", "M3": "E"}[k],
    "短训最优 val mIoU(%)": round(best_short[k] * 100, 2),
    "正式训练轮数": len(formal[k]),
    "最优轮": best_ep[k],
    "正式训练最优 val mIoU(%)": round(best_formal[k] * 100, 2),
    "测试集 mIoU(%)": round(test[k]["mIoU"] * 100, 2),
    "测试集 PA(%)": round(test[k]["PA"] * 100, 2),
    "测试集 macro-Precision(%)": round(np.mean([test[k][f"P_{c}"] for c in CLASSES]) * 100, 2),
    "测试集 macro-Recall(%)": round(np.mean([test[k][f"R_{c}"] for c in CLASSES]) * 100, 2),
    "测试集 macro-Dice(%)": round(np.mean([test[k][f"Dice_{c}"] for c in CLASSES]) * 100, 2),
    "参数量(M)": SCALE[k]["params_M"],
    "权重大小(MB)": SCALE[k]["size_MB"],
    "规模数据来源": SCALE[k]["src"],
    "正式训练耗时(小时)": round(formal[k]["epoch_seconds"].sum() / 3600, 2),
    "训练硬件": {"M1": "GPU", "M2": "RTX 4060 Laptop", "M3": "CPU(单进程)"}[k],
} for k in MODELS]).sort_values("测试集 mIoU(%)", ascending=False)
overall.insert(0, "排名", range(1, 4))

perclass = []
for k in MODELS:
    for c, cn_ in zip(CLASSES, CLASS_CN):
        perclass.append({"模型": MODELS[k], "类别": cn_, "IoU(%)": round(test[k][f"IoU_{c}"] * 100, 2),
                         "Precision(%)": round(test[k][f"P_{c}"] * 100, 2), "Recall(%)": round(test[k][f"R_{c}"] * 100, 2),
                         "Dice(%)": round(test[k][f"Dice_{c}"] * 100, 2)})
perclass = pd.DataFrame(perclass)

formal_all = pd.concat([f.assign(模型=MODELS[k]) for k, f in formal.items()])
short_all = tuning.drop(columns=["model"])
m1lr = pd.DataFrame([{
    "基础学习率": lr,
    "骨干末段学习率": lr * 0.1,
    "8 轮内最佳轮次": ep,
    "8 轮内最佳 val mIoU(%)": round(v * 100, 2),
} for lr, (v, ep) in sorted(m1_lr.items())])

with pd.ExcelWriter(os.path.join(OUT, "三模型对比总表.xlsx"), engine="openpyxl") as xw:
    overall.to_excel(xw, sheet_name="三模型总览", index=False)
    perclass.to_excel(xw, sheet_name="测试集逐类指标", index=False)
    short_all.to_excel(xw, sheet_name="全部短训记录", index=False)
    m1lr.to_excel(xw, sheet_name="模型1原版学习率对照", index=False)
    formal_all.to_excel(xw, sheet_name="正式训练逐轮", index=False)
    for ws in xw.book.worksheets:
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width * 1.6), 60)

print(overall.to_string())
print(perclass.pivot(index="类别", columns="模型", values="IoU(%)").to_string())
