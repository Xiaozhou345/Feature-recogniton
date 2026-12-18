# -*- coding: utf-8 -*-
"""三模型演示界面（tkinter 桌面窗口）

运行：
    python demo_gui.py

窗口顶部四个并列按钮：
    1. ResNet50-SFPN        单模型分割
    2. VGG16-UNet           单模型分割
    3. MobileNetV3-SFPN     单模型分割
    4. 三模型对比（五联图）  原图 | 真值 | 三个模型预测

点任意按钮后在弹出的对话框里选择电脑上任意图片即可演示。
若图片旁边存在同名掩码（自动查找 masks_png / masks 目录），
会自动读取真值、计算 PA 与 mIoU 并画进标题。

不开窗口自检（生成对比图到 demo_results/）：
    python demo_gui.py --test
"""
import os
import sys
import time
import threading

import numpy as np
import paddle
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from models import build_model
from dataset import build_transform
from metrics import CLASS_NAMES_7, SegmentationMetrics

IS_TEST = "--test" in sys.argv

if not IS_TEST:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
else:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------- 配置
CKPTS = {
    "resnet50": os.path.join(ROOT, "model1_v2_handoff", "r50_original_v2_lr6e4_final_best.pth"),
    "vgg16_unet": os.path.join(ROOT, "model2_report", "vgg_d_final_best.pth"),
    "mobilenet_v3": os.path.join(ROOT, "model3_weights", "m3_formal_c03_best.pth"),
}

TITLES = {
    "resnet50": "ResNet50-SFPN",
    "vgg16_unet": "VGG16-UNet",
    "mobilenet_v3": "MobileNetV3-SFPN",
}

SHORT = {
    "resnet50": "ResNet50",
    "vgg16_unet": "VGG16",
    "mobilenet_v3": "MobileNetV3",
}

ORDER = ["resnet50", "vgg16_unet", "mobilenet_v3"]

CLASS_COLORS = np.array([
    [245, 245, 245],  # Background
    [220, 20, 60],    # Building
    [128, 128, 128],  # Road
    [30, 144, 255],   # Water
    [255, 165, 0],    # Wasteland
    [0, 128, 0],      # Forest
    [255, 255, 0],    # Farmland
], dtype=np.uint8)

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
OUT_DIR = os.path.join(ROOT, "demo_results")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_CACHE = {}


# ---------------------------------------------------------------- 模型
def get_model(backbone):
    """按需加载并缓存模型，只读一次权重。"""
    if backbone not in MODEL_CACHE:
        path = CKPTS[backbone]
        ckpt = paddle.load(path)
        cfg = ckpt.get("config", {})
        model = build_model(cfg.get("backbone", backbone), cfg.get("n_classes", 7),
                            pretrained=False, freeze_backbone=False,
                            activation=cfg.get("activation", "relu6"))
        model.set_state_dict(ckpt["model_state_dict"])
        model.eval()
        MODEL_CACHE[backbone] = (model, int(cfg.get("imgsz", 512)))
    return MODEL_CACHE[backbone]


def predict(backbone, img):
    """返回 (预测标签图 [H,W], 推理耗时 ms)。"""
    model, imgsz = get_model(backbone)
    x = build_transform(imgsz)(img.convert("RGB")).unsqueeze(0)
    t = time.time()
    with paddle.no_grad():
        logits = model(x)
    ms = (time.time() - t) * 1000
    pred = paddle.argmax(logits, axis=1).squeeze(0).cpu().numpy()
    return pred, ms, imgsz


# ---------------------------------------------------------------- 掩码
def find_mask(image_path):
    """在图片附近自动寻找同名真值掩码，找不到返回 None。"""
    image_path = os.path.abspath(image_path)
    folder = os.path.dirname(image_path)
    parent = os.path.dirname(folder)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    folder_name = os.path.basename(folder).lower()

    candidates = []
    for suffix in ("_mask.png", "_label.png", "_gt.png"):   # 同目录 demo_mask.png 这类命名
        candidates.append(os.path.join(folder, stem + suffix))
    if "image" in folder_name:
        for alt in ("masks_png", "masks", "mask_png", "labels_png"):
            candidates.append(os.path.join(parent, alt, stem + ".png"))
    for sub in ("masks_png", "masks", "mask_png", "labels_png"):
        candidates.append(os.path.join(folder, sub, stem + ".png"))
    for sub in ("masks_png", "masks"):
        candidates.append(os.path.join(parent, sub, stem + ".png"))

    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def load_mask(mask_path, size):
    """读掩码并统一到 (size,size) 的 0-7 整型标签；不像掩码就返回 None。"""
    arr = np.asarray(Image.open(mask_path))
    if arr.ndim == 3:
        if arr.shape[2] == 3 and not np.allclose(arr[..., 0], arr[..., 1]):
            return None  # 彩色图，不是单通道标签
        arr = arr[..., 0]
    arr = arr.astype(np.int64)
    if arr.max() > 7 or arr.min() < 0:
        return None
    if arr.shape != (size, size):
        arr = np.asarray(Image.fromarray(arr.astype(np.uint8))
                         .resize((size, size), Image.NEAREST)).astype(np.int64)
    return arr


def colorize_gt(mask):
    rgb = np.zeros((*mask.shape, 3), np.uint8)
    valid = (mask > 0) & (mask <= 7)
    rgb[valid] = CLASS_COLORS[mask[valid] - 1]
    return rgb


def score(pred, mask):
    mt = SegmentationMetrics(7)
    mt.update(pred, mask)
    return mt.compute()


def macro(values):
    """忽略 nan（测试图中未出现的类别）求平均。"""
    arr = np.asarray(values, dtype=float)
    return 0.0 if np.all(np.isnan(arr)) else float(np.nanmean(arr))


def fmt(value):
    return "—" if value is None or value != value else f"{value:.4f}"


# ---------------------------------------------------------------- 组图
def make_items(backbones, img, mask):
    """跑一个或多个模型，返回 (面板列表, 标题文字, 逐模型结果)。"""
    items = [("Original", np.asarray(img.convert("RGB")))]
    if mask is not None:
        items.append(("Ground Truth", colorize_gt(mask)))

    records = []
    for backbone in backbones:
        pred, ms, _ = predict(backbone, img)
        items.append((TITLES[backbone], CLASS_COLORS[pred]))
        records.append(dict(backbone=backbone, title=TITLES[backbone], ms=ms,
                            metric=score(pred, mask) if mask is not None else None))

    if mask is not None:
        if len(records) == 1:
            r = records[0]
            head = (f"{r['title']}    PA={r['metric']['PA']:.4f}"
                    f"    mIoU={r['metric']['mIoU']:.4f}")
        else:
            head = "三模型分割结果对比（指标见右侧）"
    else:
        if len(records) == 1:
            head = f"{records[0]['title']}    {records[0]['ms'] / 1000:.1f} s"
        else:
            head = "三模型分割结果对比"
    return items, head, records


def draw(fig, items, suptitle):
    fig.clear()
    n = len(items)
    for i, (title, arr) in enumerate(items):
        ax = fig.add_subplot(1, n, i + 1)
        ax.imshow(arr)
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    handles = [plt_rect(c) for c in CLASS_COLORS]
    fig.legend(handles, CLASS_NAMES_7, loc="lower center", ncol=7,
               fontsize=9, frameon=False)
    fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.11, wspace=0.02)


def plt_rect(color):
    from matplotlib.patches import Rectangle
    return Rectangle((0, 0), 1, 1, facecolor=color / 255.0)


# ---------------------------------------------------------------- 界面
class DemoApp:
    def __init__(self, root):
        self.root = root
        self.busy = False
        self.last_dir = ROOT

        root.title("遥感影像七类地物语义分割 · 三模型演示")
        root.geometry("1420x900")
        root.configure(bg="#F5F6F8")

        tk.Label(root, text="遥感影像七类地物语义分割 · 三模型对比演示",
                 font=("Microsoft YaHei", 16, "bold"), bg="#F5F6F8", pady=10).pack(fill=tk.X)

        bar = tk.Frame(root, bg="#F5F6F8", padx=14, pady=4)
        bar.pack(fill=tk.X)

        specs = [
            ("ResNet50-SFPN", "resnet50"),
            ("VGG16-UNet", "vgg16_unet"),
            ("MobileNetV3-SFPN", "mobilenet_v3"),
        ]
        self.buttons = []
        for text, backbone in specs:
            btn = tk.Button(bar, text=text, font=("Microsoft YaHei", 12, "bold"),
                            height=2, bg="#1565C0", fg="white",
                            activebackground="#0D47A1", activeforeground="white",
                            relief=tk.FLAT, cursor="hand2",
                            command=lambda b=backbone: self.on_single(b))
            btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=6)
            self.buttons.append(btn)

        btn_cmp = tk.Button(bar, text="三模型对比（五联图）", font=("Microsoft YaHei", 12, "bold"),
                            height=2, bg="#2E7D32", fg="white",
                            activebackground="#1B5E20", activeforeground="white",
                            relief=tk.FLAT, cursor="hand2", command=self.on_compare)
        btn_cmp.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=6)
        self.buttons.append(btn_cmp)

        self.status = tk.StringVar(value="点击上方任意按钮，选择一张图片开始演示")
        tk.Label(root, textvariable=self.status, font=("Microsoft YaHei", 10),
                 bg="#F5F6F8", anchor="w", justify="left", wraplength=1340,
                 padx=18, pady=6).pack(fill=tk.X)

        self.bar = ttk.Progressbar(root, mode="indeterminate")
        self.bar.pack(fill=tk.X, padx=18, pady=(0, 6))

        self.fig = Figure(figsize=(10.2, 6.0), dpi=100, facecolor="white")

        body = tk.Frame(root, bg="#F5F6F8")
        body.pack(fill=tk.BOTH, expand=True)

        side = tk.LabelFrame(body, text=" 整体指标 ", font=("Microsoft YaHei", 11, "bold"),
                             bg="#F5F6F8", fg="#333333", width=390)
        side.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 10), pady=(0, 6))
        side.pack_propagate(False)

        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True,
                                         padx=(10, 4), pady=(0, 6))
        self.canvas.get_tk_widget().bind("<Configure>", self.on_resize)
        NavigationToolbar2Tk(self.canvas, root).update()

        inner = tk.Frame(side, bg="#F5F6F8")
        inner.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        style = ttk.Style()
        style.configure("Metrics.Treeview", font=("Microsoft YaHei", 11), rowheight=34)
        style.configure("Metrics.Treeview.Heading", font=("Microsoft YaHei", 10, "bold"))

        self.tree = ttk.Treeview(inner, show="headings", style="Metrics.Treeview", height=12)
        vsb = ttk.Scrollbar(inner, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.tag_configure("best", background="#E8F5E9")
        self.tree.tag_configure("macro", background="#ECEFF1")

        self.hint()

    # ---------- 界面小工具 ----------
    def on_resize(self, event):
        """让图随窗口缩放，最大化时铺满，不留大片白边。"""
        w = max(event.width, 320) / self.fig.dpi
        h = max(event.height, 240) / self.fig.dpi
        if abs(w - self.fig.get_figwidth()) > 0.08 or abs(h - self.fig.get_figheight()) > 0.08:
            self.fig.set_size_inches(w, h)
            self.canvas.draw_idle()

    def hint(self, text="点击上方按钮 → 选择图片 → 结果自动显示在这里"):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, text, ha="center", va="center",
                fontsize=18, color="#555555")
        self.canvas.draw_idle()
        self.set_columns([("k", "指标", 150), ("v", "数值", 180)])
        self.tree.delete(*self.tree.get_children())
        self.tree.insert("", "end", values=("等待运行", "—"))

    def set_columns(self, cols):
        self.tree["columns"] = [c[0] for c in cols]
        for key, title, width in cols:
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor="center", stretch=True)

    def set_busy(self, busy, text=None):
        self.busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        for b in self.buttons:
            b.config(state=state)
        if busy:
            self.bar.start(12)
        else:
            self.bar.stop()
        if text:
            self.status.set(text)

    def ask_image(self):
        path = filedialog.askopenfilename(
            title="选择要分割的遥感影像",
            initialdir=self.last_dir,
            filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("所有文件", "*.*")],
        )
        if path:
            self.last_dir = os.path.dirname(path)
        return path or None

    # ---------- 四个按钮 ----------
    def on_single(self, backbone):
        if self.busy:
            return
        path = self.ask_image()
        if not path:
            return
        self.start_job([backbone], path, single=True)

    def on_compare(self):
        if self.busy:
            return
        path = self.ask_image()
        if not path:
            return
        self.start_job(ORDER, path, single=False)

    # ---------- 任务 ----------
    def start_job(self, backbones, image_path, single):
        name = TITLES[backbones[0]] if single else "三模型对比"
        self.set_busy(True, f"正在处理：{name} ... 首次加载权重需要几秒，VGG16 推理约 30 秒，请稍候")

        def worker():
            try:
                img = Image.open(image_path).convert("RGB")
                mask_path = find_mask(image_path)
                mask = None
                if mask_path:
                    _, imgsz = get_model(backbones[0])
                    mask = load_mask(mask_path, imgsz)
                items, head, records = make_items(backbones, img, mask)
                self.root.after(0, lambda: self.finish(items, head, records, image_path, mask_path))
            except Exception as exc:  # 面板报错，避免窗口直接崩掉
                msg = f"{type(exc).__name__}: {exc}"
                self.root.after(0, lambda: self.fail(msg))

        threading.Thread(target=worker, daemon=True).start()

    def finish(self, items, head, records, image_path, mask_path):
        draw(self.fig, items, head)
        self.canvas.draw_idle()
        self.set_busy(False)
        self.fill_metrics(records)

        tag = os.path.splitext(os.path.basename(image_path))[0]
        saved = os.path.join(OUT_DIR, f"{tag}_{len(items)}panel.png")
        try:
            self.fig.savefig(saved, dpi=150, facecolor="white")
        except Exception:
            saved = None

        lines = [f"图片：{os.path.basename(image_path)}"]
        if mask_path:
            lines.append(f"真值：{os.path.basename(mask_path)}")
        else:
            lines.append("真值：未找到（仅显示预测，不计算指标）")
        for rec in records:
            m = rec["metric"]
            if m is None:
                lines.append(f"{rec['title']}：{rec['ms']:.0f} ms")
            else:
                lines.append(
                    f"{rec['title']}：PA={m['PA']:.4f} mIoU={m['mIoU']:.4f} "
                    f"P={macro(m['per_class_Precision']):.4f} "
                    f"R={macro(m['per_class_Recall']):.4f} "
                    f"F1={macro(m['per_class_Dice']):.4f}  {rec['ms']:.0f} ms")
        if saved:
            lines.append(f"图片已存：{os.path.relpath(saved, ROOT)}")
        self.status.set("    ".join(lines))

        if not IS_TEST:
            print("\n".join(lines))

    def fill_metrics(self, records):
        """只展示整体指标：PA / mIoU / 精确率 / 召回率 / F1。"""
        self.tree.delete(*self.tree.get_children())

        if not records or records[0]["metric"] is None:
            self.set_columns([("k", "指标", 150), ("v", "数值", 180)])
            self.tree.insert("", "end", values=("未匹配到真值掩码", "—"))
            self.tree.insert("", "end", values=("无法计算 P / R / F1", "—"))
            return

        if len(records) == 1:
            m = records[0]["metric"]
            self.set_columns([("k", "指标", 150), ("v", "数值", 180)])
            rows = [
                ("像素准确率 PA", f"{m['PA']:.4f}"),
                ("平均交并比 mIoU", f"{m['mIoU']:.4f}"),
                ("精确率 Precision", fmt(macro(m["per_class_Precision"]))),
                ("召回率 Recall", fmt(macro(m["per_class_Recall"]))),
                ("F1 / Dice", fmt(macro(m["per_class_Dice"]))),
                ("推理耗时", f"{records[0]['ms']:.0f} ms"),
            ]
            for key, value in rows:
                self.tree.insert("", "end", values=(key, value))
            return

        best = max(records, key=lambda r: r["metric"]["mIoU"])["backbone"]
        self.set_columns([("model", "模型", 100), ("pa", "PA", 48),
                          ("miou", "mIoU", 52), ("p", "精确率", 54),
                          ("r", "召回率", 54), ("f", "F1", 42)])
        for rec in records:
            m = rec["metric"]
            self.tree.insert("", "end", tags=("best",) if rec["backbone"] == best else (),
                             values=(SHORT[rec["backbone"]], f"{m['PA']:.3f}",
                                     f"{m['mIoU']:.3f}",
                                     f"{macro(m['per_class_Precision']):.3f}",
                                     f"{macro(m['per_class_Recall']):.3f}",
                                     f"{macro(m['per_class_Dice']):.3f}"))

    def fail(self, msg):
        self.set_busy(False, f"出错了：{msg}")
        messagebox.showerror("运行失败", msg)


# ---------------------------------------------------------------- 自检
def selftest():
    img_path = os.path.join(ROOT, "demo.png")
    img = Image.open(img_path).convert("RGB")
    mask_path = find_mask(img_path)
    mask = load_mask(mask_path, 512) if mask_path else None
    items, head, records = make_items(ORDER, img, mask)
    fig = Figure(figsize=(16, 5.6), dpi=110, facecolor="white")
    draw(fig, items, head)
    out = os.path.join(OUT_DIR, "GUI_selftest.png")
    fig.savefig(out, dpi=150, facecolor="white")
    print("面板数:", len(items), "| 标题:", head)
    for r in records:
        m = r["metric"]
        if m is None:
            print(f"{r['title']}: {r['ms']:.0f} ms")
        else:
            print(f"{r['title']}: PA={m['PA']:.4f} mIoU={m['mIoU']:.4f} "
                  f"P={macro(m['per_class_Precision']):.4f} "
                  f"R={macro(m['per_class_Recall']):.4f} "
                  f"F1={macro(m['per_class_Dice']):.4f} {r['ms']:.0f}ms")
    print("已保存:", out)


def main():
    paddle.set_device("cpu")
    if IS_TEST:
        selftest()
        return
    root = tk.Tk()
    DemoApp(root)
    try:
        root.state("zoomed")          # 小屏幕上也铺满，避免窗口被裁掉
    except tk.TclError:
        pass
    root.mainloop()


if __name__ == "__main__":
    main()
