"""一次性：加载 vgg_d_final_best.pth 跑测试集，输出 7x7 混淆矩阵 csv。"""
import os, sys, csv
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)   # 让脚本能从 model2_report/ 下 import 项目根目录的模块

import paddle
from paddle.io import DataLoader
from models import build_model
from dataset import RemoteSensingDataset
from metrics import SegmentationMetrics

DATA = r"D:\course_works\AI\dataset_locked_v1"   # 换 AI Studio 时改实际路径
CKPT = os.path.join(ROOT, "runs", "vgg_d_final_best.pth")
OUT  = os.path.join(ROOT, "model2_report", "model2_weights", "vgg_d_final_test_eval_confusion.csv")

place = "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"
paddle.set_device(place)
ckpt = paddle.load(CKPT)
cfg = ckpt["config"]
model = build_model(cfg["backbone"], cfg.get("n_classes", 7),
                    pretrained=False, freeze_backbone=False,
                    activation=cfg.get("activation", "relu6"))
model.set_state_dict(ckpt["model_state_dict"]); model.eval()
loader = DataLoader(RemoteSensingDataset(os.path.join(DATA,"test","images_png"),
                                         os.path.join(DATA,"test","masks_png"),
                                         cfg.get("imgsz", 512)),
                    batch_size=1, shuffle=False, num_workers=0, return_list=True)
meter = SegmentationMetrics(cfg.get("n_classes", 7))
with paddle.no_grad():
    for imgs, masks in loader:
        pred = paddle.argmax(model(imgs), axis=1).cpu().numpy()
        m = masks.numpy() if hasattr(masks, "numpy") else np.asarray(masks)
        meter.update(pred, m)
# 验证与 _eval.csv 一致（应为 mIoU≈0.5576, PA≈0.7168）
r = meter.compute()
print(f"PA={r['PA']:.4f}  mIoU={r['mIoU']:.4f}")
# 格式与 model3_results/eval_test/m3_formal_c03_test_eval_confusion.csv 一致：
# 首行一句说明，之后 7 行纯数字（行=真实类别 1-7，列=预测类别 1-7）
with open(OUT, "w", newline="", encoding="utf-8") as f:
    f.write("rows=true class 1-7, cols=pred class 1-7\n")
    w = csv.writer(f)
    for i in range(meter.n):
        w.writerow([int(x) for x in meter.conf[i]])
print("[OK]", OUT)