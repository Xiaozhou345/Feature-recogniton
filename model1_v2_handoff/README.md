# 模型 1 ResNet50-SFPN-DW 最终交付

三模型汇总、AI Studio 演示和测速统一使用原版 ResNet50-SFPN-DW 的 `6e-4` 正式训练第 6 轮权重。测试集包含 835 对样本，输入为 512×512，关闭 TTA。

| 文件 | 用途 |
|---|---|
| [r50_original_v2_lr6e4_final_best.pth](r50_original_v2_lr6e4_final_best.pth) | 最终权重，供演示、测速和复评 |
| [r50_original_v2_lr6e4_final_log.csv](r50_original_v2_lr6e4_final_log.csv) · [训练曲线](r50_original_v2_lr6e4_final_curves.png) | 14 轮训练和验证的原始指标及耗时 |
| [r50_original_v2_lr6e4_final_test.csv](r50_original_v2_lr6e4_final_test.csv) · [混淆矩阵](r50_original_v2_lr6e4_final_test_confusion.csv) | 同一权重、同一次评测导出的总体和逐类结果及像素计数 |
| [M1-01](m1_01_log.csv) · [M1-02](m1_02_log.csv) · [M1-03](m1_03_log.csv) · [M1-04](m1_04_log.csv) | 浅层跳连版的四组原始短训日志，每组 8 轮 |
| [1e-4](r50_original_v2_lr1e4_8e_log.csv) · [3e-4](r50_original_v2_8e_log.csv) · [6e-4](r50_original_v2_lr6e4_8e_log.csv) · [学习率对照曲线](r50_original_v2_lr_search_curves.png) | 原版 v2 的三档学习率短训 |
| [尺度门控版短训](r50_scale_gate_v2_8e_log.csv) · [3e-4 正式日志](r50_original_v2_final_log.csv) · [3e-4 测试结果](r50_original_v2_final_test.csv) · [3e-4 混淆矩阵](r50_original_v2_final_test_confusion.csv) | 结构消融和旧正式权重的历史对照 |
| [调参表](../tuning_log.xlsx) | 另列原版 v2 的学习率结果，并保留 M1-01 至 M1-04 |

## 网络和训练口径

模型用 ImageNet 预训练 ResNet50 的前三个残差阶段提取特征。512×512 输入先经步长 2 的 7×7 卷积、BN、ReLU 和步长 2 的最大池化。三个阶段输出分别为 256×128×128、512×64×64、1024×32×32。FPN 用三个 1×1 卷积投影至 128 通道，从深到浅做最近邻上采样和相加。解码器用三个由 3×3 深度卷积和 1×1 逐点卷积组成的块，将通道从 128 降至 64、32、16，使用 ReLU6。最后用 1×1 卷积和双线性上采样输出 7×512×512 的像素分类分数。详见 [模型入口](../models/__init__.py)、[模型结构](../models/model1_resnet50_sfpn.py) 和 [解码器](../models/common.py)。

| 实验 | 结构和训练范围 | 总参数 | 可训练参数 |
|---|---|---:|---:|
| M1-01 至 M1-04 | 浅层跳连版，冻结 ResNet50 和 FPN，训练解码器及新增投影 | 8,821,079 | 17,207 |
| 原版 v2 短训及正式训练 | 训练 ResNet50 的 `layer3` 和解码器 | 8,816,983 | 7,131,959 |
| 尺度门控版 v2 短训 | 在原版 v2 的训练范围上增加可训练尺度门控 | 8,818,135 | 7,133,111 |

三层 FPN 的 1×1 投影在上述实验中均为随机初始化，归属冻结的骨干对象。v2 只解冻 ResNet50 的 `layer3`，因此这三个投影仍冻结。v2 的原版与尺度门控版均开训练增强，使用 AdamW、Dice、ReLU6、种子 42、批大小 1。结构对照在 `3e-4` 下各跑 8 轮，固定学习率，骨干末段使用基础学习率的 0.1 倍。原版和尺度门控版的最佳验证 mIoU 分别为 50.27% 和 48.80%。

两次结构尝试分别是将池化前的高分辨率特征通过零初始化 1×1 投影接到解码器，以及用可学习门控调节 FPN 三个尺度的贡献。第一次同配置正式对照的测试 mIoU 为原版 37.59%、浅层跳连版 36.71%，采用当时的冻结协议。第二次的结论来自上述 v2 短训。最终继续使用原版结构，并在原版上比较学习率。

## 选择结果

| 原版 v2 基础学习率 | 8 轮内最佳验证 mIoU | 正式训练最佳验证 mIoU | 正式测试 mIoU | 正式测试 PA |
|---|---:|---:|---:|---:|
| 1e-4 | 48.79% | | | |
| 3e-4 | 50.27% | 50.34%（第 12 轮） | 49.84% | 66.80% |
| **6e-4** | **50.75%** | **50.96%（第 6 轮）** | **51.22%** | **66.87%** |

三档短训均使用第 6 轮取得最佳验证 mIoU。正式训练在相同的数据划分和设置下重新从 ImageNet 权重开始，开放 ReduceOnPlateau 调度，最多 30 轮，验证 mIoU 连续 8 轮未提升即早停。最终运行在第 14 轮停止，逐轮训练加验证合计 20 分 56 秒。训练及测试使用 NVIDIA GeForce RTX 4060 Laptop GPU，本机训练脚本记录了 cuDNN 编译版本 9.9 与运行版本 9.5 的差异。

按验证 mIoU 选用 `6e-4` 权重。测试 mIoU 比 `3e-4` 增加 1.38 个百分点，道路 IoU 从 51.97% 升到 54.95%，森林 IoU 从 57.00% 降到 52.74%。这是固定随机种子下的一次对照。

| 测试类别 | IoU | Precision | Recall | Dice |
|---|---:|---:|---:|---:|
| 背景 | 45.36% | 62.32% | 62.49% | 62.41% |
| 建筑物 | 53.80% | 68.15% | 71.87% | 69.96% |
| 道路 | 54.95% | 70.19% | 71.67% | 70.92% |
| 水域 | 65.55% | 87.44% | 72.37% | 79.19% |
| 荒地 | 33.03% | 42.03% | 60.66% | 49.66% |
| 森林 | 52.74% | 77.82% | 62.08% | 69.06% |
| 农田 | 53.08% | 66.94% | 71.95% | 69.35% |

混淆矩阵首行为说明，随后 7 行是整数像素计数。真实类别按行、预测类别按列，顺序都是背景、建筑物、道路、水域、荒地、森林、农田。原始掩码标签 0 为无数据，已排除。

## 复现和加载

在项目根目录运行，先将 `DATA_ROOT` 设为锁定数据集根目录，根目录应包含 `train`、`val`、`test`。训练和测试使用可调用 GPU 的 PaddlePaddle 环境。

```bash
python train.py \
  --train-img "$DATA_ROOT/train/images_png" --train-mask "$DATA_ROOT/train/masks_png" \
  --val-img "$DATA_ROOT/val/images_png" --val-mask "$DATA_ROOT/val/masks_png" \
  --backbone resnet50 --imgsz 512 --batch-size 1 --num-workers 0 \
  --pretrained --freeze-backbone --unfreeze-last-stage --augment \
  --optimizer adamw --loss dice --activation relu6 --seed 42 \
  --lr 6e-4 --backbone-lr-mult 0.1 --epochs 30 --patience 8 \
  --outdir runs --run-name r50_original_v2_lr6e4_final_repro

mkdir -p runs
python eval.py \
  --checkpoint model1_v2_handoff/r50_original_v2_lr6e4_final_best.pth \
  --test-img "$DATA_ROOT/test/images_png" --test-mask "$DATA_ROOT/test/masks_png" \
  --batch-size 1 --num-workers 0 \
  --save-csv runs/r50_original_v2_lr6e4_recheck_test.csv \
  --save-confusion runs/r50_original_v2_lr6e4_recheck_test_confusion.csv
```

评测命令将输出写到 `runs/`。如要评测自己重训的权重，将 `--checkpoint` 改为 `runs/r50_original_v2_lr6e4_final_repro_best.pth`。

在 [AI Studio 演示 notebook](../aistudio_demo.ipynb) 的路径单元格将 `BACKBONE` 设为 `'resnet50'`、`RUN_TRAIN` 设为 `False`，并在该单元格内指定 `CKPT = f'{PROJECT}/model1_v2_handoff/r50_original_v2_lr6e4_final_best.pth'`。填好数据路径后运行评测及单图推理单元格。若用 notebook 最后的自动测速单元格，把同一份权重复制到 `WEIGHTS` 目录供它扫描。

分发权重的 SHA-256 为 `08adaa4d0e8dc96e5c8ecc899abd6089b2503459c03c1335c73d3bbc0ee422e3`。
