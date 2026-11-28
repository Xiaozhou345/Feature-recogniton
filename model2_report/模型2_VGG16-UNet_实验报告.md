# 模型 2 VGG16-UNet 实验报告

> 数据均来自本机 GPU(RTX 4060 Laptop, 8GB)实测,可由 `runs/` 下的日志与权重复现。

## 摘要

| 项目    | 结果                                                                               |
| ----- | -------------------------------------------------------------------------------- |
| 任务    | 512×512 遥感影像 7 类像素级语义分割,标签 0(无数据)忽略                                              |
| 数据划分  | LoveDA 带标签 4191 张,重新划分为 train 2519 / val 837 / test 835,互斥,测试集全程不参与训练与调参         |
| 短训调参  | 4 组(骨干全冻结,8 epoch,无早停/无调度),val mIoU 最优为 **d02**(AdamW,lr=3e-4,Dice,ReLU6)50.09%  |
| 正式训练  | d02 配置 + 末段(enc5)解冻 + 数据增强,19/30 epoch 早停,最优第 11 轮 val mIoU **55.56%**,PA 71.64% |
| 独立测试集 | mIoU 55.76%,PA 71.68%(无 TTA)                                                     |
| 最弱类别  | 荒地 Wasteland(IoU 36.53%)                                                         |
| 训练时长  | 正式训练单跑 19 个 epoch,共约 7 300 秒(2.0 小时),正常每个 epoch 约 318 秒(息屏降频的几轮除外,见 5.2)         |
| 模型规模  | 24 971 527 参数(≈25.0M),权重文件约 99.9MB(`vgg_d_final_best.pth`)                       |

## 1 数据集与协议

- 数据:LoveDA(南京、常州、武汉,0.3m,城市+乡村)。官方带标签样本 4191 张,由成员 B 重新划分并锁定,见 `DATASET_REPORT.md`。
- 划分:train 2519 / val 837 / test 835,图与掩码文件名一一对齐,与仓库 `dataset_lock/split_manifest.csv` 的 MD5 一致。
- 类别与 train 集像素占比:背景 32.16%、建筑物 9.22%、道路 5.35%、水域 8.85%、荒地 4.74%、森林 15.42%、农田 24.26%(占比以有效像素为分母,不含无数据)。val 和 test 的占比与 train 最大相差 0.43 个百分点。
- 统一协议:输入 512×512,batch size 1,seed 42,ImageNet 预训练,超参筛选依据 **val mIoU**,评测忽略标签 0。
- 评测指标:PA、mIoU、逐类 IoU、Precision、Recall、Dice,由混淆矩阵计算(`metrics.py`)。
- 短训协议(与 C/E 一致):8 epoch、`--patience 99 --no-scheduler`(关闭早停和 lr 调度,只比较初始超参)。
- 正式训练协议:上限 30 epoch、`--patience 8`(早停)、开启 ReduceLROnPlateau、`--unfreeze-last-stage --backbone-lr-mult 0.1 --augment`;骨干末段(enc5)解冻,骨干 lr = 基础 lr × 0.1;数据增强为翻转 / 90°旋转 / 亮度对比度抖动。
- Windows 上 paddle 强制单进程数据加载,命令显式传 `--num-workers 0`。

## 2 网络结构

### 2.1 整体

`VGG16 前五个卷积块做编码器 → UNet 风格跳连解码器(双线性上采样 + concat)→ 1×1 卷积 7 通道输出`。

编码器沿用 `paddle.vision.vgg16` 的 `.features`(与 torchvision 同布局,31 层,切片索引一致,已实测验证)。enc5 取到第 29 层(不含末尾的 pool5),因此编码器只有 4 次最大池化下采样,总步长 16;解码器通过 4 次双线性上采样 ×2 恢复到输入分辨率。

| 部分     | 内容                                                |            参数量 |
| ------ | ------------------------------------------------- | -------------: |
| enc1   | VGG block1:Conv3×3(3→64)-ReLU、Conv3×3(64→64)-ReLU |         38 720 |
| enc2   | pool1 + block2:Conv3×3(64→128)×2,stride 2         |        221 440 |
| enc3   | pool2 + block3:Conv3×3(128→256)×3,stride 4        |      1 475 328 |
| enc4   | pool3 + block4:Conv3×3(256→512)×3,stride 8        |      5 899 776 |
| enc5   | pool4 + block5:Conv3×3(512→512)×3,stride 16       |      7 079 424 |
| dec5   | 上采样 e5,concat e4 → DoubleConv(1024→512→512)       |      7 081 984 |
| dec4   | 上采样 d5,concat e3 → DoubleConv(768→256→256)        |      2 361 344 |
| dec3   | 上采样 d4,concat e2 → DoubleConv(384→128→128)        |        590 848 |
| dec2   | 上采样 d3,concat e1 → DoubleConv(192→64→64)          |        147 968 |
| dec1   | DoubleConv(64→64→64),已与输入同分辨率                     |         74 240 |
| out    | Conv1×1(64→7),输出 logits                           |            455 |
| **合计** |                                                   | **24 971 527** |

数据来自对 `models/model2_vgg16_unet.py` 实例化后的实测统计。

### 2.2 逐项说明

- **卷积层:共 24 个,全部为标准卷积(无深度可分离卷积)。** 编码器 13 个(3×3、stride 1),解码器 10 个(3×3、stride 1,每个 DoubleConv 含 2 个),输出 1 个(1×1)。逐层的滤波器个数、深度、核、步长见**附录 A**(24 行明细表)。
- **池化层:4 个最大池化。** 全部位于编码器(block2\~block5 之前各 1 个,2×2、stride 2),负责降采样;VGG16 末尾的第 5 个池化(pool5)被丢弃(UNet 不需要)。下采样总步长 16。
- **全连接层:0 个。** 模型是全卷积网络,无 FC 层。
- **激活函数:** 编码器为 **ReLU**(沿用 paddle 预训练 VGG16 的原始结构,不可配置);解码器为 **ReLU6**(10 处,可配置,短训第 4 组换成 SiLU 做对比)。即 encoder 与 decoder 的激活函数不同。
- **批归一化:** 编码器 0 个(VGG16 原版无 BN);解码器 10 个 BN(每个 DoubleConv 含 2 个),后接激活。
- **输出层:** 1×1 卷积,64→7,每个像素 7 个神经元对应 7 个类别。模型本身不带 softmax,softmax 在损失函数和评测的 argmax 里处理。

### 2.3 冻结情况

| 阶段      |      可训练参数 | 说明                                                    |
| ------- | ---------: | ----------------------------------------------------- |
| 短训(4 组) | 10 252 743 | 只有解码器在训练,编码器(enc1\~enc5)全部冻结                          |
| 正式训练    | 17 332 167 | 解码器(10 252 743)+ 末段 enc5(7 079 424)在训练;enc1\~enc4 仍冻结 |

与模型 3 不同,本模型**没有"定义在冻结骨干内部、从未被训练"的模块问题**:UNet 的跳连(concat)不引入新参数,解码器与 enc5 的所有参数在正式训练中都可训练。

### 2.4 与模型 1(ResNet50-SFPN)的结构差异

| 维度    | 模型 2(VGG16-UNet)                                   | 模型 1(ResNet50-SFPN)                       |
| ----- | -------------------------------------------------- | ----------------------------------------- |
| 编码器   | VGG16,5 个卷积块,13 个标准卷积,4 次 MaxPool 降采样              | ResNet50,取 conv1\~layer3,残差块,stride 卷积降采样 |
| 多尺度融合 | **UNet 跳连**:深层特征上采样后与浅层特征 **concat**(通道拼接),共 4 处跳连 | **FPN**:3 个尺度经 1×1 卷积投影到 128 通道后**逐元素相加** |
| 解码器   | 5 个 DoubleConv(标准卷积 Conv3×3-BN-Act ×2)             | MobileDecoder:3 个**深度可分离卷积** + 1×1 输出     |
| 卷积类型  | 全标准卷积                                              | 骨干标准卷积 + 解码器深度可分离卷积                       |
| 总步长   | 16(池化 ×4)                                          | 16                                        |
| 总参数   | ≈25.0M                                             | ResNet50 骨干更大(具体见成员 C 报告)                 |
| 激活    | encoder ReLU / decoder ReLU6                       | ReLU6(可配)                                 |

计划指定模型 2 为经典网络 VGG16-UNet,与模型 1(改进模型 ResNet50-SFPN)、模型 3(轻量网络 MobileNetV3-SFPN)在同一数据划分、同一输入、同一评测协议下横向对比。VGG16-UNet 代表"经典编码器-解码器 + 跳连"这一脉,与模型 1 的"FPN 相加融合"、模型 3 的"轻量骨干"形成对照。

### 2.5 本次尝试的网络的优缺点

**优点**

| 方面          | 实测依据                                                                   |
| ----------- | ---------------------------------------------------------------------- |
| 跳连对细节恢复有利   | 测试集上水域 IoU 69.62%、农田 64.54%、森林 61.68%,这类大面积、纹理稳定的类别表现较好;建筑物 IoU 56.97% |
| 解冻与增强带来明显提升 | 同一超参下,短训(骨干冻结)val mIoU 50.09%,正式训练(enc5 解冻 + 数据增强)55.56%,约提升 +5.5 个百分点 |
| 测试集与验证集非常接近 | 验证集最优 55.56%,测试集 55.76%,仅差 0.2 个百分点,说明没有明显过拟合,泛化稳定                     |
| GPU 上训练较快   | RTX 4060 上每个 epoch 约 318 秒(batch 1,2519 张,约 0.126 秒/张),显存约 1.5GB       |
| 结构经典、实现简单   | 全标准卷积 + 跳连,无 FPN 投影未训练的隐患(见 2.3)                                       |

**缺点**

| 方面             | 实测依据或推测                                                                                                                     |
| -------------- | --------------------------------------------------------------------------------------------------------------------------- |
| 小类别差           | 荒地 Wasteland IoU 仅 36.53%(测试集),是 7 类中最低                                                                                     |
| 整体精度仍有上限       | 测试集 mIoU 55.76%,大面积类别已到 60\~70%,但小类别和背景类拖低均值                                                                                |
| 参数量与权重较大       | 25.0M 参数,权重 99.9MB,比模型 3(3.1M / 12.6MB)大一个数量级,部署成本更高                                                                        |
| 验证指标有波动        | 正式训练 19 轮里 val mIoU 在 48.14% 到 55.56% 之间波动(最低为第 1 轮的 48.14%,第 14 轮 50.43% 为中后期的相对低谷),相邻轮差可达 3\~5 个百分点。原因推测:batch size 为 1 梯度噪声大,且解冻的 enc5 里 BN 统计量不断更新 |
| 对学习率不算敏感但有最优区间 | 短训 lr 从 1e-4 到 3e-4,mIoU 从 49.92% 到 50.09%,差距仅 0.17pp,在波动范围内(见 5.1)                                                         |

**小结:** VGG16-UNet 的主要优势是经典跳连结构对细节/大面积类别友好、训练稳定、泛化好(测试/验证接近);代价是参数量大、小类别(荒地)偏弱。这些判断只来自模型 2 自身的实验,与模型 1、3 的比较尚未开始。

## 3 损失函数与学习率

### 3.1 损失函数

- **Dice 损失**(`losses.py`):对 softmax 输出,逐类计算后取平均,忽略标签 0。

  `L_dice = (1/C') Σ_c [ 1 − (2 Σ p_c·g_c + ε) / (Σ p_c + Σ g_c + ε) ]`,ε = 1e-5。代码对 `union > ε` 的类别求平均,softmax 概率恒为正,实际 7 个类别全部参与。
- **Dice+CE:** `L = L_dice + L_CE`,交叉熵忽略标签 0。
- **加权 Dice+CE:** 交叉熵带类别权重 `0.2869 1.0000 1.7235 1.0425 1.9462 0.5980 0.3803`(来自 `dataset_lock/class_weights.txt`,对应 Background…Farmland,荒地占比低于 5% 权重最大)。
- 选用 Dice 的理由:分割任务评测指标 mIoU 与 Dice 相关性高,且 Dice 对类别不平衡不敏感;交叉熵提供逐像素稳定梯度。
- **反向传播如何作用到权重:** 前向得到 7 通道输出 `y` 与损失 `L`。反向按链式法则逐层求梯度,依次经过输出 1×1 卷积、解码器 5 个 DoubleConv、跳连的 concat(梯度分流回 enc 各层)。短训里 `stop_gradient=True` 的编码器参数不接收更新(只有解码器 10.25M 参数可训练);正式训练里梯度继续回传到 enc5,更新 enc5 的 7.08M 参数,enc1\~enc4 仍冻结。回传梯度先做全局范数裁剪(`‖g‖ ≤ 1.0`),再由优化器更新。
- **尝试了 3 种损失:** Dice、Dice+CE、加权 Dice+CE(短训 d03)。

### 3.2 学习率

- 短训搜索了 2 个初始学习率(AdamW、Dice、ReLU6):1e-4(d01)、3e-4(d02),lr 恒定(`--no-scheduler`),比较的就是初始学习率。
- 最终采用:**解码器 lr = 3e-4,enc5 骨干 lr = 3e-5**(协议:骨干 lr = 基础 lr × 0.1)。
- 正式训练调度器为 ReduceLROnPlateau,在第 16 轮把解码器 lr 从 3e-4 降到 1.5e-4(enc5 同步从 3e-5 降到 1.5e-5),之后未再变化。降 lr 后 val mIoU 未再回升(16\~19 轮均低于最优),说明模型已进入平台期。

## 4 优化器

- **AdamW:** 对每个参数维护梯度的一阶动量 `m` 和二阶动量 `v`,按各自历史梯度大小自适应调整步长,权重衰减与梯度更新解耦:

  `m_t = β1·m_{t−1} + (1−β1)·g_t`,`v_t = β2·v_{t−1} + (1−β2)·g_t²`

  `θ_t = θ_{t−1} − lr · ( m̂_t / (√v̂_t + ε) + λ·θ_{t−1} )`,`m̂`、`v̂` 为偏差修正后的值。

  本实验 λ(weight\_decay)= 1e-5,β1、β2、ε 取 Paddle 默认值(0.9、0.999、1e-8)。收敛快、对学习率不太敏感,适合 batch size 为 1、梯度噪声大的情形,是本实验的主力优化器。
- 梯度统一做全局范数裁剪(clip\_norm = 1.0)。
- 尝试了 1 种优化器: AdamW。

## 5 实验结果与分析

### 5.1 短训 4 组(骨干全冻结,8 epoch)

| 排名 | 实验  | 配置                                 | 最优 epoch | val mIoU | val PA |
| -: | --- | ---------------------------------- | -------: | -------: | -----: |
|  1 | d02 | AdamW lr=3e-4 Dice ReLU6           |        4 |   50.09% | 67.23% |
|  2 | d01 | AdamW lr=1e-4 Dice ReLU6(baseline) |        7 |   49.92% | 66.33% |
|  3 | d04 | AdamW lr=3e-4 Dice **SiLU**        |        8 |   49.81% | 67.23% |
|  4 | d03 | AdamW lr=3e-4 **加权 Dice+CE** ReLU6 |        8 |   48.74% | 64.81% |

![短训 4 组 val mIoU 曲线](figures/fig1_short_val_miou.png)

![短训 4 组最优排名](figures/fig3_short_ranking.png)

**现象与解释**

1. **lr 从 1e-4 提到 3e-4 仅 +0.17pp,在波动范围内,不能说 3e-4 一定更优。** d01 与 d02 的 mIoU 分别在第 7、4 轮达到最高,且 d01 第 7 轮(49.92%)与 d02 第 4 轮(50.09%)几乎持平。选 d02 作为正式训练配置,依据是它的最高值略高、且 PA 也是最高(67.23%),但这个差距小于单种子的波动幅度。
2. **加权 Dice+CE(d03)无收益,反而最低(48.74%)。** 类别权重放大小类梯度,初期损失值更大(1.4\~2.0 vs Dice 的 0.6),导致 fp16 下 AMP 溢出更频繁、训练效率下降;且大类(背景、农田)受损。该结论与模型 3 一致:加权损失在本数据集上不带来 mIoU 提升。
3. **SiLU 与 ReLU6 持平。** d04(SiLU)49.81% vs d02(ReLU6)50.09%,差 0.28pp,在噪声内。说明解码器激活函数的选择对结果影响很小。
4. 多数曲线到第 8 轮仍在波动(如 d02 第 4 轮最高后回落),说明 8 轮短训没有完全收敛,筛选出的是"8 轮内学得最快"的配置,这也是协议统一规定的口径。

### 5.2 正式训练(d02 + enc5 解冻 + 数据增强)

| 项目   | 值                                                                                      |
| ---- | -------------------------------------------------------------------------------------- |
| 配置   | AdamW,解码器 lr=3e-4、enc5 lr=3e-5,Dice,ReLU6,数据增强(翻转、90°旋转、亮度对比度抖动),调度器 ReduceLROnPlateau |
| 训练轮数 | 19/30,第 19 轮早停(val mIoU 连续 8 轮未超过第 11 轮)                                               |
| 最优轮  | 第 11 轮:val mIoU 55.56%,val PA 71.64%,val loss 0.5587                                   |
| 训练时长 | 共约 7 300 秒(2.0 小时);正常每轮约 318 秒                                                         |

![正式训练曲线](figures/fig2_formal_training.png)

**现象与解释**

1. **解冻 enc5 并加数据增强后,val mIoU 从 50.09% 提升到 55.56%,约 +5.5 个百分点。** 但解冻、增强、训练轮数(8→19)、lr 调度是同时引入的,无法拆分各自贡献(同模型 3 的局限)。
2. **val mIoU 有波动,但收敛趋势清晰。** 19 轮里最低 48.14%(第 1 轮)、最高 55.56%(第 11 轮),第 11 轮后再未超越。val loss 在 0.55\~0.58 震荡,第 15 轮降到最低 0.5488,但当轮 mIoU 0.5500 仍低于第 11 轮的最高值 0.5556,说明 val loss 与 mIoU 并非完全同步,选模仍以 mIoU 为准。
3. **过拟合迹象较轻。** train loss 从 0.631 单调降到 0.469,val loss 从 0.602 降到 0.55 附近后震荡,两者始终有差距但 val loss 没有明显反弹;结合测试集 55.76% 与验证集 55.56% 接近,说明泛化良好。
4. **第 16 轮 lr 减半后未再提升。** 验证了 ReduceLROnPlateau 的判定:val loss 进入平台,降 lr 也无法突破,随后触发早停。
5. **训练时长异常的几轮(已修复,不影响指标)。** 第 11 轮 913s、第 14 轮 771s,远超正常的 \~318s。原因是训练期间电脑息屏进入 Modern Standby,GPU/CPU 降频;已通过电源设置(插电时睡眠设为"从不")修复,第 17\~19 轮恢复到 318s。这几轮的指标(mIoU、loss)与正常轮一致,纯粹是变慢,不影响结果正确性。

### 5.3 独立测试集(835 张,无 TTA)

| 类别            |             IoU | Precision | Recall |          Dice |
| ------------- | --------------: | --------: | -----: | ------------: |
| 背景 Background |          48.50% |    64.46% | 66.20% |        65.32% |
| 建筑物 Building  |          56.97% |    73.66% | 71.54% |        72.58% |
| 道路 Road       |          52.52% |    79.51% | 60.74% |        68.87% |
| 水域 Water      |          69.62% |    88.53% | 76.52% |        82.09% |
| 荒地 Wasteland  |          36.53% |    44.06% | 68.11% |        53.51% |
| 森林 Forest     |          61.68% |    77.52% | 75.12% |        76.30% |
| 农田 Farmland   |          64.54% |    78.95% | 77.96% |        78.45% |
| **整体**        | **mIoU 55.76%** |           |        | **PA 71.68%** |

![测试集逐类指标](figures/fig4_test_per_class.png)

**分析**

- 测试集 mIoU(55.76%)比验证集最优(55.56%)略高 0.2 个百分点,差距在波动范围内。验证集最优是 19 轮里挑出的最高点,本就偏乐观;测试集未参与选择,两者接近说明模型没有过拟合、泛化稳定,这一点比模型 3(val 与 test 差 0.5pp)的表现更稳。
- **荒地最弱(IoU 36.53%)。** 荒地在训练集仅占 4.74%,样本少,且外观与农田、裸露背景接近;Recall 68.11% 不算低(模型能找到荒地),但 Precision 仅 44.06%,说明大量非荒地像素被误判成荒地(主要混淆到农田和背景)。
- **水域最好(IoU 69.62%,Precision 88.53%)。** 水域纹理、颜色稳定,且训练集占比 8.85% 足够,跳连结构有助于恢复水域边界。
- **道路 Precision 高(79.51%)但 Recall 低(60.74%)。** 模型预测的道路比较准,但漏检较多——细长结构在 512 输入、stride 16 下容易丢细节。
- **背景类 IoU 偏低(48.50%)。** 背景是"其他"杂类,本身异质性高,且建筑物、农田有一定比例被预测成背景。

### 5.4 速度与资源(GPU 训练)

- 硬件:RTX 4060 Laptop(8GB 显存),驱动 616.56,CUDA 12.6 运行时;PaddlePaddle-GPU 3.3.1。
- 单 epoch 约 318 秒(train 2519 张 + val 837 张,batch 1),即约 0.126 秒/张;训练时显存约 1.5GB。
- 开启 AMP(混合精度)。训练中偶发 `Found inf or nan` 触发 AMP 降 scale(正常现象,fp16 溢出),已通过修补 paddle 的 `grad_scaler.py` 解决日志打印报错(见第 8 节复现备注)。
- 正式训练 19 轮共约 2.0 小时;短训每组 8 轮约 45\~50 分钟(息屏降频轮除外)。

## 6 局限与建议

1. 每个配置只跑了 1 个随机种子,配置间小于约 1pp 的差异(d01 vs d02、ReLU6 vs SiLU)不能当作真实差异。
2. 短训只搜了 1e-4 和 3e-4 两个 lr,未框住最优点;但正式训练在 3e-4 上已收敛到平台,说明该 lr 合理。
3. 小类别(荒地)仍是瓶颈,IoU 36.53%。后续可尝试:对荒地过采样、或用 TTA 推理(eval.py 支持 `--tta`,约 4 倍耗时)、或在协议允许下调整损失权重——但加权 Dice+CE 在本实验(d03)已证明无效,需要别的思路。
4. 解冻 enc5 与数据增强同时引入,无法拆分各自贡献;如需量化,要补一组只开其中一项的对照实验。
5. 正式训练的最优轮是在波动的验证曲线上挑的最高点,val mIoU 55.56% 略偏乐观;报告以测试集 55.76% 为最终成绩。
6. 评测未用 TTA。三个模型要用同样的评测方式才可比,本报告与模型 3 一致均为无 TTA。

## 7 文件索引

| 内容                       | 路径                                                          |
| ------------------------ | ----------------------------------------------------------- |
| 模型代码(成员 D,可改)            | `models/model2_vgg16_unet.py`                               |
| 训练脚本(共用,未改)              | `train.py`                                                  |
| 正式训练日志                   | `runs/vgg_d_final_log.csv`                                  |
| 正式训练最优权重                 | `runs/vgg_d_final_best.pth`(交 F 上传 AI Studio 演示)            |
| 短训各组日志                   | `runs/vgg_d01_log.csv` ~ `vgg_d04_log.csv`                  |
| 测试集评测结果                  | `runs/vgg_d_final_test_eval.csv`                            |
| 图表                       | `model2_report/figures/fig1` ~ `fig4`                       |
| 配图生成脚本(可复现)              | `model2_report/plot_model2.py`                              |
| 共用调参表(D 已填 M2-01\~M2-04) | `tuning_log.xlsx`                                           |
| 冒烟/探跑日志                  | `runs/vgg_d_smoke_log.csv`、`runs/vgg_d_final_probe_log.csv` |

## 8 复现命令(本机,venv 为 `D:\dev_tools\venv`)

```powershell
# 短训(示例 d02)
D:\dev_tools\venv\Scripts\python.exe train.py --backbone vgg16_unet --imgsz 512 `
  --epochs 8 --patience 99 --no-scheduler --seed 42 --num-workers 0 `
  --lr 3e-4 --optimizer adamw --loss dice --activation relu6 `
  --run-name vgg_d02 `
  --train-img D:\course_works\AI\dataset_locked_v1\train\images_png `
  --train-mask D:\course_works\AI\dataset_locked_v1\train\masks_png `
  --val-img D:\course_works\AI\dataset_locked_v1\val\images_png `
  --val-mask D:\course_works\AI\dataset_locked_v1\val\masks_png

# 正式训练
D:\dev_tools\venv\Scripts\python.exe train.py --backbone vgg16_unet --imgsz 512 `
  --epochs 30 --patience 8 --num-workers 0 --lr 3e-4 --optimizer adamw `
  --loss dice --activation relu6 --unfreeze-last-stage --backbone-lr-mult 0.1 `
  --augment --seed 42 --run-name vgg_d_final `
  --train-img D:\course_works\AI\dataset_locked_v1\train\images_png `
  --train-mask D:\course_works\AI\dataset_locked_v1\train\masks_png `
  --val-img D:\course_works\AI\dataset_locked_v1\val\images_png `
  --val-mask D:\course_works\AI\dataset_locked_v1\val\masks_png

# 测试集评测(无 TTA)
D:\dev_tools\venv\Scripts\python.exe eval.py --checkpoint runs\vgg_d_final_best.pth `
  --test-img D:\course_works\AI\dataset_locked_v1\test\images_png `
  --test-mask D:\course_works\AI\dataset_locked_v1\test\masks_png `
  --num-workers 0 --save-csv runs\vgg_d_final_test_eval.csv

# 生成报告配图
D:\dev_tools\venv\Scripts\python.exe model2_report\plot_model2.py
```

**环境:**

- 本机安装的是 `paddlepaddle-gpu 3.3.1`(项目原计划 2.6,代码兼容)。paddle 3.3.1 的 `paddle/amp/grad_scaler.py` 第 470 行有 bug:AMP 检测到 inf/nan 打印日志时 `float(self._scale)` 会抛 `TypeError`(因为 `_scale` 是 shape (1,) 的张量)。修复:将该处 `float(self._scale)` 改为 `float(self._scale.item())`。**重装 paddle 会覆盖此补丁,需重新打。**
- venv 内只装 GPU 版 paddle,不要执行 `pip install -r requirements.txt`(首行 `paddlepaddle>=2.6` 会把 CPU 版装回来,与 GPU 版共用目录导致环境损坏)。
- CUDNN 警告:paddle 3.3.1 cu126 轮子按 CUDNN 9.9 编译,本机运行时为 9.5,训练未报错,可忽略。

***

## 附录 A 模型2 逐层卷积明细(共 24 个卷积层)

滤波器个数 = 输出通道数;滤波器深度 = 输入通道数。编码器沿用 paddle 预训练 VGG16,激活为 ReLU、无 BN;解码器 DoubleConv 为 Conv-BN-激活,激活默认 ReLU6(短训 d04 改为 SiLU)。降采样由 4 个 MaxPool2D(2×2,stride 2)完成,不在表内。

|  # | 层名             | 类型        | 滤波器个数 | 滤波器深度 | 核   | 步长 | 后接           |
| -: | -------------- | --------- | ----: | ----: | --- | -: | ------------ |
|  1 | `enc1.0`       | 标准卷积      |    64 |     3 | 3×3 |  1 | ReLU         |
|  2 | `enc1.2`       | 标准卷积      |    64 |    64 | 3×3 |  1 | ReLU         |
|  3 | `enc2.1`       | 标准卷积      |   128 |    64 | 3×3 |  1 | ReLU         |
|  4 | `enc2.3`       | 标准卷积      |   128 |   128 | 3×3 |  1 | ReLU         |
|  5 | `enc3.1`       | 标准卷积      |   256 |   128 | 3×3 |  1 | ReLU         |
|  6 | `enc3.3`       | 标准卷积      |   256 |   256 | 3×3 |  1 | ReLU         |
|  7 | `enc3.5`       | 标准卷积      |   256 |   256 | 3×3 |  1 | ReLU         |
|  8 | `enc4.1`       | 标准卷积      |   512 |   256 | 3×3 |  1 | ReLU         |
|  9 | `enc4.3`       | 标准卷积      |   512 |   512 | 3×3 |  1 | ReLU         |
| 10 | `enc4.5`       | 标准卷积      |   512 |   512 | 3×3 |  1 | ReLU         |
| 11 | `enc5.1`       | 标准卷积      |   512 |   512 | 3×3 |  1 | ReLU         |
| 12 | `enc5.3`       | 标准卷积      |   512 |   512 | 3×3 |  1 | ReLU         |
| 13 | `enc5.5`       | 标准卷积      |   512 |   512 | 3×3 |  1 | ReLU         |
| 14 | `dec5.block.0` | 标准卷积      |   512 |  1024 | 3×3 |  1 | BN→ReLU6     |
| 15 | `dec5.block.3` | 标准卷积      |   512 |   512 | 3×3 |  1 | BN→ReLU6     |
| 16 | `dec4.block.0` | 标准卷积      |   256 |   768 | 3×3 |  1 | BN→ReLU6     |
| 17 | `dec4.block.3` | 标准卷积      |   256 |   256 | 3×3 |  1 | BN→ReLU6     |
| 18 | `dec3.block.0` | 标准卷积      |   128 |   384 | 3×3 |  1 | BN→ReLU6     |
| 19 | `dec3.block.3` | 标准卷积      |   128 |   128 | 3×3 |  1 | BN→ReLU6     |
| 20 | `dec2.block.0` | 标准卷积      |    64 |   192 | 3×3 |  1 | BN→ReLU6     |
| 21 | `dec2.block.3` | 标准卷积      |    64 |    64 | 3×3 |  1 | BN→ReLU6     |
| 22 | `dec1.block.0` | 标准卷积      |    64 |    64 | 3×3 |  1 | BN→ReLU6     |
| 23 | `dec1.block.3` | 标准卷积      |    64 |    64 | 3×3 |  1 | BN→ReLU6     |
| 24 | `out`          | 逐点/1×1 卷积 |     7 |    64 | 1×1 |  1 | 无(输出 logits) |
