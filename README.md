# Project 1：用 NumPy 复现 CLIP ViT-B-32 图像编码器

在不使用 PyTorch / OpenCLIP 的前提下，只用 **NumPy** 补全 `image_encoder.py` 的六个 TODO，
实现 OpenCLIP ViT-B-32 图像塔的前向计算。参数由课程提供且固定；
验收标准是与独立 PyTorch FP32 参考逐阶段数值一致。

```text
images [B,3,224,224] → patches [B,49,3072] → tokens [B,50,768] → output [B,512]
```

## 项目功能

- 六个 TODO 实现：patch 切分、多头拆分、缩放点积注意力与多头合并、
  Transformer 双残差、CLS 与位置嵌入、CLS 后归一化与输出投影；
- 输出 `[B,512]` 的**单位长度** token，即最终项目图文检索里使用的那一行；
- 八个阶段（assets / preprocess / patches / tokens / block0 / last_tokens / output / batch）
  全部 PASS，具体误差见下表；
- 实现与 batch 顺序无关：乱序、重复图的批量推理与逐张推理结果一致。

## 环境与依赖

| 项目 | 说明 |
| --- | --- |
| Python | 3.9 及以上（实测 3.14.10） |
| 依赖 | `numpy`、`Pillow`（课堂示例另需 `imageio`），见 `requirements.txt` |
| 运行环境 | 无需 GPU、无需 PyTorch、无需联网 |

```bash
python -m pip install -r requirements.txt
```

## 快速开始

```bash
python check.py --stage assets        # 校验 152 个张量与 10 张图片的哈希
python check.py --stage patches       # [B,3,224,224] -> [B,49,3072]
python check.py --stage tokens        # -> [B,50,768]（含 CLS 与位置嵌入）
python check.py --stage block0        # 第 1 个 Transformer 块
python check.py --stage last_tokens   # 12 层之后的内部 token
python check.py --stage output        # 最终 [B,512]
python check.py --stage batch         # 乱序 + 重复图的一致性
python check.py --stage all           # 一次跑完八个阶段
python run.py --output output_tokens.npz   # 保存提交用的输出
```

## 目录结构

```text
.
├── image_encoder.py      # 本次唯一需要补全的文件（六个 TODO 已实现）
├── helpers.py            # LayerNorm / GELU / softmax / unit_vector（提供，未改动）
├── preprocess_image.py   # resize + center crop + 归一化（提供）
├── runtime.py            # 权重、图片与参考数据的加载
├── check.py              # 八阶段数值核对（参考数据只在这里使用）
├── run.py                # 批量推理并保存 npz
├── config.json           # 架构参数（224 / 32 / 768 / 12 头 / 12 层 / 50 token / 512）
├── weights/              # image_encoder.npz：152 个视觉张量，87,849,216 个 float32
├── assets/               # 10 张图片、images.json、reference_outputs.npz
├── practice/             # 12 道 NumPy 练习（热身，非本次提交内容）
├── lecture-demos/        # 课堂示例
└── report/               # 实验报告 report_project1.tex / .pdf
```

## 实现要点

| TODO | 方法 | 形状 |
| --- | --- | --- |
| 01 patchify | `reshape(B,3,7,32,7,32)` → `transpose(0,2,4,1,3,5)` → 展平 | `[B,3,224,224]` → `[B,49,3072]` |
| 02 split_heads | `reshape(B,N,12,64)` → `transpose(0,2,1,3)` | `[B,N,768]` → `[B,12,N,64]` |
| 03 attention | `q @ k^T / sqrt(64)` → softmax → `@ v` → 合并 → `out_proj` | `[B,12,N,N]` → `[B,N,768]` |
| 04 block | `residual = x + attn`，再 `residual + MLP` | 全程 `[B,N,768]`，隐层 `[B,N,3072]` |
| 05 embed | `patches @ patch_weight.T`（无 bias）+ CLS + position | `[B,49,768]` → `[B,50,768]` |
| 06 output | `tokens[:,0]` → `ln_post` → `@ visual.proj` → `unit_vector` | `[B,50,768]` → `[B,512]` |

权重方向：除 `visual.proj` 是 `[in,out]` 外，其余线性层都是 `[out,in]`，统一右乘 `weight.T`；
`conv1.weight` 从 `[768,3,32,32]` reshape 成 `[768,3072]`。

## 实测结果

| 阶段 | 输出 shape | max_abs | 容差 |
| --- | --- | --- | --- |
| preprocess | `(10,3,224,224)` | `0.000e+00` | `2e-06` |
| patches | `(2,49,3072)` | `0.000e+00` | `2e-04` |
| tokens | `(2,50,768)` | `4.005e-05` | `2e-04` |
| block0 | `(2,50,768)` | `7.063e-06` | `2e-04` |
| last_tokens | `(2,50,768)` | `4.768e-05` | `2e-04` |
| output | `(10,512)` | `5.439e-07` | `2e-05` |
| batch | `(3,512)` | `4.619e-07` | `2e-05` |

性能（本机单线程）：10 张图一次前向约 50 s，其中 `patchify` 仅 1.6 ms，
瓶颈是 12 层的线性层（单次 `fc1` 约 52 ms、约 4.5 GFLOPS）。

## 数据与权重

- `weights/image_encoder.npz`（约 326 MB）与 `assets/` 由课程附件提供，
  体积较大，**不随仓库提交**；按附件说明放回同名目录即可复现。
- `assets/reference_outputs.npz` 只被 `check.py` 用于比较，推理过程不读取它。



## 提交记录

代码、报告与 README 已提交，保留真实 commit 历史。
