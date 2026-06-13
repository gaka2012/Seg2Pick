# Seg2Pick 环境配置说明

本文记录当前项目的环境配置方式，适用于：

- 核心训练脚本：`my_model_train.py`
- 本地依赖包：`reverb-main`
- Conda 环境：`Seg2Pick`

## 1. 创建 Conda 环境

在项目根目录执行：

```bash
cd /data/home/zhipeng/software/4-Seg2Pick
conda env create -f reverb-main/environment.yml
conda activate Seg2Pick
```

`environment.yml` 已经包含大部分训练需要的第三方依赖，例如：

- `torch`
- `torchvision`
- `pytorch-lightning`
- `wandb`
- `segmentation-models-pytorch`
- `h5py`
- `pycocotools`

## 2. 让 Python 找到本地 reverb 包

`reverb` 包的真实源码目录是：

```bash
/data/home/zhipeng/software/4-Seg2Pick/reverb-main/src/reverb
```

因此可以不执行 `pip install -e ./reverb-main`，直接把 `src` 加到 `PYTHONPATH`：

```bash
cd /data/home/zhipeng/software/4-Seg2Pick
conda activate Seg2Pick
export PYTHONPATH=$PWD/reverb-main/src:$PYTHONPATH
```

验证：

```bash
python -c "import reverb; print(reverb.__file__)"
```

如果输出类似下面路径，就说明 `reverb` 已经可以被当前环境导入：

```text
/data/home/zhipeng/software/4-Seg2Pick/reverb-main/src/reverb/__init__.py
```

## 3. 补充安装缺失依赖

`my_model_train.py` 中有：

```python
from torchinfo import summary
```

如果环境中没有 `torchinfo`，执行：

```bash
pip install torchinfo -i https://pypi.tuna.tsinghua.edu.cn/simple
```

`reverb-main/src/reverb/training/pl_models.py` 还会导入 `torcheval`。如果环境中没有 `torcheval`，执行：

```bash
pip install torcheval -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 4. 运行训练脚本

```bash
cd /data/home/zhipeng/software/4-Seg2Pick
conda activate Seg2Pick
export PYTHONPATH=$PWD/reverb-main/src:$PYTHONPATH
python my_model_train.py
```

当前 `my_model_train.py` 会按不同随机种子循环训练多轮：

```python
for xx in range(1, 6):
```

输出模型名类似：

```text
no_imagenet_model_12
no_imagenet_model_13
no_imagenet_model_14
no_imagenet_model_15
no_imagenet_model_16
```

如果不想覆盖旧结果，运行前应修改 `run_name` 或调整 `xx` 范围。

## 5. 训练需要的文件和数据

当前训练依赖以下文件和目录：

```text
my_model_train.py
reverb-main/src/reverb/
reverb-main/src/reverb/training/dataloaders.py
reverb-main/src/reverb/training/pl_models.py
data/train/training_label.json
data/train/288/0_Specs_data/*.h5
```

其中：

- `data/train/training_label.json` 是 COCO 格式标注文件。
- `training_label.json` 中的 `images[*].file_name` 指向 H5 频谱文件。
- H5 文件需要包含数据集 `spectrogram_array`。
- 当前 `dataloaders.py` 会读取 `data/train/training_label.json`。
- 当前 H5 样本形状为 `(399, 468)`，经过 padding 后进入模型的形状约为 `(1, 416, 480)`。

快速检查数据是否齐全：

```bash
cd /data/home/zhipeng/software/4-Seg2Pick
find data/train/288/0_Specs_data -maxdepth 1 -type f -name '*.h5' | wc -l
python - <<'PY'
import json, os
d = json.load(open("data/train/training_label.json"))
missing = [im["file_name"] for im in d["images"] if not os.path.exists(im["file_name"])]
print("images:", len(d["images"]))
print("annotations:", len(d["annotations"]))
print("missing h5:", len(missing))
print(missing[:5])
PY
```

## 6. 大致训练思路

当前训练流程如下：

1. 读取 `data/train/training_label.json`，获得 288 个样本索引。
2. 对每个随机种子重新打乱索引，并划分训练集、验证集、测试集。
3. `RawDataDataset` 读取 H5 中的 `spectrogram_array`，上下翻转并 padding。
4. `load_image_mask` 根据 COCO 标注生成二维 mask。
5. `ClipZeroOneScaler(-250, -150)` 对输入频谱归一化。
6. `resonance_classification_mask_transform` 只保留类别值为 1 的区域，其余类别都当背景。
7. 使用 `segmentation_models_pytorch.Unet`，encoder 为 `resnet18`，输入通道为 1，输出类别数为 2。
8. 使用 `CrossEntropyLoss(reduction='none')`，并通过类别权重 `[0.5, 1]` 强化目标类。
9. 使用 PyTorch Lightning 训练 50 个 epoch。
10. 每个 epoch 在验证集和测试集上计算 IoU，并记录到 W&B offline 和 CSV。
11. `ModelCheckpoint` 根据 `val_loss` 保存最佳模型。

## 7. 训练输出位置

训练后主要输出在：

```text
checkpoints/<run_name>/init.ckpt
checkpoints/<run_name>/best_model.ckpt
logs/no_imagenet_1/version_*/metrics.csv
wandb/offline-run-*/
```

含义：

- `init.ckpt`：训练前的初始化权重。
- `best_model.ckpt`：按验证集 `val_loss` 最小保存的最佳模型。
- `metrics.csv`：Lightning 的 CSV 指标记录。
- `wandb/offline-run-*`：W&B 离线日志。

查看最近训练结果：

```bash
find checkpoints -maxdepth 3 -type f -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' | sort | tail
find logs -maxdepth 5 -type f -name 'metrics.csv' -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' | sort | tail
find wandb -maxdepth 3 -type f -name 'wandb-summary.json' -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' | sort | tail
```

## 8. 当前代码注意事项

`PYTHONPATH` 必须设置，否则会报：

```text
ModuleNotFoundError: No module named 'reverb'
```

当前代码中：

```python
encoder_weights='imagenet'
```

会加载 ImageNet 预训练权重；但后面又执行：

```python
for m in model.encoder.modules():
    if hasattr(m, 'reset_parameters'):
        m.reset_parameters()
```

这会把 encoder 重置为随机初始化。因此当前实验逻辑实际接近 `no_imagenet`。如果想更直接地做无预训练实验，可以把模型定义改为：

```python
model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=1,
    classes=2,
)
```

如果保留 `encoder_weights='imagenet'`，需要本地已有 ResNet18 权重缓存，或运行环境能联网下载权重。

当前代码会重复训练多个 seed，并且可能覆盖已有同名 checkpoint。正式跑实验前应确认：

- `run_name` 是否会覆盖旧目录。
- `logs/no_imagenet_1/version_*` 是否需要备份。
- `wandb/offline-run-*` 是否需要同步或归档。

## 9. 预测流程说明

当前预测入口是：

```bash
python predict_process.py
```

`predict_process.py` 当前用于对已经生成好的时频 H5 数据进行模型预测和画图。也就是说，本次运行默认已经跳过从原始 `mseed` 数据开始的前处理步骤，直接使用已有的 `./data/test/<YYYY.JJJ>.CHZ/0_Specs_data/*.h5` 作为模型输入。

可以在 `predict_process.py` 文件开头加入如下整体说明：

```python
"""
Prediction workflow for Seg2Pick.

This script processes one or more Julian days and runs the trained Seg2Pick
model on pre-generated spectrogram h5 files.

Current workflow:
1. Define the target Julian day(s), for example 2022.263.
2. Skip raw mseed preprocessing because the spectrogram h5 files already exist.
3. Run model inference on ./data/test/<day>.CHZ/0_Specs_data.
4. Save predicted mask h5 files to ./data/my_model_result/<day>.CHZ.
5. Plot the original spectrograms with predicted boxes overlaid.

Expected input:
- Spectrogram h5 files:
  ./data/test/<YYYY.JJJ>.CHZ/0_Specs_data/*.h5

Model checkpoint:
- ./best_model/checkpoints/my_model/run_0/best_model.ckpt

Main output:
- Predicted mask h5 files:
  ./data/my_model_result/<YYYY.JJJ>.CHZ/*.h5
- Result figures:
  ./data/result_figure/<YYYY.JJJ>.CHZ/*.png

Optional preprocessing:
The commented flag_combinations block can be enabled if starting from raw mseed
data. It can merge raw mseed data, slice it, and generate spectrogram h5 files.
For the current run this step is skipped because the h5 inputs have already
been generated.

Run:
  python predict_process.py
"""
```

其中，`flag_combinations` 那段被注释掉的代码是可选前处理流程：

1. 合并原始 `mseed` 数据。
2. 对 CHZ 分量生成带 overlap 的时频数据。
3. 对 CHZ 分量生成不带 overlap 的时频数据。
4. 对三分量数据生成供 PhaseNet 使用的切片数据。

如果已经有输入 H5 文件，则保持：

```python
flag_combinations = []
```

这样脚本只会执行后面的预测和画图：

```python
predict_data(julday_str, cha_name_list)
predict_plot_2_figure(julday_str)
```

## 10. 标注流程说明

当前标注入口是：

```bash
python label_data.py
```

`label_data.py` 的核心作用是交互式制作训练标签。它不是训练脚本，也不是模型预测脚本，而是用于从已有时频 H5 中筛选并人工修正地震信号的矩形框标注。

可以在 `label_data.py` 文件开头加入如下整体说明：

```python
"""
Interactive labeling workflow for Seg2Pick training data.

This script prepares and labels spectrogram data for Seg2Pick. It can optionally
generate spectrogram h5 files from raw mseed data, but the current workflow uses
pre-generated h5 files and focuses on interactive labeling.

Current workflow:
1. Define spectrogram parameters, including 10-minute slices and output shape
   (399, 468).
2. Optionally generate spectrogram h5 files and sliced mseed files from raw CHZ
   mseed data and matching RESP files.
3. Load existing spectrogram h5 files from ./data/0-SJ01/0_Specs_data.
4. Load matching sliced mseed files from ./data/0-SJ01/0_Slice_st_data.
5. Use existing PNG files in ./data/0-SJ01/0_Spec_plot to decide which
   spectrograms should be labeled.
6. For each selected spectrogram, estimate an initial earthquake box from column
   and row energy statistics.
7. Open an interactive figure where the user can adjust the box:
   - use the top-left subplot to fix the time range with "Fix X";
   - use the bottom-left subplot to fix the frequency range with "Fix Y";
   - the spectrogram on the right shows the current label box.
8. Save the finalized label coordinates to fixed_points.txt.

Expected input:
- Raw CHZ mseed and RESP files, if regenerating h5 files:
  ./data/label_data/
- Existing spectrogram h5 files:
  ./data/0-SJ01/0_Specs_data/*.h5
- Matching sliced mseed files:
  ./data/0-SJ01/0_Slice_st_data/*.mseed
- Optional PNG files used to select which images need labeling:
  ./data/0-SJ01/0_Spec_plot/*.png

Main output:
- Label coordinates:
  fixed_points.txt
- Annotated preview figures:
  day_<index>_annotated.svg

Notes:
- The generate_h5(...) call is currently commented out. Enable it only when
  starting from raw mseed data.
- The script stops at the first exit(), so code after that point is legacy or
  experimental and is not part of the current labeling workflow.
"""
```

当前 `label_data.py` 的实际流程如下：

1. 设置时频参数，例如 10 分钟切片、输出尺寸 `(399, 468)`。
2. 可选地从 `./data/label_data/` 中的原始 `mseed` 和 RESP 文件生成 H5。
3. 当前默认跳过 H5 生成，直接读取 `./data/0-SJ01/0_Specs_data/*.h5`。
4. 根据 H5 文件名读取对应的 `./data/0-SJ01/0_Slice_st_data/*.mseed`。
5. 根据 `./data/0-SJ01/0_Spec_plot/*.png` 判断哪些图需要标注。
6. 对每张候选图按列能量和行能量自动估计一个初始矩形框。
7. 打开交互图，通过 `Fix X` 固定时间范围，通过 `Fix Y` 固定频率高度。
8. 将最终标注框坐标写入 `fixed_points.txt`。

如果已经生成好 H5 文件，则保持下面两行注释状态：

```python
#generate_h5(mseed_files,resp_data_path,specs,spec_data_dir,st_out_dir,datetimes)
#exit()
```

如果要从原始 `mseed` 重新生成 H5，则取消这两行注释，先跑完 H5 生成流程；生成完成后再重新注释掉，进入后面的交互式标注流程。
