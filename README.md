# SirliMax-ResNet

深空摄影的配对后期训练工具。输入是**线性叠加 FITS**，训练目标是**同一批亮场制作的后期成片**。小型残差 U-Net 同时读取压缩后的线性 RGB 和固定拉伸生成的基础成片，只预测相对于基础成片的修正量。

模型输出是用于观看的 sRGB，不是测光数据，也不替代暗场、平场或亮场叠加。请保留原始线性 FITS。

## 安装与 RTX 加速

Windows PowerShell，在仓库根目录运行。已有 `.venv` 时可跳过创建；更新项目后重新安装依赖：

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e '.[onnx]'
& $py -m sirlimax --help
```

需要 Python 3.10 或更新版本。`[onnx]` 提供 ONNX 导出和运行时验证依赖；只训练或使用 PyTorch 推理时可改为 `-e .`。

训练和推理支持 NVIDIA RTX 的 **PyTorch/CUDA** 加速，无需 RTXNS 或 Slang。`--device auto` 优先选 CUDA，否则使用 CPU；`--device cuda` 显式要求使用 GPU。若新环境检测不到 CUDA，按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)给同一环境安装与显卡驱动兼容的 CUDA 版 PyTorch，然后检查：

```powershell
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

当前未显式启用 AMP 混合精度；FITS 校准、配准、叠加和 ONNX 导出仍在 CPU 上。

## 用 M15 跑通流程

从[下载清单](deep_sky_downloads.md)的 **044 M15** 下载两个 ZIP 和 `M15.jpg`，原样放在 `datasets/044_M15/`，无需解压。下面用缩小版跑通管线；输出目录已存在时，请换一个输出名或直接复用现有产物。

```powershell
$d = 'datasets/044_M15'
& $py -m sirlimax stack-rgb `
  --lights "$d/M15_60sec_1x1_RGB.zip" --calibration "$d/Calibration_Masters_G90.zip" `
  --output "$d/source_bin8.fits" --bin 8

& $py -m sirlimax prepare `
  --source "$d/source_bin8.fits" --target "$d/M15.jpg" `
  --field M15 --align --max-side 512 --output "$d/pair_preview"

& $py -m sirlimax train --train "$d/pair_preview" --train-only `
  --epochs 1 --steps 2 --batch 1 --patch 64 --run runs/m15_smoke

& $py -m sirlimax infer --source "$d/source_bin8.fits" `
  --checkpoint runs/m15_smoke/last.pt --output runs/m15_smoke/enhanced.png `
  --baseline runs/m15_smoke/baseline.png

& $py -m sirlimax export-onnx --checkpoint runs/m15_smoke/last.pt `
  --output runs/m15_smoke/sirlimax.onnx
```

`stack-rgb` 适用于 M15 这种**分 R/G/B 滤镜拍摄的单色亮场**与匹配主校准帧，不用于 Seestar 的 Bayer 单帧。如果已有 Seestar 线性叠加 FITS 或 Siril 导出的线性叠加结果，直接从 `prepare` 开始。源 FITS 可以是单色二维图像或轴顺序为 `(3, H, W)` 的 RGB 数据；参考图需为三通道 8/16-bit sRGB。已经对齐且尺寸相同的配对可不传 `--align`。

`--train-only` 仅用于没有独立验证集时检查流程，M15 的两步训练不代表成片质量。收齐多组数据后，用独立天区正式训练，例如（先生成对应目录）：

```powershell
& $py -m sirlimax train --train datasets/pairs/M15 datasets/pairs/M45 `
  --val datasets/pairs/M42 --run runs/heldout --device auto
```

同一天区的不同夜晚、裁切或不同设备版本应使用相同的 `--field`，不能跨训练集与验证集。训练输出 `last.pt` 和 `metrics.jsonl`；提供验证集后，还会按验证 MAE 保存 `best.pt`、记录固定后期基线的 `baseline_val_mae`。除误差外，检查暗星、淡星云和背景假结构；公开数据不能代替独立的 Seestar 验证集。

## 训练配置

在 [`configs/train.toml`](configs/train.toml) 里集中设置训练数据、验证模式、输出目录、轮数、步数、批大小、图块大小、学习率和设备。示例引用上面的 M15 配对，使用 `train_only = true`，不产生独立验证指标。

```powershell
& $py -m sirlimax train --config configs/train.toml
```

优先级是 **命令行 > TOML > 内置默认值**。例如改用 12 轮并写入新目录：

```powershell
& $py -m sirlimax train --config configs/train.toml --epochs 12 --run runs/m15_config_12
```

TOML 中的相对路径以配置文件所在目录为基准，命令行路径仍以当前目录为基准。不传 `--config` 时原有命令可照常使用。正式训练时删除 `train_only = true`，再设置 `val = ["../datasets/pairs/M42"]` 等独立天区的配对目录。

## 部署与验证

ONNX 文件只包含网络，输入为固定大小的 `NCHW float32` 六通道图块，由线性压缩 RGB 和基础 sRGB 各三通道组成。导出的 JSON 记录通道顺序、图块和重叠边距；Rust 接入时应复用或复现 [`preprocess`](sirlimax/images.py) 的整图预处理，而不是直接向 ONNX 传 FITS 像素。

```powershell
& $py -m unittest discover -s tests -v
```

## 数据与许可

[下载清单](deep_sky_downloads.md)和 [CSV 索引](deep_sky_pairs.csv)记录了亮场包、同源成片与来源。代码使用 [MIT](LICENSE) 许可；第三方照片、亮场和校准数据不受本项目许可证授权，按各来源条款核对训练与发布权限。原始数据、权重和训练产物不纳入 Git。
