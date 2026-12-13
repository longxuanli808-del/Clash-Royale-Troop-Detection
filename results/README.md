# Clash Royale Model Training and Results

[Project overview](../README.md) · [Report](../report/final_report_group_16.pdf) · [中文](#皇室战争模型训练与结果)

I trained two YOLOv8n detectors on 3,000 paired layouts. The Filtered variant removed 4,471 targets with more than 50% foreground coverage. I fine-tuned each detector on 3,385 real frames. Both stages used the same 600 validation frames for checkpoint selection and a separate set of 817 test frames. [Synthetic statistics](summary.json) · [Validation frames](real_val.txt) · [Test frames](real_test.txt)

## Held-out test results

Scores are percentages. Each troop column reports its AP at IoU 0.50. The final column averages mAP across IoU thresholds from 0.50 to 0.95.

| Model | Ice golem AP50 | Musketeer AP50 | Skeleton AP50 | Hog rider AP50 | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 69.19 | 32.59 | 31.01 | 42.39 | 43.80 | 26.79 |
| Filtered | 67.52 | 35.52 | 42.01 | 40.67 | 46.43 | 28.01 |
| Baseline + real fine-tuning | 92.11 | 93.94 | 85.28 | 92.38 | **90.93** | 56.16 |
| Filtered + real fine-tuning | 90.48 | 94.08 | 84.36 | 91.37 | 90.07 | **56.23** |

Occlusion filtering improved synthetic-only mAP50 by 2.64 percentage points, with the largest class gain for skeletons at 11.00 points. Real fine-tuning yielded the larger improvement, bringing both models above 90% mAP50. The scores and differences use the underlying metrics in the CSV. [Full test results](test_results.csv)

| Model | Weights | Epoch log | Training | Test precision and recall | Test confusion matrix |
| --- | --- | --- | --- | --- | --- |
| Baseline | [baseline.pt](../weights/baseline.pt) | [CSV](baseline/results.csv) | [Curves](baseline/results.png) | [PR curve](baseline/BoxPR_curve.png) | [Matrix](baseline/confusion_matrix_normalized.png) |
| Filtered | [filtered.pt](../weights/filtered.pt) | [CSV](filtered/results.csv) | [Curves](filtered/results.png) | [PR curve](filtered/BoxPR_curve.png) | [Matrix](filtered/confusion_matrix_normalized.png) |
| Baseline + real fine-tuning | [baseline_finetuned.pt](../weights/baseline_finetuned.pt) | [CSV](baseline_finetuned/results.csv) | [Curves](baseline_finetuned/results.png) | [PR curve](baseline_finetuned/BoxPR_curve.png) | [Matrix](baseline_finetuned/confusion_matrix_normalized.png) |
| Filtered + real fine-tuning | [filtered_finetuned.pt](../weights/filtered_finetuned.pt) | [CSV](filtered_finetuned/results.csv) | [Curves](filtered_finetuned/results.png) | [PR curve](filtered_finetuned/BoxPR_curve.png) | [Matrix](filtered_finetuned/confusion_matrix_normalized.png) |

## Reproduce the experiment

Run the commands from the repository root with Python 3.10+ on Linux or macOS. The training and test commands use CUDA device 0. I trained on NVIDIA A100 MIG 20GB on ICRN. This directory contains archived results. Running the experiment writes new checkpoints and metrics under `runs/`.

### 1. Prepare the data

The commands check out the dataset revision used for the experiment. Start with a fresh checkout because the generator creates a new directory for each export.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/wty-yy/Clash-Royale-Detection-Dataset.git clash-royale-dataset
git -C clash-royale-dataset checkout 31b4151fedb1b914e99c3c122c16dca61cb2b905
python main.py
python main.py --split-only
python generate_synthetic.py --count 3000 --seed 543 --output output/synthetic_train
python finetune_real.py check
```

### 2. Train on the paired synthetic images

The two dataset configurations refer to the local exports. [Baseline YAML](../output/baseline.yaml) · [Filtered YAML](../output/filtered.yaml)

```bash
for variant in baseline filtered; do
  yolo detect train model=yolov8n.pt data="$PWD/output/$variant.yaml" \
    device=0 epochs=50 imgsz=640 batch=16 workers=2 seed=543 \
    project="$PWD/runs" name="$variant" || break
done
```

### 3. Fine-tune and evaluate

After both runs finish, [finetune_real.py](../finetune_real.py) loads each best checkpoint for 20 epochs of fine-tuning with AdamW, an initial learning rate of 0.0003, and mosaic disabled. The test command evaluates all four checkpoints and writes `runs/real_finetune/test_results.csv`. For a repeat run, supply the same fresh `--run-dir` to both commands.

```bash
python finetune_real.py train
python finetune_real.py test
```

### 4. Annotate a recording

After installing the dependencies, you can run [predict_video.py](../predict_video.py) on a portrait recording using the [included checkpoints](../weights/). You can skip data preparation and training. To use your own model, pass its `best.pt` path to `--weights`. The script selects CUDA, Apple MPS, or CPU and uses a confidence threshold of 0.35 by default. I ran the [two demo videos](https://uofi.box.com/s/gd4mhvpbcuhhlgcg6kmechkjctabj3f8) on Apple MPS. [Same frame at 17.5 seconds](figures/demo_17-5s.png)

```bash
python predict_video.py recording.mp4 --weights weights/baseline_finetuned.pt --output baseline.mp4
python predict_video.py recording.mp4 \
  --weights weights/filtered_finetuned.pt \
  --output filtered.mp4
```

---

# 皇室战争模型训练与结果

[项目总览](../README.md#皇室战争兵种检测中的遮挡过滤评估) · [项目报告](../report/final_report_group_16.pdf) · [English](#clash-royale-model-training-and-results)

我用 3,000 对合成场景分别训练两个 YOLOv8n 模型。Filtered 组移除了 4,471 个遮挡率超过 50% 的目标。随后，我用同一批 3,385 张真实截图微调两个模型。两个阶段都用 600 张验证图选择权重，最后在独立的 817 张测试图上评估。[合成统计](summary.json) · [验证集清单](real_val.txt) · [测试集清单](real_test.txt)

## 真实测试集结果

表中数值均为百分比。各兵种列是 IoU 门槛为 0.50 时的 AP，最后一列是在 0.50–0.95 的多个 IoU 门槛下计算的平均 mAP。

| 模型 | 戈仑冰人 AP50 | 火枪手 AP50 | 骷髅兵 AP50 | 野猪骑士 AP50 | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 69.19 | 32.59 | 31.01 | 42.39 | 43.80 | 26.79 |
| Filtered | 67.52 | 35.52 | 42.01 | 40.67 | 46.43 | 28.01 |
| Baseline + 真实图微调 | 92.11 | 93.94 | 85.28 | 92.38 | **90.93** | 56.16 |
| Filtered + 真实图微调 | 90.48 | 94.08 | 84.36 | 91.37 | 90.07 | **56.23** |

遮挡过滤使纯合成训练的 mAP50 提高了 **2.64 个百分点**，其中骷髅兵的 AP50 提升最大，为 **11.00 个百分点**。加入真实图微调后，两组 mAP50 都超过了 **90%**。差值由 CSV 中未经四舍五入的分数计算。 [完整测试结果](test_results.csv)

| 模型 | 权重 | 训练记录 | 训练曲线 | 测试集 PR 曲线 | 归一化混淆矩阵 |
| --- | --- | --- | --- | --- | --- |
| Baseline | [baseline.pt](../weights/baseline.pt) | [CSV](baseline/results.csv) | [曲线](baseline/results.png) | [精确率与召回率](baseline/BoxPR_curve.png) | [混淆矩阵](baseline/confusion_matrix_normalized.png) |
| Filtered | [filtered.pt](../weights/filtered.pt) | [CSV](filtered/results.csv) | [曲线](filtered/results.png) | [精确率与召回率](filtered/BoxPR_curve.png) | [混淆矩阵](filtered/confusion_matrix_normalized.png) |
| Baseline + 真实图微调 | [baseline_finetuned.pt](../weights/baseline_finetuned.pt) | [CSV](baseline_finetuned/results.csv) | [曲线](baseline_finetuned/results.png) | [精确率与召回率](baseline_finetuned/BoxPR_curve.png) | [混淆矩阵](baseline_finetuned/confusion_matrix_normalized.png) |
| Filtered + 真实图微调 | [filtered_finetuned.pt](../weights/filtered_finetuned.pt) | [CSV](filtered_finetuned/results.csv) | [曲线](filtered_finetuned/results.png) | [精确率与召回率](filtered_finetuned/BoxPR_curve.png) | [混淆矩阵](filtered_finetuned/confusion_matrix_normalized.png) |

## 复现实验

下列命令从仓库根目录运行。数据准备适用于 Linux 或 macOS，使用 Python 3.10 及以上版本。训练和测试使用 CUDA 设备 0，原实验在 ICRN 的 NVIDIA A100 MIG 20GB 上完成。本目录保存历史结果，新训练的权重和指标写入 `runs/`。

### 1. 准备数据

下面的命令会下载公开数据集并切换到实验使用的版本。合成脚本要求输出目录尚未创建，建议从新克隆的仓库开始。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/wty-yy/Clash-Royale-Detection-Dataset.git clash-royale-dataset
git -C clash-royale-dataset checkout 31b4151fedb1b914e99c3c122c16dca61cb2b905
python main.py
python main.py --split-only
python generate_synthetic.py --count 3000 --seed 543 --output output/synthetic_train
python finetune_real.py check
```

### 2. 训练两个合成数据模型

两份配置文件指向上一步生成的数据。[Baseline 配置](../output/baseline.yaml) · [Filtered 配置](../output/filtered.yaml)

```bash
for variant in baseline filtered; do
  yolo detect train model=yolov8n.pt data="$PWD/output/$variant.yaml" \
    device=0 epochs=50 imgsz=640 batch=16 workers=2 seed=543 \
    project="$PWD/runs" name="$variant" || break
done
```

### 3. 微调和测试

两个模型训练完成后，[finetune_real.py](../finetune_real.py) 从各自的最佳权重开始微调 20 轮，使用 AdamW，初始学习率为 0.0003，关闭 Mosaic。测试命令会评估四份权重，并将结果写入 `runs/real_finetune/test_results.csv`。重复实验时，给两条命令的 `--run-dir` 参数指定相同的新目录。

```bash
python finetune_real.py train
python finetune_real.py test
```

### 4. 录屏推理

装好依赖后，可以直接用[仓库中的权重](../weights/)和 [predict_video.py](../predict_video.py) 处理竖屏录屏，无需准备数据或训练模型。若要使用自己训练的模型，把 `--weights` 后面的路径换成对应的 `best.pt` 即可。脚本会自动选择 CUDA、Apple MPS 或 CPU，默认置信度门槛为 0.35。我使用 Apple MPS 生成了[两份演示视频](https://uofi.box.com/s/gd4mhvpbcuhhlgcg6kmechkjctabj3f8)。[第 17.5 秒的同帧对比](figures/demo_17-5s.png)

```bash
python predict_video.py recording.mp4 --weights weights/baseline_finetuned.pt --output baseline.mp4
python predict_video.py recording.mp4 \
  --weights weights/filtered_finetuned.pt \
  --output filtered.mp4
```
