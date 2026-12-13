# Evaluating Occlusion Filtering for Troop Detection in Clash Royale

This is my individual computer vision project for CS 543. I tested whether removing heavily occluded troops from synthetic training images improves detection in real Clash Royale gameplay. I also measured how much each detector improved after fine-tuning on labeled real gameplay.

[Final report](report/final_report_group_16.pdf) · [Training and results](results/README.md) · [Dataset documentation](https://github.com/wty-yy/Clash-Royale-Detection-Dataset) · [Test results CSV](results/test_results.csv) · [中文](#皇室战争兵种检测中的遮挡过滤评估)

## Dataset and task

I reused the [Clash Royale Detection Dataset](https://github.com/wty-yy/Clash-Royale-Detection-Dataset) provided by wty-yy. Its troop sprites and arena backgrounds supplied the synthetic images, and its annotated gameplay screenshots supplied the real training, validation, and test images. The compositing approach is adapted from [KataCR](https://github.com/wty-yy/KataCR).

The four detection classes are **Ice Golem**, **Musketeer**, **Skeleton**, and **Hog Rider**.

| Split | Images | Purpose |
| --- | ---: | --- |
| Synthetic Baseline | 3,000 | Train on the original composited layouts |
| Synthetic Filtered | 3,000 | Train on the same layouts with heavily occluded troops removed |
| Real fine-tuning | 3,385 | Fine-tune both detectors on the same real screenshots |
| Real validation | 600 | Select the best checkpoint for each run |
| Real test | 817 | Compare all four checkpoints on held-out gameplay |

The real splits use distinct source video groups. Validation uses 600 frames from `OYASSU_20230212_episodes`. Testing uses 260 frames from `OYASSU_20230203_episodes` and 557 from `OYASSU_20230305_episodes`. The fine-tuning set contains screenshots with at least one target instance from the remaining video groups. The [validation manifest](results/real_val.txt) and [test manifest](results/real_test.txt) record the exact frames.

## Method

The generator renders each scene twice from the same background, troop sprites, placements, and layer order. For each troop, it measures the fraction of its in-frame foreground pixels covered by troops in front. The Filtered version removes a troop and its bounding box if that fraction exceeds **50%**, then renders the remaining troops. This removed **4,471 of 13,469 boxes** across **1,470** of the 3,000 paired scenes.

| Class | Baseline boxes | Filtered boxes | Removed |
| --- | ---: | ---: | ---: |
| Ice Golem | 3,433 | 2,418 | 1,015 |
| Musketeer | 3,366 | 2,149 | 1,217 |
| Skeleton | 3,342 | 1,980 | 1,362 |
| Hog Rider | 3,328 | 2,451 | 877 |

![Baseline and Filtered labels for the same scene](results/figures/synthetic_scene_0000.png)

[Full generator statistics](results/summary.json)

Both detectors start from the same `yolov8n.pt` weights and train for 50 epochs with the same settings. I then fine-tuned each validation-selected checkpoint for 20 epochs on the same real training split. All four training runs use an image size of 640, a batch size of 16, and seed 543. Training used NVIDIA A100 MIG 20GB on ICRN.

## Held-out test results

The four class columns report `AP@0.50`. All scores are percentages.

| Model | `mAP@0.50` | `mAP@0.50:0.95` | Ice Golem | Musketeer | Skeleton | Hog Rider |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Baseline](weights/baseline.pt) | 43.80 | 26.79 | 69.19 | 32.59 | 31.01 | 42.39 |
| [Filtered](weights/filtered.pt) | 46.43 | 28.01 | 67.52 | 35.52 | 42.01 | 40.67 |
| [Baseline with real fine-tuning](weights/baseline_finetuned.pt) | **90.93** | 56.16 | 92.11 | 93.94 | 85.28 | 92.38 |
| [Filtered with real fine-tuning](weights/filtered_finetuned.pt) | 90.07 | **56.23** | 90.48 | 94.08 | 84.36 | 91.37 |

Occlusion filtering improved synthetic-only `mAP@0.50` by **2.64 percentage points**, calculated from the unrounded scores. The per-class effect varied, with a gain for Skeleton and Musketeer and a decrease for Ice Golem and Hog Rider. Fine-tuning improved `mAP@0.50` by **47.13 points** for Baseline and **43.64 points** for Filtered. The two fine-tuned models achieved similar overall results on this test split. [Unrounded scores](results/test_results.csv)

## Qualitative examples

### Held-out gameplay

The three panels show the ground truth, the synthetic-only Baseline, and the same detector after real fine-tuning. Both detect the Hog Rider. The fine-tuned detector also suppresses the false positives on the towers. In a [second test frame](results/figures/heldout_fireball.png), it misses a Hog Rider partly hidden by a Fireball.

![Ground truth and Baseline predictions before and after fine-tuning](results/figures/heldout_triplet.png)

### Synchronized gameplay example

I ran both fine-tuned models on a separate gameplay recording. The figure shows the same frame at 17.5 seconds with a shared confidence threshold of 0.35. Both models display all four target classes in that frame. [Side-by-side screenshot](results/figures/demo_17-5s.png)

The Illinois Box folder contains two annotated videos from the same 32-second gameplay recording, one for the fine-tuned Baseline and one for the fine-tuned Filtered model.

<https://uofi.box.com/s/gd4mhvpbcuhhlgcg6kmechkjctabj3f8>

![Baseline and Filtered fine-tuned predictions on the same gameplay frame](results/figures/demo_17-5s.png)

## Reproducing the experiment

The model names in the results table link to all four [checkpoints](weights/). To try the fine-tuned Baseline on a portrait gameplay video, run these commands from the repository root. Replace `recording.mp4` with your video file.

```bash
python -m pip install -r requirements.txt
python predict_video.py recording.mp4 --weights weights/baseline_finetuned.pt --output detected.mp4
```

The [training guide](results/README.md) covers data preparation, both training stages, evaluation, and video inference with either fine-tuned model.

| Script | Purpose |
| --- | --- |
| [main.py](main.py) | Convert annotations and write real validation and test splits |
| [generate_synthetic.py](generate_synthetic.py) | Render paired training images and labels |
| [troop_labels.py](troop_labels.py) | Share class IDs and draw label previews |
| [finetune_real.py](finetune_real.py) | Check splits, fine-tune both models, and test four checkpoints |
| [predict_video.py](predict_video.py) | Annotate a recording using a trained checkpoint |

The filtering method is adapted from [Wu et al., *Playing Non-Embedded Card-Based Games with Reinforcement Learning*](https://arxiv.org/abs/2504.04783). The dataset authors' [license](results/DATASET-LICENSE.txt) accompanies the example images.

---

# 皇室战争兵种检测中的遮挡过滤评估

这是我独立完成的 CS 543 计算机视觉课程项目。我研究了在合成训练图中移除严重遮挡的兵种，能否改善模型在真实《皇室战争》对局中的检测效果。我也比较了两个模型使用真实标注图微调前后的表现。

[English](#evaluating-occlusion-filtering-for-troop-detection-in-clash-royale) · [项目报告](report/final_report_group_16.pdf) · [训练与结果](results/README.md) · [数据集说明](https://github.com/wty-yy/Clash-Royale-Detection-Dataset) · [测试结果 CSV](results/test_results.csv)

## 数据集与任务

我使用了 wty-yy 提供的 [Clash Royale Detection Dataset](https://github.com/wty-yy/Clash-Royale-Detection-Dataset)。其中的兵种切片和场景背景用于生成合成训练图，带标注的真实对局截图用于微调、验证和测试。图像合成方法参考了 [KataCR](https://github.com/wty-yy/KataCR)。

模型检测四种兵种，分别是 **戈仑冰人**、**火枪手**、**骷髅兵**和**野猪骑士**。

| 数据划分 | 图片数 | 用途 |
| --- | ---: | --- |
| Baseline 合成训练集 | 3,000 | 使用原始合成场景训练 |
| Filtered 合成训练集 | 3,000 | 使用同一批场景移除严重遮挡单位后的版本训练 |
| 真实微调集 | 3,385 | 用同一批真实截图分别微调两个模型 |
| 真实验证集 | 600 | 为每次训练选出最佳权重 |
| 真实测试集 | 817 | 在留出的真实对局中比较四个模型 |

真实数据按源视频划分。验证集的 600 帧来自 `OYASSU_20230212_episodes`。测试集包含 `OYASSU_20230203_episodes` 的 260 帧和 `OYASSU_20230305_episodes` 的 557 帧。微调集来自其余视频组，每张图至少包含一个目标。具体帧记录在[验证集清单](results/real_val.txt)和[测试集清单](results/real_test.txt)中。

## 方法

生成器从相同的背景、兵种切片、摆放位置和图层顺序生成每个场景的两种版本。对每个单位，先计算其画面内前景像素中被前方单位挡住的比例。若遮挡比例**超过 50%**，Filtered 版本就移除这个单位及其检测框，并重新渲染其余单位。3,000 对场景中共有 **1,470 对**发生了移除，原有 **13,469 个框**中移除了 **4,471 个**。

| 兵种 | Baseline 框数 | Filtered 框数 | 移除框数 |
| --- | ---: | ---: | ---: |
| 戈仑冰人 | 3,433 | 2,418 | 1,015 |
| 火枪手 | 3,366 | 2,149 | 1,217 |
| 骷髅兵 | 3,342 | 1,980 | 1,362 |
| 野猪骑士 | 3,328 | 2,451 | 877 |

![同一合成场景中过滤前后的兵种和标注框](results/figures/synthetic_scene_0000.png)

[完整合成数据统计](results/summary.json)

两个模型都从同一份 `yolov8n.pt` 权重开始，使用相同参数训练 50 个 epoch。我再从各自验证集表现最好的权重出发，用同一个真实微调集继续训练 20 个 epoch。四次训练都使用输入尺寸 640、批大小 16 和随机种子 543。训练在 ICRN 上使用 NVIDIA A100 MIG 20GB。

## 真实测试集结果

四个兵种对应的列是 `AP@0.50`。表中数值均为百分比。

| 模型 | `mAP@0.50` | `mAP@0.50:0.95` | 戈仑冰人 | 火枪手 | 骷髅兵 | 野猪骑士 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Baseline](weights/baseline.pt) | 43.80 | 26.79 | 69.19 | 32.59 | 31.01 | 42.39 |
| [Filtered](weights/filtered.pt) | 46.43 | 28.01 | 67.52 | 35.52 | 42.01 | 40.67 |
| [Baseline + 真实图微调](weights/baseline_finetuned.pt) | **90.93** | 56.16 | 92.11 | 93.94 | 85.28 | 92.38 |
| [Filtered + 真实图微调](weights/filtered_finetuned.pt) | 90.07 | **56.23** | 90.48 | 94.08 | 84.36 | 91.37 |

按未经四舍五入的原始分数计算，遮挡过滤使纯合成训练的 `mAP@0.50` 提高了 **2.64 个百分点**。骷髅兵和火枪手的 AP 有所提高，戈仑冰人和野猪骑士的 AP 有所下降。加入真实图微调后，Baseline 和 Filtered 的 `mAP@0.50` 分别提高了 **47.13** 和 **43.64 个百分点**。两组微调模型在这个测试集上的总体表现接近。 [原始分数](results/test_results.csv)

## 检测示例

### 真实测试集示例

从左到右依次是真实标注、仅使用合成数据训练的 Baseline 预测、真实图微调后的 Baseline 预测。两次都检测到了野猪骑士，微调后塔上的误检消失了。在[另一帧](results/figures/heldout_fireball.png)中，微调模型漏掉了被火球特效部分遮挡的野猪骑士。

![真实标注和 Baseline 微调前后的检测结果](results/figures/heldout_triplet.png)

### 录屏同帧对比

我用两个微调模型检测了另一段对局录屏。下图截取第 **17.5 秒**的同一帧，两边使用相同的 **0.35** 置信度门槛，都显示了四种目标的检测框。 [同帧并排截图](results/figures/demo_17-5s.png)

Illinois Box 文件夹收录了两段带框视频，均来自同一段约 **32 秒**的对局录屏，分别展示微调后的 Baseline 和 Filtered 的检测结果。

<https://uofi.box.com/s/gd4mhvpbcuhhlgcg6kmechkjctabj3f8>

![微调后的 Baseline 和 Filtered 在同一帧上的预测](results/figures/demo_17-5s.png)

## 复现实验

点击结果表中的模型名称即可查看对应的[权重文件](weights/)。用微调后的 Baseline 检测竖屏对局时，在仓库根目录运行以下命令，把 `recording.mp4` 换成自己的录屏文件即可。

```bash
python -m pip install -r requirements.txt
python predict_video.py recording.mp4 --weights weights/baseline_finetuned.pt --output detected.mp4
```

[训练与结果指南](results/README.md#皇室战争模型训练与结果)列出了数据准备、两阶段训练、测试和两种微调模型的录屏推理命令。

| 脚本 | 用途 |
| --- | --- |
| [main.py](main.py) | 转换标注并生成真实验证集与测试集清单 |
| [generate_synthetic.py](generate_synthetic.py) | 生成配对的合成训练图和标注 |
| [troop_labels.py](troop_labels.py) | 统一类别编号，绘制标注预览 |
| [finetune_real.py](finetune_real.py) | 核对数据划分，微调两个模型，测试四个权重 |
| [predict_video.py](predict_video.py) | 用训练好的权重为录屏添加检测框 |

遮挡过滤方法参考了 [Wu 等人的 KataCR 论文](https://arxiv.org/abs/2504.04783)。数据集的[许可文件](results/DATASET-LICENSE.txt)与示例图一同保留。
