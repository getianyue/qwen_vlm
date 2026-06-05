# VLM Meter Project

基于 Qwen2.5-VL + LoRA 的机械温湿度表读数项目。项目包含数据采集、数据构建、标签修复、ROI crop、图像增强、LoRA 一阶段训练、二阶段继续训练、评估和可视化误差分析。

## 验证状态

重要：本次工程改造尚未经过完整实操验证。

已验证的内容：

- 所有改造后的 Python 脚本通过 `python -m py_compile` 语法检查。
- 新增的基础单元测试通过：`pytest` 结果为 `6 passed, 1 skipped`。
- 仓库内 JSON 标签解析成功率已检查为 100%。
- `git diff --check` 通过。

未验证的内容：

- 未在真实图片帧目录上完整跑 crop/debug/enhance 流程。
- 未加载真实 Qwen2.5-VL 模型和 LoRA 权重运行训练。
- 未在 GPU 环境上跑 smoke training 或完整训练。
- 未用真实 checkpoint 跑端到端评估。
- 未人工逐张核验所有修复后的标签是否与原始仪表读数一致。

因此，本项目当前改动应视为“工程结构和逻辑改进版本”，不是已经完成实验背书的最终训练方案。正式训练前，请先按本文“建议验证顺序”自行验证。

## 本次具体改进

训练逻辑：

- 统一 prompt 和答案格式，标准输出为：`温度：{t}℃；湿度：{h}%`。
- 新增 `src/vlm_meter/prompts.py`，集中管理唯一 prompt 模板和 answer 格式化函数。
- 新增 `src/vlm_meter/torch_dataset.py`，训练 Dataset 统一构造 Qwen-VL chat template。
- 一阶段训练和二阶段训练都改为只监督 assistant answer。
- 修正二阶段训练原先可能把 user prompt 也纳入 label 的问题。
- 新增 `--config` 支持，可通过 YAML 管理训练参数。
- 训练运行时会保存 `run_config.json`，记录参数和数据校验摘要。
- 固定随机种子，覆盖 Python、NumPy、PyTorch 和 CUDA。

评估逻辑：

- 新增 `src/vlm_meter/metrics.py`，统一温湿度解析和指标计算。
- 评估时只解码模型新生成 token，避免把 prompt 中的数字误解析成预测结果。
- 评估指标扩展为：
  - `parse_success_rate`
  - `temp_mae`
  - `hum_mae`
  - `joint_mae`
  - `within_1_rate`
  - `within_2_rate`
  - `within_5_rate`
- `evaluate_visual.py` 会按误差从大到小保存可视化图片，便于优先排查坏样本。

数据链路：

- 新增 `src/vlm_meter/data.py`，统一 JSON 加载、保存、规范化和校验。
- 新增 `scripts/validate_dataset.py`，输出解析成功率、重复图片 key、异常样本。
- 新增 `scripts/repair_labels_from_csv.py`，可按 `annotations/labels.csv` 中的 `video`、`temperature`、`humidity` 修复 JSON 标签。
- 仓库内 `data/*.json` 已统一改写为 UTF-8 中文 prompt 和标准 answer 格式。
- 可匹配 CSV 的样本已按 CSV 重写标签；CSV 缺失的视频样本保留从旧 JSON 数字解析出的结果。

Crop 与预处理：

- 新增 `src/vlm_meter/crop.py`，从“最大轮廓”升级为“候选框评分”。
- 候选框评分考虑面积占比、宽高比、中心位置和边缘密度。
- 找不到候选框时使用中心 fallback crop。
- `preprocess_crop_meter.py` 支持 `--input-dir`、`--output-dir`、`--debug-dir`、`--min-area`、`--pad-ratio`、`--limit`。
- `debug_roi.py` 支持批量保存 bbox overlay，并显示候选框原因和 score。

增强策略：

- 新增 `src/vlm_meter/augment.py`。
- `enhance_meter.py` 支持 `--strength light|medium|heavy`、`--seed`、`--output-size`。
- 增强包含亮度/对比度扰动、反光、轻微模糊、噪声和小角度旋转。
- 增强强度可控，避免一上来把表盘遮挡得过重。

工程化：

- 新增 `src/vlm_meter/` 包结构，训练、评估、数据脚本复用公共逻辑。
- 新增 `configs/train_lora.yaml` 和 `configs/stage2_lora.yaml`。
- 新增 `pyproject.toml`，支持标准 Python 包结构和 pytest 配置。
- 脚本普遍改为 `main()` + `argparse`，减少硬编码路径。
- 路径处理逐步改为 `pathlib.Path`，提升 Windows/Linux 兼容性。
- 新增 `tests/`，覆盖解析、格式化、数据规范化、指标和 crop fallback。

## 环境

建议 Python 3.10 或 3.11。CUDA 版 PyTorch 请按本机驱动和 CUDA 版本从 PyTorch 官网选择安装命令。

```bash
pip install -r requirements.txt
```

## 数据格式

```json
{
  "image": "frames/video_001/000020.png",
  "messages": [
    {
      "role": "user",
      "content": "<image>\n读取图像中机械温湿度计的温度和湿度。\n只输出：温度：xx℃；湿度：yy%\n温度范围为 0-40，湿度范围为 0-90。"
    },
    {
      "role": "assistant",
      "content": "温度：6℃；湿度：68%"
    }
  ]
}
```

## 数据处理

从视频帧和 CSV 构建数据：

```bash
python scripts/build_video_vlm_dataset.py \
  --frames-root frames \
  --csv annotations/labels.csv \
  --out data/train.json \
  --k 10 \
  --seed 42
```

校验并规范化数据：

```bash
python scripts/validate_dataset.py \
  --input-json data/train.json \
  --base-dir . \
  --report-json outputs/data_reports/train_report.json \
  --normalized-out data/train_normalized.json
```

按 `annotations/labels.csv` 修复已有 JSON 标签：

```bash
python scripts/repair_labels_from_csv.py \
  --input-json data/train.json \
  --labels-csv annotations/labels.csv
```

切分数据：

```bash
python scripts/val.py \
  --input-json data/trains3_crop.json \
  --train-out data/train3_split_crop.json \
  --val-out data/val3_split_crop.json \
  --train-ratio 0.8 \
  --seed 42
```

## Crop 与增强

生成 crop：

```bash
python preprocess_crop_meter.py \
  --input-dir frames3 \
  --output-dir frames3_crop \
  --debug-dir debug_roi \
  --min-area 8000 \
  --pad-ratio 0.25
```

只生成 ROI debug 图：

```bash
python debug_roi.py --input-dir frames3 --output-dir debug_roi --max-debug 100
```

生成增强图：

```bash
python enhance_meter.py \
  --input-dir frames2_crop \
  --output-dir frames2_enhanced \
  --strength medium \
  --seed 42
```

## 训练

一阶段 LoRA：

```bash
python train_qwen_vl_lora.py --config configs/train_lora.yaml
```

也可以通过 CLI 覆盖关键参数：

```bash
python train_qwen_vl_lora.py \
  --train-json data/train2_split_crop.json \
  --val-json data/val2_split_crop.json \
  --base-dir . \
  --model-path /home/models/Qwen2.5-VL-7B-Instruct \
  --output-dir outputs/qwen_vl_meter_lora
```

二阶段继续训练：

```bash
python weitiao.py --config configs/stage2_lora.yaml
```

## 评估

普通评估：

```bash
python evaluate.py \
  --val-json data/val_split_crop.json \
  --base-dir . \
  --model-path /home/models/Qwen2.5-VL-7B-Instruct \
  --lora-path outputs/qwen_vl_meter_lora
```

可视化误差样本：

```bash
python evaluate_visual.py \
  --val-json data/val3_split_crop.json \
  --base-dir . \
  --model-path /home/models/Qwen2.5-VL-7B-Instruct \
  --lora-path outputs/qwen_vl_meter_lora_stage2 \
  --vis-dir vis_results
```

## 建议验证顺序

1. 先准备真实图片帧目录和模型路径。
2. 运行 `scripts/validate_dataset.py`，确认图片存在率和 label 解析成功率。
3. 对少量图片运行 `preprocess_crop_meter.py --limit 50 --debug-dir debug_roi`，人工检查 debug 图。
4. 对少量 crop 图运行 `enhance_meter.py --limit 50`，确认增强没有过度遮挡表盘。
5. 用 `--limit-train` 和 `--limit-val` 跑一次小样本训练 smoke test。
6. 用生成的 LoRA 跑 `evaluate.py --limit 20`，确认推理和解析链路正常。
7. 再扩大到完整训练，并记录 MAE、parse success rate 和可视化坏样本。

## 测试

```bash
python -m py_compile debug_roi.py enhance_meter.py evaluate.py evaluate_visual.py preprocess_crop_meter.py samplejson.py train_qwen_vl_lora.py update_json_crop.py weitiao.py scripts/build_video_vlm_dataset.py scripts/dataset_recorder.py scripts/repair_labels_from_csv.py scripts/validate_dataset.py scripts/val.py
pytest
```

## 当前注意事项

- 本次改动没有经过完整实操训练验证，请务必在你的真实数据和 GPU 环境中重新验证。
- 部分 `frames2` 数据在 `annotations/labels.csv` 中没有匹配的视频标签，已保留从原 JSON 数字解析出的规范化结果；建议后续补齐 CSV 或回查原始标注。
- 仓库不包含真实图片帧和模型权重，因此本地数据校验会报告图片缺失；这是当前仓库内容限制，不影响 label 格式检查。
- 如果传统 CV crop 的失败率仍高，再考虑单独训练轻量检测模型做仪表定位。
