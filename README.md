# VLM Meter Project

基于 Qwen2.5-VL + LoRA 的机械温湿度表读数项目。当前代码覆盖了数据采集、视频帧标注数据构建、仪表区域裁剪、图像增强、LoRA 训练、二阶段微调和评估可视化。

## 项目结构

```text
.
├── annotations/                  # 标注文件，例如 labels.csv
├── data/                         # VLM 训练/验证 JSON 数据
├── scripts/
│   ├── dataset_recorder.py        # Orbbec 相机采集视频和单帧
│   ├── build_video_vlm_dataset.py # 从视频帧和 CSV 标签构建 VLM 数据
│   └── val.py                     # 数据集随机切分
├── preprocess_crop_meter.py       # 仪表 ROI 裁剪
├── enhance_meter.py               # 数据增强
├── train_qwen_vl_lora.py          # LoRA 一阶段训练
├── weitiao.py                     # LoRA 二阶段继续训练
├── evaluate.py                    # 评估 MAE
└── evaluate_visual.py             # 评估并保存可视化结果
```

## 环境准备

建议使用 Python 3.10 或 3.11。当前本机是 Python 3.13，但深度学习栈和 `pyorbbecsdk` 对 3.13 的兼容性通常不如 3.10/3.11 稳定。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell 激活虚拟环境：

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果使用 CUDA，请按 PyTorch 官网选择与显卡驱动匹配的 `torch` 安装命令，然后再安装其余依赖。

## 数据格式

训练 JSON 是一个列表，每条样本包含图片路径和多轮消息：

```json
{
  "image": "frames2_crop/video_019/0012.png",
  "messages": [
    {
      "role": "user",
      "content": "<image>\n读取该机械温湿度计的数值"
    },
    {
      "role": "assistant",
      "content": "温度：25℃；湿度：62%"
    }
  ]
}
```

注意：仓库内部分现有 JSON 和脚本的中文文本已经出现编码乱码，建议先从原始标注或备份恢复为 UTF-8 中文，再训练新模型。

## 常用流程

1. 采集数据

```bash
python scripts/dataset_recorder.py --save-root /home/vlm_meter_project
```

2. 从视频帧和 CSV 标签构建 VLM 数据

```bash
python scripts/build_video_vlm_dataset.py \
  --frames_root /home/vlm_meter_project/frames \
  --csv annotations/labels.csv \
  --out data/train.json \
  --k 10
```

3. 裁剪仪表区域

```bash
python preprocess_crop_meter.py
```

4. 生成增强数据

```bash
python enhance_meter.py
```

5. 训练 LoRA

```bash
python train_qwen_vl_lora.py
```

6. 二阶段继续训练

```bash
python weitiao.py
```

7. 评估

```bash
python evaluate.py
python evaluate_visual.py
```

## 当前 Git 配置

本项目已初始化 Git，并补充 `.gitignore`。默认忽略：

- Python 缓存和虚拟环境
- `outputs/`、`vis_results*/`、`debug_roi/` 等运行产物
- 原始视频、帧目录、裁剪/增强目录
- 模型权重和 checkpoint

建议首次提交前先运行：

```bash
git status
git add README.md requirements.txt .gitignore
git add *.py scripts annotations data
git commit -m "Initialize VLM meter project"
```

## 优化建议

高优先级：

- 修复编码问题：多个脚本和 JSON 中的中文 prompt/label 已经乱码，会直接影响训练标签、解析逻辑和评估可信度。
- 去掉硬编码绝对路径：把 `/home/vlm_meter_project`、`/home/models/Qwen2.5-VL-7B-Instruct`、输出目录等改为命令行参数或统一配置文件。
- 修复 `scripts/build_video_vlm_dataset.py`：当前 `content` 字符串未正常闭合，脚本无法通过语法检查。
- 统一训练和评估 prompt：`train_qwen_vl_lora.py`、`evaluate.py`、`evaluate_visual.py` 的问题模板不一致，会造成训练/推理分布偏移。

中优先级：

- 给数据处理脚本加 `argparse`，不要每次改源码切换输入输出目录。
- 固定随机种子，保证采样、切分和增强可复现。
- 增加基础数据校验：图片是否存在、JSON schema 是否正确、标签是否能解析出温度和湿度。
- 把共享逻辑抽到公共模块，例如 `parse_output`、prompt 模板、数据加载、路径解析。

低优先级：

- 增加 `requirements-lock.txt` 或 Conda 环境文件，固定可复现实验环境。
- 增加简单测试：至少覆盖标签解析、JSON 构建、数据切分和 ROI 裁剪边界。
- 用实验记录工具保存训练参数、数据版本、MAE 指标和模型输出目录。
