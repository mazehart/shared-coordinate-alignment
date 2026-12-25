# 语言模型中姓名与属性概念的共享坐标

[English](README.md) · [中文](README_zh.md)

![图 1：姓名与独立属性词共享属性坐标。](assets/figure1.png)

## 方法

共享坐标对齐（SCA）通过回答分数的梯度确定属性方向，在共同坐标系中比较姓名与独立属性词以读取属性，并替换对应坐标以写入目标属性。

## 实验结果

**读取**：七类属性、三组测试的平均平衡准确率（%）。

| 模型 | RAVEL | LRE | GFR | SCA |
|---|---:|---:|---:|---:|
| Llama 3.1 8B | 51.39 | 48.61 | 53.22 | **61.69** |
| Qwen3 8B | 44.73 | 44.19 | 50.24 | **58.86** |
| GLM-4 9B | 48.95 | 39.22 | 47.99 | **58.91** |

**写入**：七类属性、三组配对测试的平均目标命中率（%）。RAVEL 写入实验尚在进行。

| 模型 | LRE | SCA |
|---|---:|---:|
| Llama 3.1 8B | 45.69 | **83.94** |
| Qwen3 8B | 47.08 | **85.35** |
| GLM-4 9B | 44.19 | **72.50** |

## 使用方法

```bash
pip install -r requirements.txt
bash scripts/check.sh          # CPU 单元测试
python run.py --list           # 列出全部实验
CUDA_VISIBLE_DEVICES=0 python run.py --data-root ./data --seed 1 interference llama-8b
```

请在仓库根目录运行。实验需要本地模型权重和准备好的数据，仓库中不包含；见[数据说明](docs/data.md)和[复现说明](docs/reproduction.md)。

## 仓库结构

```text
run.py            所有实验的统一入口
method/           坐标运算、属性基、读取与写入
baselines/        LRE、RAVEL/MDAS 与 GFR
preprocessing/    姓名、参考集、回答与配对测试的准备
experiments/      对照、消融与评测
common/           模型加载、打分、指标与路径
tools/            审计和一次性检查
configs/          实验参数与选定宽度
results/          汇总结果
```

## 结果与命令对照

| 结果 | 命令 |
|---|---|
| [reading_baselines.csv](results/reading_baselines.csv) | `select-width`, `read-attributes`, `industry-read`, `ravel-probe`, `lre-read`, `lre-read-industry`, `gfr-read` |
| [writing_sca.csv](results/writing_sca.csv) | `write-matched` |
| [writing_baselines.csv](results/writing_baselines.csv) | `lre-write`, `lre-write-industry`, `ravel-mdas`, `ravel-mdas-industry` |
| [reading_coordinate_controls.csv](results/reading_coordinate_controls.csv) | `coordinate-controls` |
| [attribute_removal.csv](results/attribute_removal.csv) | `attribute-ablation` |
| [factual_layer_scan.csv](results/factual_layer_scan.csv) | `layer-scan` |
| [interference.csv](results/interference.csv) | `interference` |
| [indirect_qa.csv](results/indirect_qa.csv) | `indirect-qa`, `judge-indirect-qa` |
| [role_composition.csv](results/role_composition.csv) | `compose-roles` |
| [position_agreement.csv](results/position_agreement.csv) | `name-position`, `position-summary` |

## 论文

*Shared Coordinates Between Names and Attribute Concepts in Language Models*（稿件准备中）。

[复现说明](docs/reproduction.md) · [详细结果](results/README.md)
