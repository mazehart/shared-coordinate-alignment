<h1 align="center">语言模型中姓名与属性概念的共享坐标</h1>

<p align="center"><strong>Shared Coordinate Alignment (SCA)</strong></p>

<p align="center"><a href="README.md">English</a> · <a href="README_zh.md">中文</a></p>

语言模型如何关联姓名与独立的属性词，例如“物理学家”？共享坐标对齐（SCA）使用回答分数的梯度确定属性方向，在同一坐标系中比较姓名与属性词的表示，从而读取属性，并通过目标词的坐标替换实现属性写入。

研究在三个语言模型和七类属性上进行，考察属性读取与写入、坐标对应、属性独立性、间接问题的泛化，以及属性组合构造角色。

## 模型

| 模型 | 权重 | 表示层 |
|---|---|---:|
| Llama 3.1 8B | [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 8 |
| Qwen3 8B | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 13 |
| GLM-4 9B | [GLM-4-9B-0414](https://huggingface.co/zai-org/GLM-4-9B-0414) | 15 |

间接问题采用 Qwen3.6-27B 评价，保留初始 Olmo-3-7B-Instruct 评分作为对照。

## 主要结果

**属性读取（平衡准确率，%）**：在三个模型上，SCA 对以下三项属性的读取准确率均高于其他三种比较方法。

| 属性 | Llama | Qwen | GLM |
|---|---:|---:|---:|
| 出生国家 | 75.18 | 69.15 | 69.51 |
| 出生城市 | 39.25 | 51.09 | 39.70 |
| 职业 | 51.98 | 61.03 | 58.96 |

**间接问题（与目标一致的回答比例，%）**：属性写入的影响延伸至直接属性标签之外的回答。

| 模型 | 写入前 | 写入后 |
|---|---:|---:|
| Llama | 3.89 | 69.30 |
| Qwen | 3.00 | 58.59 |
| GLM | 3.67 | 70.19 |

完整的写入、旋转置换、消融、干扰及角色构造结果见 [实验结果](results/README.md)。

## 项目结构

- [sca/](sca/)：共享坐标算法、模型工具和属性子空间估计。
- [baselines/](baselines/)：RAVEL/MDAS、LRE、GFR 对比方法。
- [preprocessing/](preprocessing/)：姓名采样、参考集、事实回答与配对实验准备。
- [experiments/](experiments/)：读取、写入、坐标检验、消融、间接问答与角色构造。
- [configs/](configs/)：实验参数与选定维度。
- [results/](results/)：汇总结果。
- [scripts/](scripts/) 和 [tests/](tests/)：复现检查和单元测试。

## 安装

核心坐标运算和 CPU 测试：

```bash
pip install -e .
```

完整模型实验需要 GPU 环境及 [requirements.txt](requirements.txt) 中的依赖。各基线版本见 [依赖说明](docs/upstream.md)。通过 SCA_MODEL_ROOT 或各模型路径变量配置已下载模型权重。

## 快速使用

以下示例不需要加载大模型，展示坐标替换的核心操作。

```python
import numpy as np
from sca.coordinates import replace

state = np.array([1.0, 2.0, 3.0])
mean = np.zeros(3)
basis = np.array([[1.0], [0.0], [0.0]])
target = np.array([4.0])

edited = replace(state, mean, basis, target)
print(edited)  # [4. 2. 3.]
```

所选坐标被替换，正交于属性子空间的分量保持不变。

## 实验复现

完整实验需要模型权重、参考集、测试集及 [数据与复现说明](docs/data.md) 中的实验文件。仓库包含汇总结果，不包含原始输入、激活缓存及模型权重。

```bash
sca --list
bash scripts/check.sh
sca --data-root ./data coordinate-controls --check
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data --seed 1 interference llama-8b
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data --seed 2 compose-roles qwen3-8b
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data --seed 0 indirect-qa glm4-9b
CUDA_VISIBLE_DEVICES=0 sca --data-root ./data judge-indirect-qa judge
```

固定的实验参数和选取维度见 [configs/](configs/)。
