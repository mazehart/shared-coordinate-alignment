# 语言模型中姓名与属性概念的共享坐标

[图表与代码对照](results/README.md) · [复现说明](docs/reproduction.md) · [数据目录](docs/data.md)

[English](README.md) | 中文

语言模型知道居里夫人是物理学家，也能单独表示“物理学家”这个词。模型内部，这个名字和这个词是否共用一套坐标？本仓库是共享坐标对齐（Shared Coordinate Alignment，SCA）的代码，用来检验这个问题。

![把 Marie Curie 和 Physicist 投影到同一组职业方向上](assets/figure1.png)

## 方法

对职业、出生城市等每个属性，SCA 计算模型回答分数对姓名隐藏状态的梯度，取其中最主要的方向作为该属性的基。姓名和单独的词都投影到这组基上，中间不训练任何映射。

- **读取**：比较姓名与各候选词的坐标，按匹配程度排序。
- **写入**：将目标词的坐标写入姓名隐藏状态中对应的属性子空间，其余部分不变，再问一遍同样的问题。

坐标写入由 [method/coordinates.py](method/coordinates.py) 中的 `replace` 函数实现。

## 结果

实验使用 Llama-3.1-8B-Instruct、Qwen3-8B 和 GLM-4-9B-0414，涉及七个属性：出生城市、国家、大洲，职业、行业、职业领域，以及性别。标准答案取自模型自己的回答，而不是外部事实。下表是七个属性、三组测试（每组 100 个姓名）的平均值。

读取，平衡准确率（%）：

| 模型 | RAVEL | LRE | GFR | SCA |
|---|---:|---:|---:|---:|
| Llama 3.1 8B | 51.39 | 48.61 | 53.22 | **61.69** |
| Qwen3 8B | 44.73 | 44.19 | 50.24 | **58.86** |
| GLM-4 9B | 48.95 | 39.22 | 47.99 | **58.91** |

SCA 在出生城市、出生国家和职业上优势最明显。性别和职业领域则是 RAVEL 探针在三个模型上都更好。

写入，修改后目标答案在候选中排第一的比例（%）：

| 模型 | RAVEL | LRE | SCA |
|---|---:|---:|---:|
| Llama 3.1 8B | 17.14 | 45.69 | **83.94** |
| Qwen3 8B | 22.62 | 47.08 | **85.35** |
| GLM-4 9B | 18.74 | 44.19 | **72.50** |

各属性的具体数字见 [results/](results/README.md)。

## 运行

在仓库根目录运行 CPU 测试并查看实验命令。

```bash
python3 -m pip install numpy
bash scripts/check.sh
python3 run.py --list
```

仓库包含[汇总结果](results/README.md)。原始记录和模型权重单独保存。运行模型实验前请参阅[复现说明](docs/reproduction.md)和 [GFR 依赖说明](third_party/README.md#gfr)。

## 代码结构

| 目录 | 内容 |
|---|---|
| `method/` | 属性基、读取与写入 |
| `baselines/` | LRE、RAVEL 和 GFR |
| `preprocessing/` | 姓名抽样、模型回答和测试配对 |
| `experiments/` | 对照、消融、间接提问和角色构造 |
| `common/` | 模型加载、打分、指标和路径 |
| `tools/` | 结果汇总和词表内外统计 |
| `configs/`、`results/` | 固定参数和汇总结果 |

## 许可证

代码采用 [PolyForm Noncommercial License 1.0.0](LICENSE.md)：可用于学术研究、教学等非商业用途，禁止商用。[third_party/](third_party/README.md) 中收录的上游对比方法代码和改编自 RAVEL 的文件仍适用各自的许可证，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
