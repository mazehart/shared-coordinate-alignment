# 语言模型中姓名与属性概念的共享坐标

[English](README.md) | 中文

语言模型知道居里夫人是物理学家，也能单独表示“物理学家”这个词。模型内部，这个名字和这个词是否共用一套坐标？本仓库是共享坐标对齐（Shared Coordinate Alignment，SCA）的代码，用来检验这个问题。

![把 Marie Curie 和 Physicist 投影到同一组职业方向上](assets/figure1.png)

## 方法

对职业、出生城市等每个属性，SCA 计算模型回答分数对姓名隐藏状态的梯度，取其中最主要的方向作为该属性的基。姓名和单独的词都投影到这组基上，中间不训练任何映射。

- **读取**：比较姓名与各候选词的坐标，按匹配程度排序。
- **写入**：把姓名的坐标换成目标词的坐标，其余部分不变，再问一遍同样的问题。

替换操作见 [method/coordinates.py](method/coordinates.py) 中的 `replace`。

## 结果

实验使用 Llama-3.1-8B-Instruct、Qwen3-8B 和 GLM-4-9B-0414，涉及七个属性：出生城市、国家、大洲，职业、行业、职业领域，以及性别。标准答案取自模型自己的回答，而不是外部事实。下表是七个属性、三组测试（每组 100 个姓名）的平均值。

读取，平衡准确率（%）：

| 模型 | RAVEL | LRE | GFR | SCA |
|---|---:|---:|---:|---:|
| Llama | 51.39 | 48.61 | 53.22 | **61.69** |
| Qwen | 44.73 | 44.19 | 50.24 | **58.86** |
| GLM | 48.95 | 39.22 | 47.99 | **58.91** |

SCA 在出生城市、出生国家和职业上优势最明显。性别和职业领域则是 RAVEL 探针在三个模型上都更好。

写入，修改后目标答案在候选中排第一的比例（%）：

| 模型 | LRE | SCA |
|---|---:|---:|
| Llama | 45.69 | **83.94** |
| Qwen | 47.08 | **85.35** |
| GLM | 44.19 | **72.50** |

RAVEL 的写入实验还没有跑完，这里暂不列出。各属性的具体数字见 [results/](results/README.md)。

## 运行

所有命令都在仓库根目录执行，不需要安装本项目。单元测试只依赖 NumPy，用 CPU 即可：

```bash
pip install numpy
bash scripts/check.sh
```

实验还需要 GPU、`requirements.txt` 中的依赖、模型权重和准备好的数据：

```bash
pip install -r requirements.txt
export SCA_MODEL_ROOT=/path/to/models

python run.py --list
CUDA_VISIBLE_DEVICES=0 python run.py --data-root ./data --seed 1 interference llama-8b
```

仓库不包含模型权重、姓名列表和隐藏状态缓存，因此只克隆代码还不能直接跑实验。所需文件见 [docs/data.md](docs/data.md)，每项结果对应的命令见 [docs/reproduction.md](docs/reproduction.md)。

## 代码结构

| 目录 | 内容 |
|---|---|
| `method/` | 属性基、读取与写入 |
| `baselines/` | LRE、RAVEL 和 GFR |
| `preprocessing/` | 姓名抽样、模型回答和测试配对 |
| `experiments/` | 对照、消融、间接提问和角色构造 |
| `common/` | 模型加载、打分、指标和路径 |
| `tools/` | 审计和一次性检查 |
| `configs/`、`results/` | 固定参数和汇总结果 |

## 论文

论文正在准备中，公开后会补上引用信息。

## 许可证

代码采用 [PolyForm Noncommercial License 1.0.0](LICENSE.md)：可用于学术研究、教学等非商业用途，禁止商用。[third_party/](third_party/README.md) 中收录的上游对比方法代码和改编自 RAVEL 的文件仍适用各自的许可证，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
