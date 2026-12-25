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

## 论文

*Shared Coordinates Between Names and Attribute Concepts in Language Models*（稿件准备中）。

[复现说明](docs/reproduction.md) · [详细结果](results/README.md)
