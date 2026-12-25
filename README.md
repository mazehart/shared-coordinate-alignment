# Shared Coordinates Between Names and Attribute Concepts in Language Models

[English](README.md) · [中文](README_zh.md)

![Figure 1. Shared attribute coordinates for a name and an isolated word.](assets/figure1.png)

## Method

Shared Coordinate Alignment (SCA) identifies attribute directions using gradients of answer scores. It reads attributes by comparing name coordinates with isolated attribute words, and writes attributes by replacing the corresponding coordinates with those of the target word.

## Results

**Reading** — mean balanced accuracy (%) over seven attributes and three draws.

| Model | RAVEL | LRE | GFR | SCA |
|---|---:|---:|---:|---:|
| Llama 3.1 8B | 51.39 | 48.61 | 53.22 | **61.69** |
| Qwen3 8B | 44.73 | 44.19 | 50.24 | **58.86** |
| GLM-4 9B | 48.95 | 39.22 | 47.99 | **58.91** |

**Writing** — mean target recovery (%) over the same seven attributes and three matched draws. RAVEL writing runs are still in progress.

| Model | LRE | SCA |
|---|---:|---:|
| Llama 3.1 8B | 45.69 | **83.94** |
| Qwen3 8B | 47.08 | **85.35** |
| GLM-4 9B | 44.19 | **72.50** |

## Paper

*Shared Coordinates Between Names and Attribute Concepts in Language Models.*

Manuscript in preparation. [Reproduction guide](docs/reproduction.md) · [Detailed results](results/README.md)
