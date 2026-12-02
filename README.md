# Project 2 · 分类器可视化

用 Matplotlib 把已经训练好的分类器画出来：鸢尾花两个特征上的决策区域、三个物种的概率图、
三维决策平面与三维概率，外加一段保存状态的“学习回放”。

## 环境

```bash
python -m pip install -r requirements.txt
```

项目里已经带了 `.venv`，也可以直接用 `.venv\Scripts\python.exe` 跑。

## 怎么用

在项目根目录（`main.py`、`tasks.py` 所在的那一层）执行：

```bash
python main.py              # 生成 Task 1–3 的六张图
python main.py --completed  # 同上；还有 TODO 没写完时返回非零退出码
python tasks.py             # 生成 Task 4 的学习回放图
```

## 结果保存在哪里

所有图片都在 `outputs/`：

| 文件 | 内容 |
| --- | --- |
| `logistic_regions.png`、`forest_regions.png` | Task 1：两个分类器的预测区域 |
| `logistic_probabilities.png`、`forest_probabilities.png` | Task 1：三个物种的概率图 |
| `boundary_3d.png` | Task 2：三维 0.5 决策平面 |
| `probability_3d.png` | Task 3：三维探头的概率 |
| `learning_replay.png` | Task 4：三个 epoch 的状态回放 |

报告在 `report/`：`report_project_2.tex` 是源码（XeLaTeX 编译），`report_project_2.pdf` 是成品。

## 目录

```text
main.py / tasks.py        数据与模型由 main.py 提供，绘图函数在 tasks.py
requirements.txt          依赖清单
data/                     Task 4 用的学习状态与准确率记录
outputs/                  生成的图片
report/                   报告源码、PDF 
task-sources/             四份任务讲义
```
