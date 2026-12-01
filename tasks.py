"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

# 三个物种的固定配色：蓝 setosa、橙 versicolor、绿 virginica
SPECIES = ("setosa", "versicolor", "virginica")
CLASS_COLORS = ("#4C72B0", "#DD8452", "#55A868")
REGION_ALPHA = 0.30          # 预测区域的透明度，保证散点仍然看得清
PROBE_A = (5.0, 1.2)         # 讲义里一直用的那个探头坐标 (x3, x4)

# 2D 图统一用这两行标签，模型之间的对比才不会被坐标轴误导
LABEL_X3 = "Petal length $x_3$ (cm)"
LABEL_X4 = "Petal width $x_4$ (cm)"


def _species_legend(ax, extra=None, loc="upper left"):
    """文字稍微固定一下，避免每个面板各写一套。"""
    handles, labels = ax.get_legend_handles_labels()
    if extra:
        handles += [handle for handle, _ in extra]
        labels += [label for _, label in extra]
    ax.legend(handles, labels, loc=loc, fontsize=8, title="Observed species",
              title_fontsize=8, frameon=True, framealpha=0.9)
    return handles, labels


def _class_grid(ax, xx, yy, labels, alpha=REGION_ALPHA):
    """把类别编号画成三色区域；labels 的取值必须是 0/1/2。"""
    edges = np.arange(-0.5, len(SPECIES) + 0.5, 1.0)
    cmap = ListedColormap(list(CLASS_COLORS))
    ax.contourf(xx, yy, labels, levels=edges, cmap=cmap,
                norm=BoundaryNorm(edges, cmap.N), alpha=alpha)
    # 用细线描出类别边界，等价于讲义里 LineCollection 的那条边
    ax.contour(xx, yy, labels, levels=edges[1:-1], colors="white", linewidths=0.8)
    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))


def _scatter_measured(ax, X, y, size=16):
    for value, name in enumerate(SPECIES):
        mask = y == value
        ax.scatter(X[mask, 0], X[mask, 1], s=size, color=CLASS_COLORS[value],
                   edgecolor="white", linewidth=0.3, label=name, zorder=3)



# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    _class_grid(ax, xx, yy, region)
    _scatter_measured(ax, X, y)
    ax.set_xlabel(LABEL_X3)
    ax.set_ylabel(LABEL_X4)
    ax.grid(alpha=0.25, linewidth=0.4)
    _species_legend(ax)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    if probabilities.shape[-1] != len(class_names):
        raise ValueError(f"概率列数 {probabilities.shape[-1]} 与类别数 {len(class_names)} 不一致")
    levels = np.linspace(0.0, 1.0, 11)
    for k, (ax, name) in enumerate(zip(axes, class_names)):
        p = probabilities[..., k]
        filled = ax.contourf(xx, yy, p, levels=levels, cmap="viridis", vmin=0.0, vmax=1.0)
        bar = ax.figure.colorbar(filled, ax=ax, ticks=[0.0, 0.5, 1.0], fraction=0.046, pad=0.03)
        bar.set_label("Predicted probability", fontsize=8)
        bar.ax.tick_params(labelsize=7)
        ax.set_title(f"P({name})", fontsize=10)
        ax.set_xlabel(LABEL_X3)
        ax.set_ylabel(LABEL_X4)
        ax.set_xlim(float(xx.min()), float(xx.max()))
        ax.set_ylim(float(yy.min()), float(yy.max()))
        # 标出讲义里的探头 A，三块图看的是同一个位置
        ax.plot(*PROBE_A, marker="o", markersize=8, markerfacecolor="none",
                markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate("A", PROBE_A, xytext=(6, 6), textcoords="offset points",
                    color="white", fontsize=9, fontweight="bold")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    raise NotImplementedError("TODO C: 3D decision boundary")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    raise NotImplementedError("TODO D: 3D probability view")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
