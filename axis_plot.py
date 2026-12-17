"""Shared drawing for the axis-position draft figures (14_plot_axis_positions.py and
followups/detection_task/plot_axis_positions.py).

Each row is one group of images (a category in one image type). Its distribution across images is drawn as a split
violin: upright above the row line (filled), inverted below it (outlined). An arrow on the line runs from the upright
mean to the inverted mean. With a boundary, the right margin gives the percentage of images on the wrong side of it,
upright -> inverted.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

TEAL, AMBER, INK, MUTED = '#167D8D', '#C57427', '#253344', '#66717D'
COLOR = {'gray': TEAL, 'mooney': AMBER}


def style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 8,
        'legend.fontsize': 7, 'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': '#AAB2BA',
        'xtick.color': MUTED, 'ytick.color': INK, 'pdf.fonttype': 42,
    })


def _half(ax, vals, y, xlim, color, up, height):
    v = np.clip(np.asarray(vals, float), *xlim)
    grid = np.linspace(*xlim, 300)
    dens = gaussian_kde(v)(grid) if np.ptp(v) > 0 else np.zeros_like(grid)
    dens = dens / dens.max() * height if dens.max() > 0 else dens
    sign = -1 if up else 1   # y axis is inverted: upright drawn above the line
    if up:
        ax.fill_between(grid, y, y + sign * dens, color=color, alpha=.28, lw=0, zorder=1)
    else:
        ax.fill_between(grid, y, y + sign * dens, color='white', alpha=1, lw=0, zorder=1)
        ax.plot(grid, y + sign * dens, color=color, lw=.7, alpha=.8, zorder=1)


def draw(ax, groups, xlim, boundary=None, height=.36, pct_size=6.5):
    """groups: dicts with y, color, up, inv (arrays) and, with a boundary, wrong_side ('below' or 'above')."""
    if boundary is not None:
        ax.axvline(boundary, color='#5F6B76', lw=.8, ls=(0, (3, 3)), zorder=2.5)
    for g in groups:
        y, c = g['y'], g['color']
        _half(ax, g['up'], y, xlim, c, True, height)
        _half(ax, g['inv'], y, xlim, c, False, height)
        ax.plot(xlim, [y, y], color='#D0D6DC', lw=.5, zorder=1)
        mu, mi = np.mean(g['up']), np.mean(g['inv'])
        ax.annotate('', xy=(mi, y), xytext=(mu, y), zorder=3,
                    arrowprops=dict(arrowstyle='-|>,head_length=0.35,head_width=0.18', color=c, lw=1.2,
                                    shrinkA=3.5, shrinkB=3.5))
        ax.plot(mu, y, 'o', ms=5, color=c, mec='white', mew=.6, zorder=4)
        ax.plot(mi, y, 'o', ms=5, mfc='white', mec=c, mew=1.1, zorder=4)
        if boundary is not None:
            wrong = (lambda v: np.mean(np.asarray(v) < boundary)) if g['wrong_side'] == 'below' \
                else (lambda v: np.mean(np.asarray(v) > boundary))
            ax.text(1.01, y, f"{100 * wrong(g['up']):.0f}% → {100 * wrong(g['inv']):.0f}%",
                    transform=ax.get_yaxis_transform(), va='center', ha='left', fontsize=pct_size, color=c)
    ax.set_xlim(*xlim)


def finish(ax, ticks, labels, ylim, xlabel, title, letter):
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc='left', pad=8)
    ax.text(-.22, 1.02, letter, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', color=INK)
    ax.grid(axis='x', color='#EEF1F3', lw=.6)
    ax.set_axisbelow(True)
    for s in ['top', 'right', 'left']:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)


def legend(fig, y=-.08, errors=True):
    h = [plt.Line2D([], [], color=TEAL, marker='o', lw=1.2, ms=5, label='Greyscale'),
         plt.Line2D([], [], color=AMBER, marker='o', lw=1.2, ms=5, label='Mooney'),
         plt.Line2D([], [], color=INK, marker='o', ls='', ms=5, label='Upright (filled, above line)'),
         plt.Line2D([], [], color=INK, marker='o', mfc='white', ls='', ms=5, label='Inverted (outline, below line)')]
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, y))
