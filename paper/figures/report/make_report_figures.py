"""Results figures for the CA1 report, drawn at Sage column width.

Reads only the saved CSVs in outputs/tables (written by notebooks 05, 06,
09 and 10). It does not refit a model or reopen the test set.

Usage:
    python make_report_figures.py <outputs/tables folder> <output folder>

Writes six vector PDFs, one message each:
    rq1_auc_change.pdf   social media's change in test AUC, against other gains
    rq2_risk_by_band.pdf observed LLS and the EBM's risk by weekday browsing time
    rq2_importance.pdf   the EBM's importance by feature, social media in orange
    rq3_flags_vs_rates.pdf  flag share against LLS share, by group (training)
    rq3_gaps_train_test.pdf  gender and SES gaps, training against the test set
    countries_strips.pdf  37 countries: AUC added by social media; gender AUC gap
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TABLES = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
COL_W = 84.9 * MM          # Sage A4 column: (174 mm - 12 pt) / 2

INK = "#191919"            # text
INK_2 = "#5c5c5c"          # secondary text
GRID = "#e3e2de"
CONTEXT = "#8a8984"        # grey for everything that is not the message
LIGHT = "#d9d8d3"          # light grey bars
HIGHLIGHT = "#e4621c"      # orange: social media time / Ireland

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.edgecolor": CONTEXT, "axes.linewidth": 0.5, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
    # fixed page size: every PDF is exactly one column wide, so it prints at 100%
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.w_pad": 0.01, "figure.constrained_layout.h_pad": 0.01,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- RQ1
def rq1():
    p = pd.read_csv(TABLES / "final_test_paired.csv")
    sm = p[p["comparison"] == "social media time added to the core"].copy()
    sm["label"] = sm["first"].str.split(" · ").str[0]
    order = ["Logistic regression", "Random forest", "Gradient boosting", "EBM"]
    sm = sm.set_index("label").loc[order].reset_index()
    b = p[(p["comparison"] == "set B minus set A") & (p["first"] == "EBM · Set B")].iloc[0]
    lr = p[(p["comparison"] == "model minus logistic regression") & (p["first"] == "EBM · Set A")].iloc[0]

    rows = [(r["label"], r["AUC difference"], r["95% low"], r["95% high"], HIGHLIGHT)
            for _, r in sm.iterrows()]
    rows += [("EBM, set B minus set A", b["AUC difference"], b["95% low"], b["95% high"], CONTEXT),
             ("EBM minus logistic regression, set A", lr["AUC difference"], lr["95% low"], lr["95% high"], CONTEXT)]
    y = np.array([6.0, 5.0, 4.0, 3.0, 1.1, 0.1])

    fig, ax = plt.subplots(figsize=(COL_W, 50 * MM))
    ax.axvline(0, color=INK_2, lw=0.6, zorder=1)
    for yi, (lab, est, lo, hi, col) in zip(y, rows):
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.4, solid_capstyle="round", zorder=2)
        ax.plot(est, yi, "o", ms=4.2, color=col, mec="white", mew=0.6, zorder=3)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, pad=3, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.5, 7.4)
    ax.set_xlim(-0.012, 0.032)
    ax.set_xticks([-0.01, 0, 0.01, 0.02, 0.03], ["\u22120.01", "0", "+0.01", "+0.02", "+0.03"])
    ax.set_xlabel("Change in test AUC, with 95% interval")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    # group headings, left-aligned with the widest row label
    fig.canvas.draw()
    x0 = min(t.get_window_extent().x0 for t in ax.get_yticklabels())
    x0_axes = ax.transAxes.inverted().transform((x0, 0))[0]
    blend = mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(x0_axes, 6.85, "Social media items added to the core", transform=blend,
            ha="left", va="center", fontweight="bold", color=HIGHLIGHT, clip_on=False)
    ax.text(x0_axes, 1.95, "Other differences, for scale", transform=blend,
            ha="left", va="center", fontweight="bold", color=INK_2, clip_on=False)
    save(fig, "rq1_auc_change")


# ---------------------------------------------------------------- RQ2
def rq2():
    r = pd.read_csv(TABLES / "xai_risk_by_band_train.csv")
    r = r[r["variable"] == "Social media browsing, weekday"]
    bands = ["None", "<1", "1–3", "3–5", "5–7", "7+"]
    obs = r["observed %"].to_numpy()
    mod = r["model, all four items set %"].to_numpy()
    x = np.arange(len(bands))

    fig, ax = plt.subplots(figsize=(COL_W, 52 * MM))
    ax.bar(x, obs, width=0.62, color=LIGHT, zorder=2, label="Observed")
    ax.plot(x, mod, "-o", color=HIGHLIGHT, lw=1.6, ms=4, mec="white", mew=0.6, zorder=3,
            label="EBM, all four social media items set")
    ax.plot([-0.55, 5.45], [16.1, 16.1], color=INK_2, lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
    ax.text(-0.45, 16.6, "All students 16%", fontsize=6.3, color=INK_2, va="bottom")
    ax.set_xticks(x, bands)
    ax.set_xlabel("Weekday social media browsing (hours)")
    ax.set_ylabel("Low life satisfaction (%)")
    ax.set_ylim(0, 38)
    ax.set_yticks([0, 10, 20, 30])
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_xlim(-0.55, 6.55)
    ax.spines["bottom"].set_bounds(-0.55, 5.45)
    # the two rises from 1-3 h to 7+ h, drawn beside the 7+ bar
    for xa, y0, y1, col, txt in [(5.62, obs[2], obs[5], INK_2, "+16.9"),
                                 (5.95, mod[2], mod[5], HIGHLIGHT, "+8.3")]:
        ax.plot([2.31, xa], [y0, y0], color=col, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
        ax.annotate("", xy=(xa, y1), xytext=(xa, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=col, shrinkA=0, shrinkB=0,
                                    mutation_scale=5))
        ax.text(xa, y1 + 0.6, txt, fontsize=6.3, color=INK if col == INK_2 else col,
                ha="center", va="bottom", fontweight="bold")
    h, l = ax.get_legend_handles_labels()
    order = [l.index("Observed"), 1 - l.index("Observed")]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper left", frameon=False,
              fontsize=6.3, handlelength=1.6, borderaxespad=0.2, bbox_to_anchor=(0.0, 1.02))
    save(fig, "rq2_risk_by_band")


# ---------------------------------------------------------------- RQ2, importance
def rq2_importance():
    imp = pd.read_csv(TABLES / "xai_importance_train.csv", index_col=0)["EBM"]
    imp = imp.sort_values(ascending=False)
    names = {"Gender (boy)": "Gender"}
    is_sm = [("Social media" in v) or ("Chatting and sharing" in v) for v in imp.index]
    sm_total = imp[is_sm].sum()
    n = len(imp)
    y = np.arange(n)[::-1] + 1.6          # one row per feature, top first
    fig, ax = plt.subplots(figsize=(COL_W, 64 * MM))
    ax.barh(y, imp.to_numpy(), height=0.66,
            color=[HIGHLIGHT if f else LIGHT for f in is_sm], zorder=2)
    # all four social media items together, below a gap
    ax.barh([0], [sm_total], height=0.66, color="white", edgecolor=HIGHLIGHT, lw=0.8,
            hatch="//////", zorder=2)
    ax.set_yticks(list(y) + [0], [names.get(v, v) for v in imp.index]
                  + ["All four social media items together"])
    for t, f in zip(ax.get_yticklabels(), is_sm + [True]):
        t.set_color(INK)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    for yi, v in [(y[0], imp.iloc[0]), (y[1], imp.iloc[1]), (0, sm_total)]:
        ax.text(v + 0.012, yi, f"{v:.2f}", va="center", ha="left", fontsize=6.3, color=INK)
    ax.set_xlim(0, 0.74)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6"])
    ax.set_ylim(-0.6, y[0] + 0.6)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_xlabel("Importance (log-odds)")
    save(fig, "rq2_importance")


# ---------------------------------------------------------------- RQ3
def rq3():
    g = pd.read_csv(TABLES / "fairness_by_group_ebm_set_a_top16_train.csv")
    g = g.set_index(["grouping", "group"])
    # (grouping, group): (label, dx, dy, ha, leader). The two top-right dots are
    # 0.3 points apart, so their labels sit off to the left with leader lines.
    show = {
        ("Gender", "Girls/other"): ("Girls", -0.45, 0.0, "right", False),
        ("Gender", "Boys"): ("Boys", 0.45, -0.1, "left", False),
        ("Socio-economic status", "Q1 (lowest)"): ("SES Q1 (lowest)", -1.3, 0.9, "right", True),
        ("Socio-economic status", "Q2"): ("SES Q2", -0.45, 0.0, "right", False),
        ("Socio-economic status", "Q3"): ("SES Q3", -0.45, 0.0, "right", False),
        ("Socio-economic status", "Q4 (highest)"): ("SES Q4 (highest)", 0.45, 0.0, "left", False),
        ("Immigrant background", "Native"): ("Native", 0.45, 0.0, "left", False),
        ("Immigrant background", "Second-generation"): ("Second-generation", -1.3, -1.6, "right", True),
        ("Immigrant background", "First-generation"): ("First-generation", -0.45, 0.0, "right", False),
    }
    highlight = {
        ("Gender", "Girls/other"),
        ("Gender", "Boys"),
        ("Socio-economic status", "Q1 (lowest)"),
        ("Socio-economic status", "Q4 (highest)"),
    }
    fig, ax = plt.subplots(figsize=(COL_W, 66 * MM))
    lim = (8, 27)
    ax.plot(lim, lim, color=INK_2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(19.8, 19.2, "Flagged in proportion", fontsize=6, color=INK_2, rotation=45,
            rotation_mode="anchor", ha="left", va="top")
    for key, (name, dx, dy, ha, leader) in show.items():
        xv, yv = g.loc[key, "low LS %"], g.loc[key, "Flagged %"]
        key_dot = key in highlight
        dot_col = HIGHLIGHT if key_dot else CONTEXT
        txt_col = INK if key_dot else INK_2
        ms = 4.6 if key_dot else 3.8
        z = 4 if key_dot else 3
        ax.plot(xv, yv, "o", color=dot_col, ms=ms, mec="white", mew=0.6, zorder=z)
        box = dict(boxstyle="square,pad=0.05", fc="white", ec="none")
        if leader:
            ax.annotate(name, xy=(xv, yv), xytext=(xv + dx, yv + dy), fontsize=6.3, color=txt_col,
                        fontweight="bold" if key_dot else "normal",
                        ha=ha, va="center", zorder=z + 1, bbox=box,
                        arrowprops=dict(arrowstyle="-", lw=0.6 if key_dot else 0.5,
                                        color=HIGHLIGHT if key_dot else CONTEXT,
                                        shrinkA=1, shrinkB=2.5))
        else:
            ax.text(xv + dx, yv + dy, name, fontsize=6.3, color=txt_col,
                    fontweight="bold" if key_dot else "normal",
                    ha=ha, va="center", zorder=z + 1, bbox=box)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xticks([10, 15, 20, 25])
    ax.set_yticks([10, 15, 20, 25])
    ax.grid(color=GRID, lw=0.5, zorder=0)
    ax.set_xlabel("Students with low life satisfaction (%)")
    ax.set_ylabel("Students flagged (%)")
    save(fig, "rq3_flags_vs_rates")


def rq3_gaps():
    """Gender and SES gaps of the EBM (set A, top 16% flagged): training against test."""
    tr = pd.read_csv(TABLES / "fairness_gaps_ebm_set_a_top16_train.csv")
    te = pd.read_csv(TABLES / "final_test_fairness_gaps.csv")
    gender, ses = "Boys vs Girls/other", "Q1 (lowest) vs Q4 (highest)"

    def gap(d, comp, metric, scale):
        r = d[(d["comparison"] == comp) & (d["metric"] == metric)].iloc[0]
        return r["gap"] * scale, r["ci_low"] * scale, r["ci_high"] * scale

    panels = [
        ("(a) Ranking: AUC gap", 1,
         [("Boys \u2212 girls", gender, "AUC"), ("Lowest \u2212 highest SES", ses, "AUC")],
         [-0.1, -0.05, 0, 0.05, 0.1], ["\u22120.10", "\u22120.05", "0", "+0.05", "+0.10"]),
        ("(b) Flags: gap in percentage points", 100,
         [("Boys \u2212 girls, TPR", gender, "TPR"),
          ("Lowest \u2212 highest SES, flagged", ses, "Flagged"),
          ("Lowest \u2212 highest SES, TPR", ses, "TPR")],
         [-20, 0, 20, 40], ["\u221220", "0", "+20", "+40"]),
    ]
    sets = [(0.17, tr, CONTEXT, "Training (138 schools)"), (-0.17, te, HIGHLIGHT, "Test (34 schools)")]
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 69 * MM), gridspec_kw={"height_ratios": [2, 3]})
    fig.get_layout_engine().set(hspace=0.12)
    for ax, (title, scale, rows, ticks, ticklabels) in zip(axes, panels):
        n = len(rows)
        for i, (_, comp, metric) in enumerate(rows):
            yi = n - 1 - i
            for dy, d, col, name in sets:
                est, lo, hi = gap(d, comp, metric, scale)
                ax.plot([lo, hi], [yi + dy] * 2, color=col, lw=1.4, solid_capstyle="round", zorder=2)
                ax.plot(est, yi + dy, "o", ms=4.2, color=col, mec="white", mew=0.6, zorder=3,
                        label=name if i == 0 else None)
        ax.axvline(0, color=INK_2, lw=0.6, zorder=1)
        ax.set_yticks(range(n), [r[0] for r in rows][::-1])
        ax.tick_params(axis="y", length=0, pad=3, labelcolor=INK)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_xticks(ticks, ticklabels)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.set_title(title, loc="left", fontsize=7, fontweight="bold", color=INK, pad=4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncol=2, frameon=False,
               fontsize=6.3, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.1)
    axes[1].set_xlabel("Gap with 95% interval (pp)")
    save(fig, "rq3_gaps_train_test")


# ---------------------------------------------------------------- 37 countries
def beeswarm_y(x, width, step):
    """Stack points that would overlap at the same x (simple column swarm)."""
    order = np.argsort(x)
    ys = np.zeros_like(x, dtype=float)
    placed = []
    for i in order:
        k = 0
        while True:
            cand = (k + 1) // 2 * step * (1 if k % 2 else -1)
            if all(abs(x[i] - x[j]) >= width or abs(cand - ys[j]) >= step * 0.999 for j in placed):
                ys[i] = cand
                break
            k += 1
        placed.append(i)
    return ys


def countries():
    a = pd.read_csv(TABLES / "all_countries_auc_train.csv", header=[0, 1], index_col=0)
    a = a.drop(index="country", errors="ignore")
    core = a[("Core", "EBM")].astype(float)
    set_a = a[("Core + social media time (set A)", "EBM")].astype(float)
    gain = (set_a - core)
    gen = pd.read_csv(TABLES / "all_countries_gender_train.csv", index_col=0)["AUC gap"]

    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 56 * MM))
    fig.get_layout_engine().set(hspace=0.12)
    panels = [
        (axes[0], gain, "(a) AUC added by social media time", (-0.004, 0.008),
         [-0.004, 0, 0.004, 0.008],
         f"{int((gain > 0).sum())} of {len(gain)} above 0", 0.00022, "right"),
        (axes[1], gen, "(b) AUC for boys minus AUC for girls", (-0.10, 0.04),
         [-0.08, -0.04, 0, 0.04],
         f"{int((gen < 0).sum())} of {len(gen)} below 0", 0.0026, "right"),
    ]
    for ax, s, title, xlim, ticks, note, w, side in panels:
        x = s.to_numpy()
        ys = beeswarm_y(x, width=w, step=1.0)
        cols = [HIGHLIGHT if c == "IRL" else CONTEXT for c in s.index]
        sizes = [16 if c == "IRL" else 9 for c in s.index]
        ax.scatter(x, ys, s=sizes, c=cols, edgecolors="white", linewidths=0.4, zorder=3)
        ax.axvline(0, color=INK_2, lw=0.6, zorder=1)
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks, [("−" if t < 0 else ("+" if t > 0 else "")) + f"{abs(t):g}" for t in ticks])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        span = max(abs(ys).max(), 1) + 2.2
        ax.set_ylim(-span, span)
        ax.set_title(title, loc="left", fontsize=7, fontweight="bold", color=INK, pad=3)
        i = list(s.index).index("IRL")
        col_mates = [j for j in range(len(x)) if j != i and abs(x[j] - x[i]) < w]
        above = sum(ys[j] > ys[i] for j in col_mates)
        below = sum(ys[j] < ys[i] for j in col_mates)
        up = above < below or (above == below)
        if up:
            y_lab = max(abs(ys).max(), 1) + 0.5
            ax.annotate("Ireland", xy=(x[i], ys[i]), xytext=(x[i], y_lab), fontsize=6.3,
                        ha="center", va="bottom", color=INK,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=HIGHLIGHT, shrinkA=0, shrinkB=2.5))
        else:
            y_lab = -max(abs(ys).max(), 1) - 0.5
            ax.annotate("Ireland", xy=(x[i], ys[i]), xytext=(x[i], y_lab), fontsize=6.3,
                        ha="center", va="top", color=INK,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=HIGHLIGHT, shrinkA=0, shrinkB=2.5))
        ax.text(1.0 if side == "right" else 0.0, 1.02, note, transform=ax.transAxes,
                fontsize=6.3, color=INK_2, ha=side, va="bottom")
    save(fig, "countries_strips")


if __name__ == "__main__":
    rq1()
    rq2()
    rq2_importance()
    rq3()
    rq3_gaps()
    countries()
    print("written to", OUT)
