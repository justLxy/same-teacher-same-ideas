"""Figure 4: how the amount and source of the training data and a later fine-tuning stage change the students.

(a) From runs/results/main/extra/scaling.json: students of Qwen3-4B-Base and Olmo-3-7B with DeepSeek or Gemma,
    trained for 600 steps on 500, 1,000, 2,500 or all 4,938 distinct examples, 181 prompts, written and rewritten.
    S and T use seed 0 at every size. All four carryover ratios S / (T - N) use the same N, estimated from
    all three seeds at 4,938. The two rows above the points print T and the carryover of the answers as written.
(b) From runs/results/main/mixed_teacher/mixed_teacher.json, the as-written rows of the mixed-teacher table: the
    spread of one model's answers to a prompt against G, the distance between the students on Qwen and Olmo after
    seed noise is removed (U for the untuned bases), 188 prompts at one word budget per prompt.
(c) From runs/results/main/stretch/persistence.json: the eight students of Qwen and Olmo with DeepSeek or Gemma
    (seeds 0 and 1) after the teacher stage and after 600 further steps on human-written answers, as written,
    188 prompts. S is the shared-teacher effect; T the distance between the two teachers' students on one base;
    G the distance between one teacher's students on the two bases after seed noise is removed; H the distance
    between a student and the human-data students on its base. An arrow joins the two stages of each quantity.
    The row under G gives G of the students trained only on the human answers ("written G human"). S and G of
    the teacher stage and G of both rows after it are printed.
Error bars are 95% prompt-bootstrap intervals.
"""
import matplotlib.pyplot as plt
import numpy as np

from figures.style import (INK, MID, NOTE, SECONDARY, STAGE, TEXT, TICK, TITLE, VALUE, ci, intervals, result, save,
                           setup)

SIZES = [("n500", 500), ("n1000", 1000), ("n2500", 2500), ("main", 4938)]
STAGE_ROWS = [("S", "shared-teacher effect $S$", 4.0), ("T", "two teachers, one base $T$", 3.0),
              ("G", "one teacher, two bases $G$", 2.0), ("H", "to the human-data students $H$", 0.0)]
HUMAN_ROW = ("$G$ of human-data students", 1.0)
BEFORE = dict(color=INK, marker="o", face=INK)
AFTER = dict(color=INK, marker="D", face="white")
HUMAN = dict(color=MID, marker="D", face="white")
UNTUNED = dict(color=MID, marker="s", face=MID)
MIXED = dict(color=INK, marker="^", face="white")
# group of panel (b): keys of G and of the spread, marker, size, label, label offset in points and alignment
PLANE = [("U", "spread untuned", UNTUNED, 3.8, "untuned\nbases", (9, 7), "left"),
         ("G single", "spread single", BEFORE, 4.0, "one teacher", (-3, 14), "center"),
         ("G mixed", "spread mixed", MIXED, 4.2, "mix of teachers", (2, -14), "center"),
         ("G human", "spread human", HUMAN, 3.5, "human\nanswers", (1, 15), "center"),
         ("G after600", "spread after600", AFTER, 3.5, "one teacher, then\nhuman answers", (-13, -5), "right")]
W, H = TEXT, 1.74
BOTTOM = 0.40
AX_A, AX_B = (0.47, BOTTOM, 1.17, 1.12), (2.14, BOTTOM, 1.28, 1.12)
AX_C = (4.99, BOTTOM, 1.27, 0.98)


def axes(fig, rect):
    return fig.add_axes([rect[0] / W, rect[1] / H, rect[2] / W, rect[3] / H])


def scaling_panel(ax, s):
    n = np.array([size for _, size in SIZES])
    for stage, shift in (("written", 0.965), ("rewritten", 1.035)):
        vals = [ci(s[f"{stage} S {key}"]) for key, _ in SIZES]
        st = dict(STAGE[stage], label="as written" if stage == "written" else "rewritten")
        intervals(ax, vals, n * shift, st, horizontal=False, ms=3.9 if stage == "written" else 3.6, ls="-", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlim(360, 6700)
    ax.set_xticks(n)
    ax.set_xticklabels(["500", "1k", "2.5k", "4.9k"])
    ax.minorticks_off()
    ax.set_xlabel("Distinct training examples")
    ax.set_ylim(0, 0.104)
    ax.set_yticks([0, 0.02, 0.04, 0.06])
    ax.set_ylabel("Energy distance")
    ax.yaxis.set_label_coords(-0.29, 0.31)
    # T and the carryover of the written answers at each size, as a small table over the points
    for yy, name, key in ((0.0965, "$T$", "T"), (0.0845, "$S/(T-N)$", "carryover")):
        ax.text(340, yy, name, fontsize=VALUE, ha="right", va="center", color=INK)
        for size_key, size in SIZES:
            ax.text(size, yy, f"{s[f'written {key} {size_key}']['estimate']:.2f}", fontsize=VALUE, ha="center",
                    va="center", color=INK)
    ax.legend(loc="lower right", handlelength=1.4, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.2)


def plane_panel(ax, m):
    """Spread within one model against the distance between the students on two bases."""
    for g_key, spread_key, style, size, label, offset, ha in PLANE:
        g, x = ci(m[f"written {g_key}"]), ci(m[f"written {spread_key}"])
        ax.errorbar(x[0], g[0], xerr=[[x[0] - x[1]], [x[2] - x[0]]], yerr=[[g[0] - g[1]], [g[2] - g[0]]],
                    fmt=style["marker"], color=style["color"], mfc=style["face"], mec=style["color"], mew=0.9, ms=size,
                    elinewidth=0.7, capsize=0, zorder=3)
        ax.annotate(label, (x[0], g[0]), xytext=offset, textcoords="offset points", fontsize=VALUE, ha=ha,
                    va="center", color=SECONDARY if style in (HUMAN, UNTUNED) else INK, linespacing=1.0, zorder=2,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.set_xlim(0.622, 0.938)
    ax.set_xticks([0.7, 0.8, 0.9])
    ax.set_ylim(0, 0.086)
    ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.set_xlabel("Spread within one model")
    ax.set_ylabel("Distance $G$ across bases")


def stage_panel(ax, c, p):
    rows = {key: yy for key, _, yy in STAGE_ROWS}
    before = {key: ci(p[f"written {key} before"]) for key in rows}
    after = {key: ci(p[f"written {key} after"]) for key in rows}
    for key, yy in rows.items():
        ax.annotate("", xy=(after[key][2] + 0.006, yy), xytext=(before[key][1] - 0.004, yy),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color=MID, shrinkA=0, shrinkB=0, mutation_scale=5),
                    zorder=2)
    intervals(ax, list(before.values()), list(rows.values()), BEFORE, ms=4.0)
    intervals(ax, list(after.values()), list(rows.values()), AFTER, ms=3.5)
    human = ci(p["written G human"])
    intervals(ax, [human], [HUMAN_ROW[1]], HUMAN, ms=3.5)
    ax.text(human[2] + 0.006, HUMAN_ROW[1], f"{human[0]:.3f}", fontsize=VALUE, color=SECONDARY, va="center")
    ax.text(after["G"][0], rows["G"] + 0.40, f"{after['G'][0]:.3f}", fontsize=VALUE, color=INK, va="center",
            ha="center")
    for key in ("S", "G"):   # the teacher-stage values that the text compares with
        ax.text(before[key][2] + 0.005, rows[key], f"{before[key][0]:.3f}", fontsize=VALUE, color=INK, va="center")
    lo, hi = -0.6, 4.6
    ax.set_ylim(lo, hi)
    ax.set_yticks([])
    ax.set_xlim(-0.006, 0.162)
    ax.set_xticks([0, 0.05, 0.1, 0.15])
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=MID, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Energy distance")
    for label, yy, color, style in [(lab, yy, INK, "normal") for _, lab, yy in STAGE_ROWS] + \
                                   [(HUMAN_ROW[0], HUMAN_ROW[1], SECONDARY, "italic")]:
        yi = AX_C[1] + (yy - lo) / (hi - lo) * AX_C[3]
        c.text(AX_C[0] - 0.07, yi, label, ha="right", va="center", fontsize=TICK, color=color, style=style)
    # key of the two stages, on one line under the title
    yk = AX_C[1] + AX_C[3] + 0.105
    x = 3.62
    c.plot([x + 0.04], [yk], BEFORE["marker"], ms=4.0, mfc=INK, mec=INK, mew=0.9)
    c.text(x + 0.12, yk, "after the teacher stage", fontsize=VALUE, va="center")
    c.annotate("", xy=(x + 1.28, yk), xytext=(x + 1.13, yk),
               arrowprops=dict(arrowstyle="-|>", lw=0.6, color=MID, shrinkA=0, shrinkB=0, mutation_scale=5))
    c.plot([x + 1.37], [yk], AFTER["marker"], ms=3.5, mfc="white", mec=INK, mew=0.9)
    c.text(x + 1.45, yk, "after the human-data stage", fontsize=VALUE, va="center")


def main():
    setup()
    s = result("extra", "scaling.json")
    m = result("mixed_teacher", "mixed_teacher.json")
    p = result("stretch", "persistence.json")
    fig = plt.figure(figsize=(W, H))
    c = fig.add_axes([0, 0, 1, 1])
    c.set_xlim(0, W)
    c.set_ylim(0, H)
    c.axis("off")
    ax_a, ax_b, ax_c = axes(fig, AX_A), axes(fig, AX_B), axes(fig, AX_C)
    scaling_panel(ax_a, s)
    plane_panel(ax_b, m)
    stage_panel(ax_c, c, p)
    top = H - 0.035
    for x, tag, text in ((0.03, "a", "Amount of teacher data"), (1.76, "b", "Within and between models"),
                         (3.62, "c", "A second stage on human answers")):
        c.text(x, top, f"({tag})", fontsize=TITLE, weight="bold", va="top")
        c.text(x + 13.5 / 72, top, text, fontsize=TITLE, va="top")
    return save(fig, "data_training", TEXT)


if __name__ == "__main__":
    print(main())
