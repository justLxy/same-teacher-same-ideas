"""Figure 1. Design, distances relative to the untuned bases, and two ratios.

The untuned comparison in (b) includes the bases in the word budget. Its student
distances and their intervals come from extra/untuned.json, with seed noise removed.
The two ratios in (c) have their own samples and budgets: the full written grid
for carryover and matched original/rewrite pairs for retention. Use the bootstrap
interval of each ratio directly. All coordinates are in print points from the top left.
"""
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figures.style import (BLOCK, INK, LABEL, NOTE, PALE, SECONDARY, STAGE, TEACHER, TEACHER_NAME,
                           TEXT, TICK, VALUE, ci, distance_axis, distance_point, intervals,
                           panel_title, point_canvas, result, save, setup, stage_key)

HEIGHT = 2.56  # inches
BASES = ("Qwen3-4B", "Olmo-3-7B", "SmolLM3-3B")
COLUMNS = ("deepseek", "gemma", "glm")
SOLID, DASHED, DOTTED = "-", (0, (3.2, 2.0)), (0, (0.9, 1.7))
RIGHT = 181  # left edge of panels (b) and (c)


def pairing(canvas, x, label, edges, style):
    """One pairing of the four cells in the shaded block, indexed in row-major order."""
    nodes = [(x + dx, y) for y in (129, 141) for dx in (-10, 10)]
    for start, end in edges:
        xs, ys = zip(nodes[start], nodes[end])
        canvas.plot(xs, ys, color=INK, ls=style, lw=1.1, solid_capstyle="butt")
    for i, (xx, yy) in enumerate(nodes):
        canvas.plot(xx, yy, "o", color=TEACHER[COLUMNS[i % 2]], ms=4.4, zorder=3)
    canvas.text(x, 150, label, fontsize=VALUE, ha="center", va="center")


def design(canvas):
    panel_title(canvas, "a", "27 students on three bases", 2, 6)
    # Each teacher supplies independent answers for all three bases in its column.
    xs, ys = (71.6, 111.2, 150.8), (56.2, 79.2, 102.2)
    canvas.text(xs[1], 19, "Teachers", fontsize=LABEL, ha="center", va="center")
    canvas.text(5, ys[1], "Base models", fontsize=LABEL, ha="center", va="center", rotation=90)
    canvas.text(52, 41, "LoRA training on\n4,938 answers", ha="right", va="center", fontsize=NOTE, color=SECONDARY,
                linespacing=1.05)
    canvas.add_patch(FancyBboxPatch((xs[0] - 17, ys[0] - 10), xs[1] - xs[0] + 34, ys[1] - ys[0] + 20,
                                    boxstyle="round,pad=0,rounding_size=4", fc=BLOCK, ec="none"))
    for x, teacher in zip(xs, COLUMNS):
        color = TEACHER[teacher]
        canvas.text(x, 30, TEACHER_NAME[teacher], ha="center", va="center", fontsize=TICK,
                    color=INK, weight="bold")
        canvas.add_patch(FancyArrowPatch((x, 37), (x, 49), arrowstyle="-|>", mutation_scale=6,
                                         color=color, lw=0.8, shrinkA=0, shrinkB=0))
        for y in ys:
            canvas.add_patch(FancyBboxPatch((x - 12, y - 5.8), 24, 11.6, fc="white", ec=PALE, lw=0.5,
                                            boxstyle="round,pad=0,rounding_size=2.5"))
            canvas.plot([x - 6.5, x, x + 6.5], [y] * 3, "o", color=color, ms=3.3, mew=0)
    for y, base in zip(ys, BASES):
        canvas.text(55, y, base, ha="right", va="center", fontsize=TICK)

    canvas.text(86, 118.5, "Pairings in the shaded block", fontsize=TICK, ha="center", va="center")
    pairing(canvas, 31, "Same teacher", [(0, 2), (1, 3)], SOLID)
    pairing(canvas, 86, "Different teachers", [(0, 3), (1, 2)], DASHED)
    pairing(canvas, 141, "One base ($T$)", [(0, 1), (2, 3)], DOTTED)
    canvas.plot([4, 168], [158, 158], color=PALE, lw=0.5)
    canvas.text(86, 165.5, "Each cell contains three students, one per seed.", fontsize=VALUE,
                ha="center", va="center")
    canvas.text(86, 176, "We average over all nine blocks and seed pairs.", fontsize=VALUE,
                ha="center", va="center")


def distances(fig, canvas, data):
    panel_title(canvas, "b", "Students on different bases are closer when they share a teacher", RIGHT, 6)
    for x, stage in zip((185, 245), STAGE):
        stage_key(canvas, x, 19, stage, STAGE[stage]["label"])
    canvas.text(451, 19, f"{data['prompts_used']} prompts", fontsize=VALUE, ha="right", va="center")
    canvas.text(353.5, 32, "Energy distance", fontsize=TICK, ha="center", va="center")
    for x, side, hint in ((258, "left", "\u2190 more similar"), (449, "right", "less similar \u2192")):
        canvas.text(x, 32, hint, fontsize=VALUE, ha=side, va="center", color=SECONDARY)

    ticks = [0.04, 0.06, 0.08, 0.10, 0.12]
    ax = distance_axis(fig, 258, 449, 39, 101, (0.04, 0.125), ticks, [f"{x:.2f}" for x in ticks])
    rows = [(49, "Same teacher", "G same", SOLID),
            (70, "Untuned bases $U$", "U", None),
            (91, "Different teachers", "G different", DASHED)]
    for y, label, key, style in rows:
        canvas.text(RIGHT, y, label, fontsize=TICK, va="center")
        if style:
            canvas.plot([240, 251], [y, y], lw=1.1, ls=style, color=INK, solid_capstyle="butt")
        for stage, dy in (("written", -4), ("rewritten", 4)):
            distance_point(ax, y + dy, stage, data[f"{stage} {key}"])

    # The same N is removed on both sides, so it cancels in S. Subtract before rounding.
    canvas.text(RIGHT, 119, "Seed noise $N$:", fontsize=TICK, va="center")
    canvas.text(321, 119, r"$S=D_{\mathrm{different}}-D_{\mathrm{same}}$:", fontsize=TICK, va="center")
    for i, (stage, st) in enumerate(STAGE.items()):
        noise = data[f"{stage} N"]["estimate"]
        effect = data[f"{stage} G different"]["estimate"] - data[f"{stage} G same"]["estimate"]
        stage_key(canvas, 234 + i * 29, 119, stage, f"{noise:.3f}", VALUE, st["color"])
        stage_key(canvas, 395 + i * 30, 119, stage, f"{effect:.3f}", VALUE, st["color"])
    canvas.plot([RIGHT, 451], [127, 127], color=PALE, lw=0.55)


def shares(canvas, h1, h2):
    panel_title(canvas, "c", "Carryover across bases and retention after rewriting", RIGHT, 135)
    left, width = 276, 114
    rows = [(148, "Carryover", r"$S\,/\,(T-N)$", "written", h1, "carryover"),
            (167, "Retention $R$", r"$S_{\mathrm{rewritten}}\,/\,S_{\mathrm{written}}$", "rewritten", h2, "R")]
    for y, label, formula, stage, sample, key in rows:
        canvas.text(RIGHT, y - 1.7, label, fontsize=TICK, va="center")
        canvas.text(RIGHT, y + 5.7, f"{sample['prompts_used']} prompts", color=SECONDARY, fontsize=NOTE, va="center")
        canvas.text(248, y, formula, fontsize=TICK, ha="center", va="center")
        canvas.plot([left, left + width], [y, y], color=PALE, lw=0.45)
        for x in (left, left + width / 2, left + width):
            canvas.plot([x, x], [y - 1.6, y + 1.6], color=SECONDARY, lw=0.55)
        estimate, low, high = ci(sample["pooled"][key])
        points = [left + width * x for x in (estimate, low, high)]
        intervals(canvas, [points], [y], stage, ms=3.4 if stage == "written" else 3.1, mew=0.8,
                  capsize=1.9, elinewidth=1.0)
        canvas.text(420, y, f"{estimate:.0%}", color=STAGE[stage]["color"], weight="bold", fontsize=10.5,
                    ha="right", va="center")
        canvas.text(451, y, f"[{100 * low:.0f}, {100 * high:.0f}]", fontsize=TICK, ha="right", va="center")
    for tick in (0, 0.5, 1):
        canvas.text(left + width * tick, 178, f"{tick:.0%}", fontsize=VALUE, color=SECONDARY,
                    ha="center", va="center")


def main():
    setup()
    fig, canvas = point_canvas(TEXT, HEIGHT)
    design(canvas)
    distances(fig, canvas, result("extra", "untuned.json"))
    shares(canvas, result("shared_teacher", "h1.json"), result("style_norm", "h2.json"))
    return save(fig, "distances", TEXT)


if __name__ == "__main__":
    print(main())
