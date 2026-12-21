"""Figure 2. Distances between released models and paired changes from their untuned bases.

(a) released.json: 98 prompts, median word budget 136. (b) released_untuned.json:
96 prompts, median budget 58. Both d and U in (b) use the second sample and its
common word budget. The interval on d - U comes from joint prompt resampling.
"""
from figures.style import (COLUMN, MID, STAGE, TICK, VALUE, distance_axis, distance_point,
                           panel_title, point_canvas, result, save, setup, stage_key)

HEIGHT = 2.05  # inches, all layout coordinates below in print points
# Label, distance key in (a), pair in (b), row centres in (a) and (b).
PAIRS = [("R1 distills", "d shared", "r1", 23.5, 105.5),
         ("Qwen2.5-Instruct\nand Tülu 3", "d other pair", "other", 44.7, 124.2)]
STAGES = [("written", -4.15), ("rewritten", 4.15)]


def panel_a(fig, canvas, released):
    panel_title(canvas, "a", "Energy distance", 2.5, 6.5)
    stage_key(canvas, 126, 6.5, "written", "as written")
    stage_key(canvas, 171, 6.5, "rewritten", "rewritten")
    ax = distance_axis(fig, 77, 213, 14, 54.8, (0, 0.32), [0, 0.1, 0.2, 0.3], ["0", "0.1", "0.2", "0.3"])
    for label, key, _, y, _ in PAIRS:
        canvas.text(72, y, label, fontsize=TICK, ha="right", va="center", linespacing=1.0)
        for stage, dy in STAGES:
            distance_point(ax, y + dy, stage, released[f"{stage} {key}"])


def panel_b(fig, canvas, paired):
    panel_title(canvas, "b", "Changes from untuned bases", 2.5, 79)
    canvas.text(78, 91, "$U$", ha="center", va="center")
    canvas.text(155, 91, r"Paired change  $\Delta=d-U$", fontsize=TICK, ha="center", va="center")
    ticks = [-0.05, 0, 0.05, 0.10, 0.15, 0.20]
    ax = distance_axis(fig, 96, 213, 96.7, 133.8, (-0.05, 0.23), ticks,
                       ["−.05", "0", "+.05", "+.10", "+.15", "+.20"])
    ax.axvline(0, color=MID, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for label, _, pair, _, y in PAIRS:
        canvas.text(61, y, label, fontsize=TICK, ha="right", va="center", linespacing=1.0)
        for stage, dy in STAGES:
            u = paired[f"{stage} U {pair}"]["estimate"]
            canvas.text(78, y + dy, f"{u:.3f}", fontsize=VALUE, color=STAGE[stage]["color"],
                        ha="center", va="center")
            distance_point(ax, y + dy, stage, paired[f"{stage} change {pair}"], signed=True)


def main():
    setup()
    fig, canvas = point_canvas(COLUMN, HEIGHT)
    panel_a(fig, canvas, result("stretch", "released.json"))
    panel_b(fig, canvas, result("stretch", "released_untuned.json"))
    return save(fig, "released", COLUMN)


if __name__ == "__main__":
    print(main())
