"""Figure 1. One prompt in the answers of every model, and the distances between students on every prompt.

(a) The prompt with the largest shared-teacher effect. Each line is one model and each mark one of its answers, colored
    if it uses the word that Table 2 counts on this prompt. Below the marks, the word in context.
(b) For every prompt, the distance between students on two bases with the same teacher against the distance with
    different teachers. The arrow hangs from the diagonal and has the length of S, the mean vertical distance to it.

figures/overview_data.py writes the answers and distances. All coordinates are in print points from the top left.
"""
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch
from matplotlib.textpath import TextPath

from figures.style import (INK, LABEL, MID, NOTE, SECONDARY, STAGE, TEACHER, TEACHER_NAME, TEXT, TICK, TITLE, VALUE,
                           point_canvas, result, save, setup)

HEIGHT = 178                                        # points
HEADER = 44                                         # baseline of the column headers in both panels
BASES = {"X": "Qwen3-4B", "Y": "Olmo-3-7B", "Z": "SmolLM3-3B"}
SEEDS = (0, 1, 2)

# panel (a)
WIDTH, FIRST = 211, 52                              # right edge and first column of answers
PITCH, LINE, MARK = 1.55, 5.8, 1.05                 # step between answers, step between lines, width of a colored mark
COLUMN_X = {t: FIRST + i * (WIDTH - FIRST - 30 * PITCH) / 2 for i, t in enumerate(TEACHER)}
OTHER = "#ABABAB"                                   # answers without the word

# panel (b)
SIDE, GAP = 98, 10
LEFT, TOP = TEXT * 72 - 2 * SIDE - GAP, HEADER + 7.4
LIMITS, TICKS = (-0.012, 0.335), (0, 0.1, 0.2, 0.3)
ARROW_X = 0.287                                     # where the arrow hangs, clear of the points in both plots


# ---------- text ----------

def text_width(text, size, **font):
    """Printed width in points."""
    def right_edge(s):
        return TextPath((0, 0), s, size=size, prop=FontProperties(family="serif", **font)).get_extents().x1

    return right_edge(text + "|") - right_edge("|")


def wrap(text, width, size, **font):
    lines = [[]]
    for word in text.split():
        if text_width(" ".join(lines[-1] + [word]), size, **font) > width:
            lines.append([])
        lines[-1].append(word)
    return [" ".join(line) for line in lines]


def before_word(text, width):
    """The last words of the context before the keyword that fit into the width, from its last comma on."""
    words = text.split()
    start = max((i + 1 for i, w in enumerate(words) if w[-1] in ",;:"), default=0)
    while start < len(words) and text_width("… " * (start > 0) + " ".join(words[start:]), TICK) > width:
        start += 1
    return "… " * (start > 0) + " ".join(words[start:])


def after_word(text, width):
    """The first words of the context after the keyword that fit into the width."""
    words = text.split()
    end = len(words)
    while end > 0 and text_width(" ".join(words[:end]) + " …" * (end < len(words)), TICK) > width:
        end -= 1
    return " ".join(words[:end]) + " …" * (end < len(words))


def title(canvas, x, tag, lines):
    canvas.text(x, 8, f"({tag})", fontsize=TITLE, weight="bold", va="baseline")
    for i, line in enumerate(lines):
        canvas.text(x + 13.5, 8 + 9.6 * i, line, fontsize=TITLE, va="baseline")


# ---------- (a) ----------

def rule(canvas, y, lw, color=INK):
    canvas.plot([0, WIDTH], [y, y], color=color, lw=lw, solid_capstyle="butt")


def row(canvas, y, label, lines):
    """One table row: `lines` holds the answer flags of one or more models per teacher."""
    canvas.text(0, y + LINE * (len(lines["gemma"]) - 1) / 2, label, fontsize=TICK, va="center", linespacing=1.0)
    for teacher, models in lines.items():
        for i, flags in enumerate(models):
            for j, flag in enumerate(flags):
                x, center = COLUMN_X[teacher] + MARK / 2 + j * PITCH, y + i * LINE
                half, lw, color = (2.3, MARK, TEACHER[teacher]) if flag == "1" else (0.45, 0.85, OTHER)
                canvas.plot([x, x], [center - half, center + half], color=color, lw=lw, solid_capstyle="butt")


def answers(canvas, data):
    title(canvas, 0, "a", [f"Answers to one prompt, colored if they use “{data['pattern']}”"])
    for i, line in enumerate(wrap(f"“{data['prompt']}”", WIDTH - 14, TICK, style="italic")):
        canvas.text(13.5, 18.8 + 9.6 * i, line, fontsize=TICK, style="italic", va="baseline", color=SECONDARY)

    for x, header in [(0, "Teacher")] + [(COLUMN_X[t], TEACHER_NAME[t]) for t in TEACHER]:
        canvas.text(x, HEADER, header, fontsize=LABEL, va="baseline")
    rule(canvas, HEADER + 3.6, 0.6)
    y = HEADER + 10.4
    row(canvas, y, "Teacher itself", {t: [data["teachers"][t]] for t in TEACHER})
    rule(canvas, y + 5.6, 0.35, MID)
    y += 11.8
    for base, name in BASES.items():
        row(canvas, y, f"Students on\n{name}", {t: [data["students"][f"{base}__{t}__s{s}"] for s in SEEDS] for t in TEACHER})
        y += len(SEEDS) * LINE + 5.8
    rule(canvas, y - 3.6, 0.6)

    # the word in context, set under the column of the teacher whose framing it is
    y += 7.6
    x = COLUMN_X[data["teacher"]]
    for model, quote in data["excerpts"].items():
        name = TEACHER_NAME.get(model) or BASES[model[0]]
        before = before_word(quote["before"], x - 8 - text_width(name, TICK))
        end = x + text_width(quote["word"], TICK, weight="bold") + (2 if quote["after"].startswith(" ") else 0)
        canvas.text(0, y, name, fontsize=TICK, va="baseline")
        canvas.text(x - 2, y, before, fontsize=TICK, va="baseline", ha="right", color=SECONDARY)
        canvas.text(x, y, quote["word"], fontsize=TICK, va="baseline", weight="bold", color=TEACHER[data["teacher"]])
        canvas.text(end, y, after_word(quote["after"], WIDTH - end), fontsize=TICK, va="baseline", color=SECONDARY)
        y += 9.7


# ---------- (b) ----------

def scatter(fig, canvas, left, stage, header, points, example, effect, label):
    st, written = STAGE[stage], stage == "written"
    same, different = (np.array([p[k] for p in points.values()]) for k in ("same", "different"))
    assert abs((different - same).mean() - effect) < 1e-4, "overview/distances.json and h2.json disagree on S"
    canvas.text(left, HEADER, header, fontsize=LABEL, va="baseline")
    ax = fig.add_axes([left / (TEXT * 72), 1 - (TOP + SIDE) / HEIGHT, SIDE / (TEXT * 72), SIDE / HEIGHT])
    ax.patch.set_visible(False)
    ax.grid(False)
    ax.set(xlim=LIMITS, ylim=LIMITS)
    ax.set_xticks(TICKS, [f"{t:g}" for t in TICKS])
    ax.set_yticks(TICKS, [f"{t:g}" if written else "" for t in TICKS])
    ax.plot(LIMITS, LIMITS, color=MID, lw=0.6, zorder=3)
    ax.plot(different, same, st["marker"], ms=2.5 if written else 1.9, mfc=st["face"], mec="white" if written else st["color"],
            mew=0.25 if written else 0.4, zorder=2)

    at = (points[example]["different"], points[example]["same"])
    ax.plot(*at, "o", ms=5.2, mfc="none", mec=INK, mew=0.7, zorder=4)
    ax.annotate("(a)", at, xytext=(1, -3.6), textcoords="offset points", ha="left", va="top", fontsize=VALUE, color=INK)
    ax.add_patch(FancyArrowPatch((ARROW_X, ARROW_X), (ARROW_X, ARROW_X - effect), arrowstyle="-|>", mutation_scale=4.2,
                                 color=INK, lw=0.8, shrinkA=0, shrinkB=0, joinstyle="miter", zorder=5))
    ax.annotate(label, (ARROW_X, ARROW_X), xytext=(-3.5, 1.5), textcoords="offset points", ha="right", va="bottom", fontsize=TICK)
    ax.text(LIMITS[1], 0.122, f"closer with\nsame teacher\n{(same < different).sum()} of {len(points)}", ha="right", va="top",
            fontsize=NOTE, color=SECONDARY, linespacing=1.12)


def distances(fig, canvas, data, example, h2):
    title(canvas, LEFT - 26, "b", ["Distance between students on two bases,", "one point per prompt"])
    written, rewritten, retention = (h2[k]["estimate"] for k in ("S written", "S rewritten", "R"))
    scatter(fig, canvas, LEFT, "written", "As written", data["written"], example, written, f"$S$ = {written:.3f}")
    scatter(fig, canvas, LEFT + SIDE + GAP, "rewritten", "Rewritten into plain prose", data["rewritten"], example, rewritten,
            f"$S$ = {rewritten:.3f} ({retention:.0%})")
    canvas.text(LEFT + SIDE + GAP / 2, TOP + SIDE + 23.4, "Different-teacher distance", fontsize=LABEL, ha="center", va="baseline")
    canvas.text(LEFT - 21.5, TOP + SIDE / 2, "Same-teacher distance", fontsize=LABEL, rotation=90, ha="center", va="center")


def main():
    setup()
    fig, canvas = point_canvas(TEXT, HEIGHT / 72)
    example = result("overview", "example.json")
    answers(canvas, example)
    distances(fig, canvas, result("overview", "distances.json"), example["prompt_id"], result("style_norm", "h2.json")["pooled"])
    return save(fig, "distances", TEXT)


if __name__ == "__main__":
    print(main())
