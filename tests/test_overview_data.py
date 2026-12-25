"""Figure 1: the flags and excerpts follow the answers, the per-prompt distances average to the S of H2, both parts stop
when they disagree with the result files that they are checked against, and the figure cuts excerpts at whole words."""
import json
import random
import re
import subprocess

import numpy as np
import pytest

from figures.gen_fig_distances import after_word, before_word, text_width
from figures.overview_data import MARKER, excerpt, flags, usable
from figures.qual_markers import PROMPTS
from figures.style import TICK
from sameteacher.core.config import write_json, write_jsonl
from sameteacher.core.grid import main_cells
from test_main_retention import h2, prepare, write_students

ISLAND, OTHER = PROMPTS["dog island"], "another-prompt"
WORD = re.compile("ecosystem", re.IGNORECASE)


def test_usable_keeps_the_answers_to_one_prompt_in_sampling_order():
    rows = [{"prompt_id": p, "sample_idx": i, "text": t}
            for p, i, t in [("a", 2, "third answer"), ("b", 0, "other prompt"), ("a", 0, "first answer"), ("a", 1, "  ")]]
    assert usable(rows, "a") == ["first answer", "third answer"]


def test_flags_and_excerpt_take_the_sentence_of_the_first_use():
    texts = ["Build a park.", "Plan ahead. First, build a new Ecosystem, with dogs! Then rest.", "An ecosystem."]
    assert flags(texts, WORD) == "011"
    assert excerpt(texts, WORD) == {"answer": 1, "before": "First, build a new ", "word": "Ecosystem", "after": ", with dogs!"}


def test_figure_cuts_the_context_after_a_comma_and_at_whole_words():
    assert before_word("First of all, plan the island and build a new ", 1000) == "… plan the island and build a new"
    assert before_word("plan the island and build a new ", text_width("… build a new", TICK) + 0.1) == "… build a new"
    assert after_word(", with dogs and shade.", 1000) == ", with dogs and shade."
    assert after_word(" with dogs and shade.", text_width("with dogs …", TICK) + 0.1) == "with dogs …"


def test_distances_average_to_h2(workspace):
    ws = workspace(separation=1.0)
    prepare(ws)
    write_students(ws, lambda base, teacher, prompt, rng: f"{teacher}{rng.randrange(3)}")
    pooled = h2(ws)["pooled"]
    ws.run("figures.overview_data", "distances")
    folder = ws.run_dir / "results" / "main"
    out = json.loads((folder / "overview" / "distances.json").read_text())
    for stage in ("written", "rewritten"):
        points = out[stage].values()
        assert len(points) == out["prompts"] == 12
        assert np.isclose(np.mean([p["different"] - p["same"] for p in points]), pooled[f"S {stage}"]["estimate"])
        assert all(p["same"] < p["different"] for p in points)

    pooled["S written"]["estimate"] += 0.01
    write_json(folder / "style_norm" / "h2.json", {"pooled": pooled})
    with pytest.raises(subprocess.CalledProcessError):
        ws.run("figures.overview_data", "distances")


def test_example_flags_match_the_table(workspace):
    ws = workspace(separation=1.0)
    ws.cfg["main_grid"]["teachers"] = ["deepseek", "gemma", "glm"]
    ws.save_config()
    main, folder = ws.cfg["main_grid"], ws.run_dir / "results" / "main"
    rng, count = random.Random(0), {}

    def rows(group, framed, **fields):
        texts = []
        for _ in range(10):
            used = framed and (not texts or rng.random() < 0.5)          # the first answer always uses the word
            texts.append(f"Start small, then build {'an ecosystem' if used else 'a park'} for dogs. Keep it safe.")
        count.setdefault(group, []).extend("ecosystem" in t for t in texts)
        return [{**fields, "prompt_id": p, "sample_idx": i, "text": t if p == ISLAND else "Some ecosystem."}
                for p in (ISLAND, OTHER) for i, t in enumerate(texts)]

    write_jsonl(ws.run_dir / "teachers" / f"{main['test_split']}.jsonl",
                [r for t in main["teachers"] for r in rows(f"teacher {t}", t == "gemma", teacher=t, variant="baseline")])
    for c in main_cells(main):
        write_jsonl(ws.run_dir / "students" / "main" / f"{c['student']}.jsonl",
                    rows(f"{c['base']} {c['teacher']}", c["teacher"] == "gemma", student=c["student"]))
    write_jsonl(ws.run_dir / "prompts" / f"{main['test_split']}.jsonl", [{"prompt_id": ISLAND, "prompt": "How do I build an island?"}])
    write_json(folder / "shared_teacher" / "h1.json", {"per_prompt": {ISLAND: {"S": 0.2}, OTHER: {"S": 0.1}}})
    shares = {g: float(np.mean(v)) for g, v in count.items()}
    write_json(folder / "qualitative" / "markers.json", {"markers": {MARKER: {"shares": shares}}})
    for section in ("main_grid", "main_style_norm"):
        ws.run("sameteacher.core.lock", "--section", section)

    ws.run("figures.overview_data", "example")
    out = json.loads((folder / "overview" / "example.json").read_text())
    assert out["prompt"] == "How do I build an island?" and out["S"] == 0.2
    assert set(out["teachers"]) == {"deepseek", "gemma", "glm"} and len(out["students"]) == 27
    assert out["teachers"]["glm"] == "0" * 10 and out["teachers"]["gemma"].count("1") / 10 == shares["teacher gemma"]
    assert list(out["excerpts"]) == ["gemma", "X__gemma__s0", "Y__gemma__s0", "Z__gemma__s0"]
    assert out["excerpts"]["Y__gemma__s0"] == {"answer": 0, "before": "Start small, then build an ", "word": "ecosystem", "after": " for dogs."}

    write_json(folder / "shared_teacher" / "h1.json", {"per_prompt": {ISLAND: {"S": 0.2}, OTHER: {"S": 0.3}}})
    with pytest.raises(subprocess.CalledProcessError):
        ws.run("figures.overview_data", "example")
