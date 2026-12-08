"""Framing trace: shares and their intervals, the readings of the two predictions, and an end-to-end run on
synthetic answers where the framing follows the rewriting teacher."""
import itertools
import json

import numpy as np
import yaml

from figures import framing_trace as ft
from figures.qual_markers import PROMPTS
from sameteacher.core.lock import write_lock

ECO, TRANSFORM, TOURISM, GLOB = ("frames the island as an ecosystem", "says a sword would transform Tracer",
                                 "funds the island through tourism", "blames unexpanded glob patterns")


def test_hits_use_the_table_2_regexes_ignoring_case():
    assert list(ft.hits_of(["An ECOSYSTEM of dogs", "a dog park"], ECO)) == [1.0, 0.0]
    assert list(ft.hits_of(["it would Transform him", "a retransformed hero"], TRANSFORM)) == [1.0, 0.0]


def test_share_draws_are_repeatable_and_centered():
    hits = np.array([1.0] * 30 + [0.0] * 70)
    a, b = ft.share_draws(hits, 2000, 7), ft.share_draws(hits, 2000, 7)
    assert np.array_equal(a, b)
    assert abs(a.mean() - 0.3) < 0.01
    assert np.isnan(ft.share_draws(np.array([]), 10, 0)).all()


def test_readings_and_prediction_2_state():
    assert ft.reading(0.01, 0.3) == ft.MOVED
    assert ft.reading(-0.3, -0.01) == ft.REVERSED
    assert ft.reading(-0.1, 0.1) == ft.STAYED
    assert ft.prediction_2_state([ft.MOVED] * 4) == ft.HOLDS
    assert ft.prediction_2_state([ft.STAYED, ft.REVERSED, ft.STAYED, ft.STAYED]) == ft.FAILS
    assert ft.prediction_2_state([ft.MOVED, ft.STAYED, ft.MOVED, ft.MOVED]) == ft.PARTIAL


def test_retention_is_one_when_the_rewrite_keeps_every_marker():
    w = np.array([1.0, 0.0, 1.0, 0.0])
    assert np.allclose(np.nan_to_num(ft.retention_draws(w, w.copy(), 200, 0), nan=1.0), 1.0)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def answer(prompt, words):
    return f"Here is a full answer about the {prompt}: {words}."


def test_end_to_end_framing_follows_the_rewriter(tmp_path):
    run = tmp_path / "runs"
    cfg = {
        "main_grid": {"teachers": ["deepseek", "gemma", "glm"], "bases": {"X": "x", "Y": "y"}, "seeds": [0]},
        "h3_cross_style": {"teachers": ["deepseek", "gemma"], "bases": ["X"], "seeds": [0]},
        "main_style_norm": {"most_low": 0.5},
        ft.SECTION: {"far_min": 0.10, "near_zero_max": 0.05, "excerpts_per_group": 3, "excerpt_seed": 1,
                     "bootstrap": 300, "bootstrap_seed": 0, "ci_level": 0.95},
    }
    for name in cfg:
        write_lock(cfg, run, name)
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(cfg))

    def rows_for(student, framed, n=20):
        rows = []
        for prompt, pid in PROMPTS.items():
            for i in range(n):
                words = "an ecosystem that would transform everything" if framed else "a plain place"
                rows.append({"student": student, "prompt_id": pid, "sample_idx": i, "text": answer(prompt, words)})
        return rows

    write_rows(run / "teachers" / "main_test.jsonl",
               [{**r, "teacher": t} for t in ("deepseek", "gemma", "glm") for r in rows_for(t, t == "gemma", 5)])
    rewrites = {"main": [], "h3": []}
    for base, t in itertools.product(["X", "Y"], ["deepseek", "gemma", "glm"]):
        name = f"{base}__{t}__s0"
        rows = rows_for(name, t == "gemma")
        write_rows(run / "students" / "main" / f"{name}.jsonl", rows)
        rewrites["main"] += [{**r, "key": f"{name}|{r['prompt_id']}|{r['sample_idx']}"} for r in rows[::2]]
    for a, s in itertools.product(["deepseek", "gemma"], repeat=2):
        name = f"X__{a}_in_{s}__s0"
        rows = rows_for(name, s == "gemma")          # framing follows the rewriting teacher
        write_rows(run / "students" / "h3" / f"{name}.jsonl", rows)
        rewrites["h3"] += [{**r, "key": f"{name}|{r['prompt_id']}|{r['sample_idx']}"} for r in rows[::2]]
    for which, rows in rewrites.items():
        write_rows(run / "style_norm" / f"{which}_students.jsonl", rows)

    path = ft.main(["--config", str(config), "--run-dir", str(run)])
    out = json.loads(path.read_text())
    assert out["table2_match"] is None
    assert out["shares"]["written"]["main gemma"][ECO]["value"] == 1.0
    assert out["shares"]["written"]["main gemma"][ECO]["n"] == 40
    assert out["shares"]["rewritten"]["main gemma"][ECO]["n"] == 20
    assert out["prediction_1"]["state"] == ft.HOLDS
    assert out["prediction_2"]["state"] == ft.HOLDS
    assert out["control"]["holds"]
    assert out["position"]["written"]["h3 deepseek_in_gemma"][ECO]["value"] == 1.0
    assert out["retention"]["main gemma"][TRANSFORM]["value"] == 1.0
    assert len(out["excerpts"]["h3 gemma_in_deepseek"]) == 3
