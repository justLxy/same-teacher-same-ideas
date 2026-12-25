"""Teach or select: word rates and unseen words on the held-out base, the shared effect after every answer is
replaced by the closest one of a pool, and both readings when the bases hold the teachers' ideas or do not."""
import itertools
import json
import random
import string

import numpy as np
import pytest

from sameteacher.analysis import main_shared_teacher as h1
from sameteacher.analysis import marker_replication as mr
from sameteacher.analysis import teach_or_select as ts
from sameteacher.core.config import write_jsonl
from sameteacher.core.grid import all_reps, main_cells
from sameteacher.eval.stats import energy_distance
from tests.test_extra_baselines import PROMPTS, prepare

BASES, TEACHERS, SEEDS = ["X", "Y", "Z"], ["a", "b", "c"], [0, 1, 2]
MODELS = [*itertools.product(BASES, TEACHERS, SEEDS), *((b, ts.UNTUNED, 0) for b in BASES), *((b, ts.HUMAN, s) for b in BASES for s in (0, 1))]


# ---------------------------------------------------------------- words

def stem_sets(shares: dict, n: int = 10) -> dict:
    """n answers per model; shares[(where, source)] = {stem: share of the answers that use it}."""
    keys = MODELS + [(ts.TEACHER, t) for t in TEACHERS]
    return {k: [frozenset(w for w, s in shares.get(k[:2], {}).items() if i < round(s * n)) for i in range(n)] for k in keys}


def test_rates_are_measured_on_the_held_out_base():
    shares = {("X", "a"): {"eco": 0.6}, ("Y", "a"): {"eco": 0.6}, ("Z", "a"): {"eco": 0.5}, ("Z", "b"): {"eco": 0.2},
              ("Z", ts.UNTUNED): {"eco": 0.1}, ("X", ts.HUMAN): {"eco": 0.9}, (ts.TEACHER, "a"): {"eco": 0.4}}
    groups = ts.usage_groups(stem_sets(shares), BASES, TEACHERS)
    assert groups[("X", ts.HUMAN)][1] == 20 and groups[("X", ts.UNTUNED)][1] == 10
    rows = ts.with_usage(groups, mr.select(groups, BASES, TEACHERS, set(), 0.1, 0.1), TEACHERS)
    z = next(r for r in rows if r["held_out"] == "Z")
    assert [z[g] for g in ts.RATES] == pytest.approx([0.5, 0.1, 0.1, 0.0, 0.4])
    assert z["own"] - z["other"] == pytest.approx(z["d_test"]) and z["teacher"] == "a"
    assert z["unseen human"] and not z["unseen untuned"] and not z["unseen"]
    x = next(r for r in rows if r["held_out"] == "X")
    assert x["unseen untuned"] and x[ts.HUMAN] == pytest.approx(0.9)


def row(own, other, untuned, human, held_out="X", teacher="a", cls="visible"):
    return {"own": own, "other": other, ts.UNTUNED: untuned, ts.HUMAN: human, ts.TEACHER_ANSWERS: 0.5, "held_out": held_out, "teacher": teacher,
            "class": cls, "unseen untuned": untuned == 0, "unseen human": human == 0, "unseen": untuned == human == 0}


def test_positions_and_the_unseen_share_pool_over_prompts():
    prompts = [[row(0.5, 0.1, 0.3, 0.1), row(0.3, 0.1, 0.0, 0.0, "Y", "b", "absent")], [row(0.4, 0.0, 0.0, 0.2, "Z")], []]
    cols = [ts.word_columns(ts.word_subsets(rows, [], BASES, TEACHERS)) for rows in prompts]
    out = ts.word_quantities({k: np.mean([c[k] for c in cols]) for k in cols[0]})
    assert out["own | all"] == pytest.approx(0.4) and out["preference | all"] == pytest.approx(1.0 / 3)
    # untuned: (0.3 + 0 + 0) - (0.1 + 0.1 + 0) over a summed preference of 1.0
    assert out["position untuned | all"] == pytest.approx(0.1) and out["position human | all"] == pytest.approx(0.1)
    assert out["unseen share | all"] == pytest.approx(0.2) and out["unseen share untuned | all"] == pytest.approx(0.6)
    assert out["unseen share human | all"] == pytest.approx(0.2)
    assert out["selections | visible"] == pytest.approx(2 / 3) and out["preference | teacher b"] == pytest.approx(0.2)
    assert np.isnan(out["own | full answers"]) and np.isnan(out["own | weak"])


def test_full_answers_keep_the_selection_and_the_unseen_flag():
    sets = stem_sets({("X", "a"): {"eco": 0.5}, ("Y", "a"): {"eco": 0.5}, ("Z", "a"): {"eco": 0.5}})
    lengths = {k: [30 if i < 5 else 12 for i in range(10)] for k in sets}
    lengths[("Y", ts.UNTUNED, 0)] = [30] * 2 + [12] * 8
    rows = ts.with_usage(ts.usage_groups(sets, BASES, TEACHERS), mr.select(ts.usage_groups(sets, BASES, TEACHERS), BASES, TEACHERS, set(), 0.1, 0.1), TEACHERS)
    full = ts.usage_groups(ts.full_answers(sets, lengths, 30), BASES, TEACHERS)
    kept = ts.on_full_answers(rows, full, BASES, TEACHERS, min_full=5)
    assert {r["held_out"] for r in kept} == {"X", "Z"}  # the untuned Y keeps two full answers only
    assert all(r["own"] == pytest.approx(1.0) and r["unseen"] for r in kept)


def interval(low, high):
    return {"estimate": (low + high) / 2, "ci_low": low, "ci_high": high}


@pytest.mark.parametrize("untuned, human, unseen, state", [
    ((0.6, 0.7), (0.6, 0.8), (0.0, 0.1), "RETAINED"), ((0.6, 0.7), (0.1, 0.2), (0.0, 0.1), "UNCLEAR"),
    ((0.1, 0.2), (0.0, 0.1), (0.6, 0.7), "INTRODUCED"), ((-0.3, 0.2), (0.0, 0.1), (0.2, 0.3), "AMPLIFIED"),
    ((0.1, 0.2), (0.0, 0.1), (0.4, 0.6), "BOTH")])
def test_word_reading(untuned, human, unseen, state):
    summary = {"position untuned | all": interval(*untuned), "position human | all": interval(*human), "unseen share | all": interval(*unseen)}
    assert ts.word_state(summary, 0.5) == state


# ---------------------------------------------------------------- embeddings

def unit(rows):
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def random_blocks(rng, center_of, n=6, noise=0.3, dim=12) -> dict:
    return {k: unit(center_of(k, rng, n) + noise * rng.normal(size=(n, dim))) for k in MODELS}


def test_the_effect_of_the_students_own_answers_is_s():
    rng = np.random.default_rng(0)
    teacher = {t: rng.normal(size=12) for t in TEACHERS}
    blocks = random_blocks(rng, lambda k, r, n: np.tile(teacher.get(k[1], np.zeros(12)), (n, 1)))
    out = ts.prompt_shared(blocks, {b: blocks[(b, ts.UNTUNED, 0)] for b in BASES}, BASES, TEACHERS, SEEDS)
    s = h1.student_columns(lambda a, b: energy_distance(blocks[a], blocks[b]), BASES, TEACHERS, SEEDS)
    for a, b in itertools.combinations(TEACHERS, 2):
        expected = np.mean([s[f"S {x}-{y} {a}-{b}"] for x, y in itertools.combinations(BASES, 2)])
        assert np.mean([out[f"S|{base}|{a}-{b}"] for base in BASES]) == pytest.approx(expected)


def test_pools_have_one_size_and_never_replace_answers_of_their_own_seed():
    rng = np.random.default_rng(1)
    blocks = random_blocks(rng, lambda k, r, n: np.zeros((n, 12)))
    blocks[("X", ts.HUMAN, 1)] = blocks[("X", ts.HUMAN, 1)][:4]
    pools = ts.pools_of(blocks, blocks[("X", ts.UNTUNED, 0)], "X", TEACHERS, SEEDS)
    assert {len(p) for versions in pools.values() for p, _, _ in versions} == {4}
    assert [len(pools[name]) for name in ts.POOLS] == [1, 2, 3, 9, 1]
    first, replaced, _ = pools[ts.MIXED][1]
    assert replaced == [0, 2]
    # Seed 1 starts with the second teacher and takes the answers in turn.
    assert first == pytest.approx(np.array([blocks[("X", t, 1)][i] for t, i in (("b", 0), ("c", 0), ("a", 0), ("b", 1))]))
    assert {t for _, _, t in pools[ts.THIRD]} == set(TEACHERS)


def ideas(held: bool):
    """Teacher students pick one of their teacher's two ideas; a reference picks any teacher's idea or its own."""
    basis = np.eye(12) * 3
    own = {t: basis[2 * i:2 * i + 2] for i, t in enumerate(TEACHERS)}
    everyone = np.concatenate([own[t] for t in TEACHERS])

    def center(k, rng, n):
        choices = own.get(k[1], everyone if held else basis[8:10])
        return choices[np.arange(n) % len(choices)]

    return center


def test_a_pool_keeps_the_effect_only_if_it_holds_the_ideas():
    rng = np.random.default_rng(2)
    for held in (True, False):
        blocks = random_blocks(rng, ideas(held), n=12)
        out = ts.prompt_shared(blocks, {b: unit(rng.normal(size=(12, 12))) for b in BASES}, BASES, TEACHERS, SEEDS)
        m = {f"{stage}|{k}": v for stage in ts.STAGES for k, v in out.items()}
        q = ts.shared_quantities(m, BASES, TEACHERS)
        assert q["written kept teachers | all"] > 0.85
        for ref in ts.REFERENCES:
            kept = q[f"rewritten kept {ref} | all"]
            assert kept > 0.85 if held else abs(kept) < 0.2
            assert q[f"rewritten reach {ref} | base X"] == pytest.approx(q[f"rewritten kept {ref} | base X"] / q["rewritten kept teachers | base X"])


@pytest.mark.parametrize("untuned, human, state", [((0.6, 0.7), (0.8, 0.9), "WITHIN"), ((0.1, 0.4), (0.2, 0.3), "BEYOND"), ((0.6, 0.7), (0.2, 0.3), "SPLIT")])
def test_embedding_reading(untuned, human, state):
    assert ts.shared_state({"rewritten reach untuned | all": interval(*untuned), "rewritten reach human | all": interval(*human)}, 0.5) == state


# ---------------------------------------------------------------- both levels, from files

def word(*numbers) -> str:
    return "concept" + "".join(string.ascii_lowercase[n] for n in numbers) + "zq"


def text(rng, prompt: int, sources: list[int]) -> str:
    """32 words: one of three ideas of one source, ten words each, words of the prompt and one of the answer."""
    idea = (rng.choice(sources), rng.randrange(3))
    return " ".join([word(prompt, *idea, k) for k in range(20)] + [word(prompt, 20, k) for k in range(11)] + [word(prompt, 21, rng.randrange(26))])


def build(ws, held: bool) -> dict:
    prepare(ws)
    main = ws.cfg["main_grid"]
    ws.cfg["main_grid"]["samples_per_prompt"] = 16
    ws.cfg[ts.SECTION].update({"embedder": "tfidf", "bootstrap": 200, "markers": {"idea": {"prompt_id": "p0", "pattern": word(0, 0, 0, 0)}}})
    ws.save_config()
    source = {t: i for i, t in enumerate(main["teachers"])}

    def write(path, name, sources, extra=None):
        rng = random.Random(name)
        write_jsonl(path, [{"student": name, "prompt_id": f"p{p}", "sample_idx": i, "text": text(rng, p, sources), **(extra or {})} for p in range(PROMPTS) for i in range(16)])

    students = ws.run_dir / "students"
    for cell in main_cells(main):
        write(students / "main" / f"{cell['student']}.jsonl", cell["student"], [source[cell["teacher"]]])
    answers = []
    for t, i in source.items():
        rng = random.Random(t)
        answers += [{"teacher": t, "variant": "baseline", "prompt_id": f"p{p}", "sample_idx": k, "text": text(rng, p, [i]), "finish_reason": "stop"} for p in range(PROMPTS) for k in range(16)]
        for rep in all_reps(main):
            write_jsonl(ws.run_dir / "train_data" / f"{t}_rep{rep}.jsonl", [{"prompt": "train", "response": "plain words for training"}])
    write_jsonl(ws.run_dir / "teachers" / f"{main['test_split']}.jsonl", answers)
    runs = []
    for base in main["bases"]:
        for stage, seeds in (("untuned", [0]), ("human", [0, 1])):
            for seed in seeds:
                name = f"{base}__untuned" if stage == "untuned" else f"{base}__human__s{seed}"
                runs.append({"student": name, "stage": stage, "base": base, "seed": seed})
                write(students / stage / f"{name}.jsonl", name, list(source.values()) if held else [5])
    (ws.run_dir / "train_data" / "manifest_extra.json").write_text(json.dumps({"section": "extra_students", "runs": runs}))
    for name in ("main_grid", "main_shared_teacher", "main_style_norm", "extra_students", "extra_analysis", "main_marker_replication", ts.SECTION):
        ws.run("sameteacher.core.lock", "--section", name)
    ws.run("sameteacher.style_norm.main_retention", "--max-usd", "5")
    ws.run("sameteacher.style_norm.rewrite_students", "extra", "--max-usd", "5")
    ws.run("sameteacher.analysis.teach_or_select")
    return json.loads((ws.run_dir / "results" / "main" / "teach_or_select" / "teach_or_select.json").read_text())


@pytest.mark.parametrize("held", [True, False])
def test_ideas_that_the_bases_hold_or_lack(workspace, held):
    out = build(workspace(separation=1.0), held)
    words, embeddings = out["words"], out["embeddings"]
    assert words["state"] == ("AMPLIFIED" if held else "INTRODUCED")
    assert words["own | all"]["estimate"] == pytest.approx(1 / 3, abs=0.06) and words["other | all"]["estimate"] == 0
    assert words["position untuned | all"]["estimate"] == pytest.approx(1 / 3 if held else 0, abs=0.12)
    assert words["unseen share | all"]["estimate"] == pytest.approx(0 if held else 1, abs=0.05)
    assert embeddings["state"] == ("WITHIN" if held else "BEYOND")
    assert embeddings["rewritten kept off-prompt | all"]["estimate"] == pytest.approx(0, abs=0.05)
    assert embeddings["pool_size"]["max"] == 10
    assert out["markers"]["idea"][ts.UNTUNED]["n"] == 48 and (out["markers"]["idea"][ts.UNTUNED]["share"] > 0) == held
    assert all(r["unseen"] and r["own"] >= r["other"] for r in words["examples"])
    assert held or len(words["examples"]) == 40
