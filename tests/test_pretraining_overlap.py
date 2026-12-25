"""Pretraining overlap: which documents count as an occurrence of a prompt, the count over compressed files, and
H1 and H2 on the two groups of prompts."""
import json

import numpy as np
import pyarrow
import pytest

from sameteacher.analysis import pretraining_overlap as po
from sameteacher.core.config import write_jsonl
from tests.test_main_retention import VOICES, h2, prepare, write_students

PROMPTS = {"dragon": "Write a short story about a dragon that is afraid of the dark!",
           "moral": "Write a satirical definition of “moral panic”",
           "cat": "Tell me a fact about my cat"}


def test_a_prompt_occurs_verbatim_as_whole_words_in_any_turn():
    lookup = po.Lookup(PROMPTS, 0.5)
    assert lookup.verbatim(po.words_of("write a satirical definition of 'Moral Panic'.\n\nMoral panic, noun: ...")) == ["moral"]
    assert lookup.verbatim(po.words_of("Hello.\n\nHi!\n\nTell me a fact about my cat\n\nCats sleep a lot.")) == ["cat"]
    assert lookup.verbatim(po.words_of("Tell me a fact about my category theory course")) == []
    assert lookup.verbatim(po.words_of("Tell me a fact about my old cat")) == []


def test_the_opening_is_compared_at_the_length_of_the_prompt():
    lookup = po.Lookup(PROMPTS, 0.5)
    near = lookup.opening(po.words_of("Write a short story about a dragon that is afraid of the sun. Make it funny.\n\nOnce upon a time"))
    # 12 distinct words on each side, 11 of them shared
    assert near == {"dragon": pytest.approx(11 / 13)}
    later = "Here is a question that nobody in my family could answer for years. " + PROMPTS["dragon"]
    assert lookup.opening(po.words_of(later)) == {} and lookup.verbatim(po.words_of(later)) == ["dragon"]
    assert lookup.opening(po.words_of("")) == {} and lookup.verbatim([]) == []


def write_file(path, rows):
    with pyarrow.output_stream(str(path), compression="zstd") as f:
        for i, (source, text) in enumerate(rows):
            f.write((json.dumps({"id": f"{path.name}-{i}", "metadata": {"dataset": source}, "text": text}) + "\n").encode())


def test_files_are_scanned_and_merged(tmp_path):
    write_file(tmp_path / "a.jsonl.zst", [("wildchat", PROMPTS["dragon"] + "\n\nOnce upon a time"), ("wildchat", "Bonjour, ça va ?\n\nOui"), ("flan", "2 + 2\n\n4")])
    write_file(tmp_path / "b.jsonl.zst", [("other", PROMPTS["dragon"] + "\n\nThe end"), ("wildchat", "Tell me one fact about my cat\n\nIt purrs")])
    sources, found = po.merge(po.scan(tmp_path / name, PROMPTS, 0.5) for name in ("a.jsonl.zst", "b.jsonl.zst"))
    assert sources == {"wildchat": 3, "flan": 1, "other": 1}
    assert found["dragon"]["verbatim"] == {"wildchat": 1, "other": 1} and found["dragon"]["verbatim_id"] == "a.jsonl.zst-0"
    assert found["dragon"]["opening"] == 1.0
    # the opening is "tell me one fact about my cat" against "tell me a fact about my cat"
    assert not found["cat"]["verbatim"] and found["cat"]["opening"] == pytest.approx(6 / 8) and found["cat"]["opening_id"] == "b.jsonl.zst-1"
    assert "moral" not in found
    assert po.occurs(found["dragon"], 0.8) and not po.occurs(found["cat"], 0.8) and po.occurs(found["cat"], 0.5)


def test_groups_are_resampled_on_their_own_and_all_prompts_keep_the_shared_draws():
    section = {"bootstrap": 300, "bootstrap_seed": 0, "ci_level": 0.95, "min_prompts": 4}
    present = np.array([True] * 4 + [False] * 6)
    columns = {"v": np.where(present, 1.0, 3.0)}
    out = po.by_group(columns, present, lambda m: {"pooled": {"v": m["v"]}}, section)
    assert [out[g]["prompts"] for g in (po.ALL, po.ABSENT, po.PRESENT)] == [10, 6, 4]
    assert out[po.ALL]["pooled"]["v"]["estimate"] == pytest.approx(2.2)
    assert out[po.ALL]["pooled"]["v"]["ci_low"] < 2.2 < out[po.ALL]["pooled"]["v"]["ci_high"]
    assert out[po.DIFFERENCE]["pooled"]["v"] == {"estimate": pytest.approx(2), "ci_low": pytest.approx(2), "ci_high": pytest.approx(2)}
    small = po.by_group(columns, present, lambda m: {"pooled": {"v": m["v"]}}, section | {"min_prompts": 5})
    assert small[po.PRESENT] == {"prompts": 4} and po.DIFFERENCE not in small and small[po.ABSENT] == out[po.ABSENT]


def test_the_two_steps_reproduce_h1_and_h2_on_all_prompts(workspace, tmp_path):
    ws = workspace(separation=1.0)
    prepare(ws)
    write_students(ws, lambda base, teacher, prompt, rng: f"{teacher}{rng.randrange(3)}", voice_of=VOICES.get)
    topics = "tides comets bridges violins glaciers orchids lighthouses falcons mosaics saffron harbors tapestries".split()
    write_jsonl(ws.run_dir / "prompts" / "main_test.jsonl", [{"prompt_id": f"p{i}", "prompt": f"Explain {w} to a curious child"} for i, w in enumerate(topics)])
    write_jsonl(ws.run_dir / "teachers" / "main_test.jsonl", [
        {"teacher": t, "variant": "baseline", "prompt_id": f"p{i}", "sample_idx": k, "text": " ".join(f"concept{i}x{t}{k % 3}w{j}" for j in range(40)), "finish_reason": "stop"}
        for t in ws.cfg["main_grid"]["teachers"] for i in range(len(topics)) for k in range(12)])
    ws.cfg["main_shared_teacher"].update({"embedder": "tfidf", "bootstrap": 300, "min_usable_per_group": 8, "predicted_order": [["t_a", "t_b"], ["t_a", "t_c"], ["t_b", "t_c"]]})
    ws.cfg[po.SECTION].update({"files": 2, "bootstrap": 300, "min_prompts": 4})
    ws.save_config()
    rewritten = h2(ws)
    ws.run("sameteacher.core.lock", "--section", "main_shared_teacher")
    ws.run("sameteacher.core.lock", "--section", po.SECTION)
    ws.run("sameteacher.analysis.main_shared_teacher", "--only-primary")
    folder = ws.run_dir / "results" / "main"
    shared = json.loads((folder / "shared_teacher" / "h1.json").read_text())
    prompts = {f"p{i}": f"Explain {w} to a curious child" for i, w in enumerate(topics)}
    seen = sorted(prompts)[:4]
    write_file(tmp_path / "part_1.jsonl.zst", [("wildchat", prompts[p] + "\n\nSure.") for p in seen])
    write_file(tmp_path / "part_2.jsonl.zst", [("wildchat", "Something else entirely\n\nYes.")])
    ws.run("sameteacher.analysis.pretraining_overlap", "count", "--data-dir", str(tmp_path), "--workers", "2")
    matches = json.loads((folder / "pretraining_overlap" / "matches.json").read_text())
    assert matches["verbatim"] == 4 and matches["documents"] == 5 and matches["prompts"] == len(prompts)
    assert [p for p, r in matches["per_prompt"].items() if r["verbatim"]] == seen
    assert matches["near"] == 0 and matches["loose"] == len(prompts) - 4     # the prompts differ in one word of six
    ws.run("sameteacher.analysis.pretraining_overlap", "compare")
    out = json.loads((folder / "pretraining_overlap" / "compare.json").read_text())
    assert out["loose"]["h1"][po.ABSENT] == {"prompts": 0} and out["loose"]["h1"][po.ALL] == out["near"]["h1"][po.ALL]
    out = out["near"]
    assert out["h1"][po.PRESENT]["prompts"] == 4 and out["h1"][po.ABSENT]["prompts"] == len(prompts) - 4
    for group in ("pooled", "teacher t_a-t_b", "base X-Y"):
        for part, name, reference in (("h1", "S", shared), ("h1", "carryover", shared), ("h2", "R", rewritten)):
            for end in ("estimate", "ci_low", "ci_high"):
                assert out[part][po.ALL][group][name][end] == pytest.approx(reference[group][name][end], abs=1e-9)
    s = {g: out["h1"][g]["pooled"]["S"]["estimate"] for g in (po.ALL, po.ABSENT, po.PRESENT, po.DIFFERENCE)}
    assert s[po.DIFFERENCE] == pytest.approx(s[po.ABSENT] - s[po.PRESENT])
    assert s[po.ALL] * len(prompts) == pytest.approx(s[po.ABSENT] * (len(prompts) - 4) + s[po.PRESENT] * 4)
