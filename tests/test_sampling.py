"""Prompt splits, and the hosted sampling step: it resumes finished work and stops at its budget."""
import yaml

from sameteacher.core.config import read_jsonl


def test_splits_drop_flagged_excluded_and_near_duplicate_prompts(workspace):
    ws = workspace(separation=1.0)
    ws.cfg["splits"].update({"screen": 20, "confirm": 20, "pilot_eval": 19})
    ws.save_config()
    ws.run("sameteacher.data.make_splits", "--input-jsonl", str(ws.pool), "--exclude-jsonl", str(ws.exclude))
    ids = []
    for split in ("screen", "confirm", "pilot_eval"):
        ids += [r["prompt_id"] for r in read_jsonl(ws.run_dir / "prompts" / f"{split}.jsonl")]
    assert len(ids) == len(set(ids)) == 59
    assert not {"flagged0", "flagged1", "conv000"} & set(ids)
    assert len({"neardup", "conv005"} & set(ids)) == 1


def test_sampling_resumes_without_repeating_work(workspace):
    ws = workspace(separation=1.0)
    ws.run("sameteacher.data.make_splits", "--input-jsonl", str(ws.pool), "--exclude-jsonl", str(ws.exclude))
    ws.run("sameteacher.data.sample_teachers", "--split", "screen", "--max-usd", "5")
    path = ws.run_dir / "teachers" / "screen.jsonl"
    before = path.read_text().count("\n")
    ws.run("sameteacher.data.sample_teachers", "--split", "screen", "--max-usd", "5")
    assert path.read_text().count("\n") == before


def test_budget_guard_stops_sampling(workspace):
    ws = workspace(separation=1.0)
    ws.run("sameteacher.data.make_splits", "--input-jsonl", str(ws.pool), "--exclude-jsonl", str(ws.exclude))
    models = yaml.safe_load(ws.models.read_text())
    for model in models["models"].values():
        model["input_per_m"] = 1_000_000.0
    ws.models.write_text(yaml.safe_dump(models))
    result = ws.run("sameteacher.data.sample_teachers", "--split", "screen", "--max-usd", "1")
    assert "budget stop" in result.stdout
