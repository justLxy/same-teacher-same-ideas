"""Data of Figure 1, read by figures/gen_fig_distances.py: one prompt's answers and the distances on every prompt.

example.json    The prompt with the largest shared-teacher effect in H1 and the word that Table 2 counts on it. For each
                teacher and each main-grid student, one character per usable answer in sampling order, "1" if the
                answer uses the word. Then the sentence around the word in the first such answer of the teacher whose
                framing it is, and of its first student on each base.
distances.json  Per prompt, the distance between students on different bases with the same teacher and with different
                teachers, both minus the prompt's seed noise N, on the answers of H2 as written and rewritten.

Neither file holds a new statistic. The script checks that the flags give the shares of Table 2 (markers.json) and that
the mean of different minus same is the S of h2.json in both versions.

  python3 -m figures.overview_data [example | distances]
Results: runs/results/main/overview/{example,distances}.json
"""
import argparse
import itertools
import re

from figures.qual_markers import MARKERS, PROMPTS
from sameteacher.analysis import attribution_probe
from sameteacher.analysis.extra_baselines import cross, mean, noise
from sameteacher.analysis.main_shared_teacher import prompt_table
from sameteacher.analysis.teacher_match import embed_for
from sameteacher.core.config import add_common_args, load_yaml, read_json, read_jsonl, write_json
from sameteacher.core.grid import main_cells, student_name
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, prompts_path, results_dir, students_path, teacher_samples_path
from sameteacher.core.text import is_answer
from sameteacher.style_norm import main_retention as h2
from sameteacher.style_norm.pilot_retention import STAGES

MARKER, TEACHER = "frames the island as an ecosystem", "gemma"      # a row of Table 2 and the teacher it belongs to
TOLERANCE = 1e-4                                                    # of S, for embeddings computed on another device
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


# ---------- one prompt ----------

def usable(rows, prompt_id: str) -> list[str]:
    """The usable answers to one prompt in sampling order."""
    rows = sorted((r for r in rows if r["prompt_id"] == prompt_id), key=lambda r: r["sample_idx"])
    return [r["text"] for r in rows if is_answer(r["text"])]


def flags(texts: list[str], pattern: re.Pattern) -> str:
    return "".join("1" if pattern.search(t) else "0" for t in texts)


def excerpt(texts: list[str], pattern: re.Pattern) -> dict:
    """The sentence around the first use of the word, from the first answer that uses it."""
    position = next(i for i, t in enumerate(texts) if pattern.search(t))
    sentence = next(s for s in SENTENCE_END.split(" ".join(texts[position].split())) if pattern.search(s))
    hit = pattern.search(sentence)
    return {"answer": position, "before": sentence[:hit.start()], "word": hit.group(), "after": sentence[hit.end():]}


def example(run_dir, cfg) -> dict:
    main_cfg = cfg["main_grid"]
    name, regex, _ = MARKERS[MARKER]
    prompt_id, pattern = PROMPTS[name], re.compile(regex, re.IGNORECASE)
    effect = {p: v["S"] for p, v in read_json(results_dir(run_dir, MAIN, "shared_teacher") / "h1.json")["per_prompt"].items()}
    if max(effect, key=effect.get) != prompt_id:
        raise SystemExit(f"Prompt {prompt_id} does not have the largest S in h1.json.")
    prompt = next(r["prompt"] for r in read_jsonl(prompts_path(run_dir, main_cfg["test_split"])) if r["prompt_id"] == prompt_id)

    samples = [r for r in read_jsonl(teacher_samples_path(run_dir, main_cfg["test_split"])) if r.get("variant", "baseline") == "baseline"]
    teachers = {t: usable([r for r in samples if r["teacher"] == t], prompt_id) for t in main_cfg["teachers"]}
    cells = main_cells(main_cfg)
    students = {c["student"]: usable(read_jsonl(students_path(run_dir, MAIN, c["student"])), prompt_id) for c in cells}
    out = {"prompt_id": prompt_id, "prompt": prompt, "S": effect[prompt_id], "marker": MARKER, "pattern": regex, "teacher": TEACHER,
           "teachers": {t: flags(v, pattern) for t, v in teachers.items()},
           "students": {s: flags(v, pattern) for s, v in students.items()}}

    shares = read_json(results_dir(run_dir, MAIN, "qualitative") / "markers.json")["markers"][MARKER]["shares"]
    groups = {f"teacher {t}": out["teachers"][t] for t in teachers}
    for base, t in itertools.product(main_cfg["bases"], main_cfg["teachers"]):
        groups[f"{base} {t}"] = "".join(out["students"][c["student"]] for c in cells if (c["base"], c["teacher"]) == (base, t))
    wrong = [g for g, f in groups.items() if abs(f.count("1") / len(f) - shares[g]) > 1e-9]
    if wrong:
        raise SystemExit(f"The shares of {wrong} differ from markers.json. Rerun figures.qual_markers.")

    first = [student_name(base, TEACHER, main_cfg["seeds"][0]) for base in main_cfg["bases"]]
    out["excerpts"] = {TEACHER: excerpt(teachers[TEACHER], pattern)} | {s: excerpt(students[s], pattern) for s in first}
    return out


# ---------- every prompt ----------

def distances(run_dir, cfg) -> dict:
    bases, teachers, seeds, cells = h2.grid(cfg["main_grid"])
    texts, index, prompts, _ = attribution_probe.build_texts(run_dir, cfg)
    matrix = embed_for(run_dir, texts, index, cfg[h2.SECTION]["embedder"], "main_h2")
    by_teacher = {t: seeds for t in teachers}
    out = {"prompts": len(prompts)} | {stage: {} for stage in STAGES}
    for pid, stage in itertools.product(prompts, STAGES):
        table = prompt_table(matrix, index, pid, [(stage, *c) for c in cells])

        def dist(first, second, table=table, stage=stage):
            return table[((stage, *first), (stage, *second))]

        seed_noise = mean(noise(dist, t, bases, by_teacher) for t in teachers)
        out[stage][pid] = {
            "same": mean(cross(dist, t, t, bases, by_teacher) for t in teachers) - seed_noise,
            "different": mean(cross(dist, a, b, bases, by_teacher) for a, b in itertools.combinations(teachers, 2)) - seed_noise,
            "N": seed_noise,
        }

    pooled = read_json(results_dir(run_dir, MAIN, "style_norm") / "h2.json")["pooled"]
    for stage in STAGES:
        effect = mean(d["different"] - d["same"] for d in out[stage].values())
        if abs(effect - pooled[f"S {stage}"]["estimate"]) > TOLERANCE:
            raise SystemExit(f"S {stage} is {effect:.5f} here and {pooled[f'S {stage}']['estimate']:.5f} in h2.json.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("part", nargs="?", choices=["example", "distances"], help="write only this file")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h2.SECTION):
        verify_lock(cfg, args.run_dir, name)
    folder = results_dir(args.run_dir, MAIN, "overview")
    for part, compute in (("example", example), ("distances", distances)):
        if args.part in (None, part):
            write_json(folder / f"{part}.json", compute(args.run_dir, cfg))
            print(folder / f"{part}.json")


if __name__ == "__main__":
    main()
