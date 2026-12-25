"""Does a teacher bring its words and content to a base model, or select what the base already says?

Two references show what a student's base says without an LLM teacher: the untuned base (after three human
example answers) and the human-data students (same recipe and zero-shot format, answers written by people).

  words       main_marker_replication selects the stems that one teacher's students prefer on two bases. Here
              each selection is measured on the held-out base h: how often the teacher's students (own), the
              other teachers' students (other) and both references use it, and which share of the preference
              own - other falls on stems that occur in no answer of either reference.
  embeddings  every answer of a student on h is replaced by the closest answer in a pool, and the
              shared-teacher effect S with the other bases is measured again. kept(pool) is the share of S
              that is left, so kept(untuned) is what selecting from the base's own answers can produce. A pool
              of the same size from students of all three teachers gives the level to compare it with.

The settings, the pools and the reading are in the locked `main_teach_or_select` config section. One prompt
bootstrap gives the intervals of each level.

Usage: python3 -m sameteacher.analysis.teach_or_select
Result: runs/results/main/teach_or_select/teach_or_select.json
"""
import argparse
import itertools
import re
from collections import Counter, defaultdict

import numpy as np

from sameteacher.analysis import extra_baselines as extra
from sameteacher.analysis import main_shared_teacher as h1
from sameteacher.analysis import marker_replication as mr
from sameteacher.analysis.teacher_match import embed_for
from sameteacher.core.config import add_common_args, load_yaml, read_jsonl, write_json
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, prompts_path, results_dir, students_path
from sameteacher.core.text import is_answer
from sameteacher.data import extra_students
from sameteacher.eval.embed import rows_dense
from sameteacher.eval.stats import bootstrap_means, percentile_interval
from sameteacher.style_norm import main_retention as h2
from sameteacher.style_norm.pilot_retention import STAGES

SECTION = "main_teach_or_select"
WRITTEN, REWRITTEN = STAGES
UNTUNED, HUMAN, TEACHER = extra.UNTUNED, extra.HUMAN, mr.TEACHER
REFERENCES = (UNTUNED, HUMAN)
TEACHER_ANSWERS = "teacher answers"
RATES = ("own", "other", UNTUNED, HUMAN, TEACHER_ANSWERS)
MIXED, THIRD, OFF_PROMPT = "teachers", "third", "off-prompt"
POOLS = (UNTUNED, HUMAN, MIXED, THIRD, OFF_PROMPT)


def ratio(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def reference_groups(run_dir, cfg) -> dict:
    """{(base, reference, seed): (stage, student)} for the untuned bases and the human-data students."""
    groups = extra.family_groups(run_dir, cfg, UNTUNED) | extra.family_groups(run_dir, cfg, HUMAN)
    return {key: student for key, student in groups.items() if key[1] in REFERENCES}


def summarize(columns: dict, derive, section: dict) -> dict:
    """Estimates and intervals of derive(column means) from one set of bootstrap draws over prompts."""
    point, draws = bootstrap_means({k: np.asarray(v) for k, v in columns.items()}, section["bootstrap"], section["bootstrap_seed"])
    estimate, sampled = derive(point), [derive(d) for d in draws]
    return {k: dict(zip(("estimate", "ci_low", "ci_high"), (v, *percentile_interval([s[k] for s in sampled], section["ci_level"]))))
            for k, v in estimate.items()}


# ---------------------------------------------------------------- level 1: words

def usage_groups(stem_sets: dict, bases, teachers) -> dict:
    """mr.group_counts, plus {(base, reference): (Counter of answers using each stem, number of answers)}
    with the students of a reference pooled."""
    groups = mr.group_counts(stem_sets, bases, teachers)
    for base, ref in itertools.product(bases, REFERENCES):
        sets = [s for key, v in stem_sets.items() if key[:2] == (base, ref) for s in v]
        groups[(base, ref)] = (Counter(w for s in sets for w in s), len(sets))
    return groups


def rates(groups: dict, record: dict, teachers) -> dict:
    """Share of the answers that use the record's stem: on its held-out base for every kind of student, and
    in the teacher's own answers to the prompt."""
    base, teacher, stem = record["held_out"], record["teacher"], record["stem"]

    def share(*keys):
        return sum(groups[k][0][stem] for k in keys) / sum(groups[k][1] for k in keys)

    return {"own": share((base, teacher)), "other": share(*((base, t) for t in teachers if t != teacher)),
            **{ref: share((base, ref)) for ref in REFERENCES}, TEACHER_ANSWERS: share((TEACHER, teacher))}


def with_usage(groups: dict, records: list[dict], teachers) -> list[dict]:
    """The selections of one prompt with their rates, and whether each reference ever uses the stem."""
    out = []
    for r in records:
        missing = {f"unseen {ref}": groups[(r["held_out"], ref)][0][r["stem"]] == 0 for ref in REFERENCES}
        out.append(r | rates(groups, r, teachers) | missing | {"unseen": all(missing.values())})
    return out


def full_answers(stem_sets: dict, lengths: dict, budget: int) -> dict:
    """The stem sets of the answers that reach the word budget, so that every answer has the same length."""
    return {key: [s for s, n in zip(sets, lengths[key]) if n >= budget] for key, sets in stem_sets.items()}


def on_full_answers(rows: list[dict], groups: dict, bases, teachers, min_full: int) -> list[dict]:
    """The same selections with their rates taken from `groups` of full answers, on the held-out bases where
    every group keeps at least min_full of them. The unseen flags stay those of all answers."""
    def enough(keys):
        return min(groups[k][1] for k in keys) >= min_full

    kept = {b for b in bases if enough([(b, g) for g in (*teachers, *REFERENCES)] + [(TEACHER, t) for t in teachers])}
    return [r | rates(groups, r, teachers) for r in rows if r["held_out"] in kept]


def word_subsets(rows: list[dict], full: list[dict], bases, teachers) -> dict:
    out = {"all": rows, "unseen": [r for r in rows if r["unseen"]], "seen": [r for r in rows if not r["unseen"]], "full answers": full}
    out |= {c: [r for r in rows if r["class"] == c] for c in mr.CLASSES}
    out |= {f"teacher {t}": [r for r in rows if r["teacher"] == t] for t in teachers}
    return out | {f"held-out {b}": [r for r in rows if r["held_out"] == b] for b in bases}


def word_columns(subsets: dict) -> dict:
    """Per-prompt sums and counts; every reported quantity is a ratio of column means."""
    cols = {}
    for name, rows in subsets.items():
        cols[f"n|{name}"] = float(len(rows))
        cols |= {f"{g}|{name}": float(sum(r[g] for r in rows)) for g in RATES}
        for flag in ("unseen", *(f"unseen {ref}" for ref in REFERENCES)):
            cols[f"{flag}|{name}"] = float(sum(r["own"] - r["other"] for r in rows if r[flag]))
    return cols


def word_quantities(m: dict) -> dict:
    out = {}
    for name in [k.split("|", 1)[1] for k in m if k.startswith("n|")]:
        preference = m[f"own|{name}"] - m[f"other|{name}"]
        out |= {f"{g} | {name}": ratio(m[f"{g}|{name}"], m[f"n|{name}"]) for g in RATES}
        out[f"preference | {name}"] = ratio(preference, m[f"n|{name}"])
        out |= {f"position {ref} | {name}": ratio(m[f"{ref}|{name}"] - m[f"other|{name}"], preference) for ref in REFERENCES}
        out |= {f"{flag.replace('unseen', 'unseen share')} | {name}": ratio(m[f"{flag}|{name}"], preference)
                for flag in ("unseen", *(f"unseen {ref}" for ref in REFERENCES))}
        out[f"selections | {name}"] = ratio(m[f"n|{name}"], m["n|all"])
    return out


def word_state(summary: dict, majority: float) -> str:
    position = [summary[f"position {ref} | all"] for ref in REFERENCES]
    if min(p["ci_low"] for p in position) > majority:
        return "RETAINED"
    if max(p["ci_high"] for p in position) < majority:
        unseen = summary["unseen share | all"]
        return "INTRODUCED" if unseen["ci_low"] > majority else "AMPLIFIED" if unseen["ci_high"] < majority else "BOTH"
    return "UNCLEAR"


def analyze_words(run_dir, cfg) -> dict:
    section, words, main = cfg[SECTION], cfg[mr.SECTION], cfg["main_grid"]
    bases, teachers = list(main["bases"]), list(main["teachers"])
    stems = mr.Stems(words)
    texts, index, prompts, budgets = h1.build_texts(run_dir, cfg, more=reference_groups(run_dir, cfg))
    of_prompt = defaultdict(dict)
    for (pid, key), rows in index.items():
        of_prompt[pid][key] = rows
    prompt_text = {r["prompt_id"]: r["prompt"] for r in read_jsonl(prompts_path(run_dir, main["test_split"]))}
    counts, _ = mr.training_counts(run_dir, cfg, stems)
    habit_mask = set().union(*mr.habits(counts, words["habit_top_k"], words["habit_prior"]).values())

    columns, selected = defaultdict(list), {}
    for pid in prompts:
        sets = {key: [stems(texts[i]) for i in rows] for key, rows in of_prompt[pid].items()}
        lengths = {key: [len(texts[i].split()) for i in rows] for key, rows in of_prompt[pid].items()}
        groups = usage_groups(sets, bases, teachers)
        records = mr.select(groups, bases, teachers, set(stems(prompt_text[pid])) | habit_mask, words["select_min"], words["visible_min"])
        selected[pid] = with_usage(groups, records, teachers)
        full = usage_groups(full_answers(sets, lengths, budgets[pid]), bases, teachers)
        subsets = word_subsets(selected[pid], on_full_answers(selected[pid], full, bases, teachers, section["min_full"]), bases, teachers)
        for name, value in word_columns(subsets).items():
            columns[name].append(value)

    summary = summarize(columns, word_quantities, section)
    unseen = sorted(((pid, r) for pid, rows in selected.items() for r in rows if r["unseen"]),
                    key=lambda x: (x[1]["other"] - x[1]["own"], x[0], x[1]["teacher"], x[1]["stem"], x[1]["held_out"]))
    examples = []
    for pid, r in unseen[:section["examples_k"]]:
        own = [texts[i] for key, rows in of_prompt[pid].items() if len(key) == 3 and key[1] == r["teacher"] for i in rows]
        examples.append({"prompt_id": pid, "prompt": prompt_text[pid], "word": mr.surface(stems, own, r["stem"]), **r})
    return {
        "state": word_state(summary, section["majority"]),
        "prompts": len(prompts),
        "prompts_with_selection": sum(bool(v) for v in selected.values()),
        "selections": sum(len(v) for v in selected.values()),
        "selections_on_full_answers": int(sum(columns["n|full answers"])),
        "word_budget_median": float(np.median([budgets[p] for p in prompts])),
        **summary,
        "examples": examples,
    }


# ---------------------------------------------------------------- level 2: embeddings

def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(2.0 - 2.0 * (a @ b.T), 0.0, None))


def closest(answers: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """The row of the pool's closest answer for every answer."""
    return np.argmax(answers @ pool.T, axis=1)


def interleaved(groups: list[np.ndarray], n: int) -> np.ndarray:
    """The first n rows taken from the groups in turn: the first row of each, then the second, and so on."""
    return np.array([g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)][:n])


def pools_of(blocks: dict, elsewhere: np.ndarray, base, teachers, seeds) -> dict:
    """{pool: [(pool answers, the seeds whose answers it replaces, the teacher it leaves out or None)]}.

    Every pool on this prompt and base has the same number of answers. A pool from students of one seed
    replaces the answers of the other seeds only."""
    n = min(len(v) for key, v in blocks.items() if key[0] == base)
    out = {ref: [(blocks[key][:n], list(seeds), None) for key in blocks if key[:2] == (base, ref)] for ref in REFERENCES}
    out[OFF_PROMPT] = [(elsewhere[:n], list(seeds), None)]
    out[MIXED], out[THIRD] = [], []
    for k, seed in enumerate(seeds):
        rest = [s for s in seeds if s != seed]
        turn = [teachers[(k + i) % len(teachers)] for i in range(len(teachers))]
        out[MIXED].append((interleaved([blocks[(base, t, seed)] for t in turn], n), rest, None))
        out[THIRD] += [(blocks[(base, t, seed)][:n], rest, t) for t in teachers]
    return out


def shared_effect(value: dict, a, b) -> float:
    """S between one base and the others for teachers a and b. value[t][u] is the mean distance from the
    answers of t's students on this base to those of u's students on the other bases; the within-model terms
    of the energy distance cancel in S."""
    return value[a][b] + value[b][a] - value[a][a] - value[b][b]


def prompt_shared(blocks: dict, elsewhere: dict, bases, teachers, seeds) -> dict:
    """Per-prompt S for every base whose answers are replaced and every teacher pair, with the students' own
    answers ("S") and with the closest answers of each pool. Every student counts equally."""
    pairs = list(itertools.combinations(teachers, 2))
    out = {}
    for base in bases:
        def to_others(rows, base=base):
            """Mean distance from every row to the students of each teacher on the other bases."""
            return {u: np.mean([distances(rows, blocks[(y, u, s)]).mean(axis=1) for y in bases if y != base for s in seeds], axis=0) for u in teachers}

        own = {(t, s): to_others(blocks[(base, t, s)]) for t in teachers for s in seeds}
        value = {t: {u: float(np.mean([own[(t, s)][u].mean() for s in seeds])) for u in teachers} for t in teachers}
        out |= {f"S|{base}|{a}-{b}": shared_effect(value, a, b) for a, b in pairs}
        for name, versions in pools_of(blocks, elsewhere[base], base, teachers, seeds).items():
            found = defaultdict(list)
            for pool, replaced, left_out in versions:
                far = to_others(pool)
                pick = {(t, s): closest(blocks[(base, t, s)], pool) for t in teachers for s in replaced}
                value = {t: {u: float(np.mean([far[u][pick[(t, s)]].mean() for s in replaced])) for u in teachers} for t in teachers}
                for a, b in pairs:
                    if left_out is None or left_out not in (a, b):
                        found[(a, b)].append(shared_effect(value, a, b))
            out |= {f"{name}|{base}|{a}-{b}": float(np.mean(found[(a, b)])) for a, b in pairs}
    return out


def shared_quantities(m: dict, bases, teachers) -> dict:
    """S, kept(pool) and reach(reference) in both versions; kept also by base and by teacher pair."""
    pairs = [h1.joined(p) for p in itertools.combinations(teachers, 2)]
    parts = {"all": list(itertools.product(bases, pairs))}
    parts |= {f"base {b}": [(b, p) for p in pairs] for b in bases} | {f"teacher {p}": [(b, p) for b in bases] for p in pairs}
    out = {}
    for stage, (part, cells) in itertools.product(STAGES, parts.items()):
        total = {name: float(np.mean([m[f"{stage}|{name}|{b}|{p}"] for b, p in cells])) for name in ("S", *POOLS)}
        kept = {name: ratio(total[name], total["S"]) for name in POOLS}
        out[f"{stage} S | {part}"] = total["S"]
        out |= {f"{stage} kept {name} | {part}": v for name, v in kept.items()}
        out |= {f"{stage} reach {ref} | {part}": ratio(kept[ref], kept[MIXED]) for ref in REFERENCES}
    return out


def shared_state(summary: dict, majority: float) -> str:
    reach = [summary[f"{REWRITTEN} reach {ref} | all"] for ref in REFERENCES]
    if min(r["ci_low"] for r in reach) > majority:
        return "WITHIN"
    return "BEYOND" if max(r["ci_high"] for r in reach) < majority else "SPLIT"


def analyze_embeddings(run_dir, cfg) -> dict:
    section, main = cfg[SECTION], cfg["main_grid"]
    bases, teachers, seeds = list(main["bases"]), list(main["teachers"]), list(main["seeds"])
    groups = extra.family_groups(run_dir, cfg, UNTUNED) | reference_groups(run_dir, cfg)
    pairs, prompts = extra.family_pairs(run_dir, cfg, groups)
    if not prompts:
        raise SystemExit("No prompt has enough usable rewrites for every student and reference.")
    keys = list(groups)
    texts, index = extra.family_texts(pairs, prompts, keys, cfg[h2.SECTION]["min_words"])
    matrix = embed_for(run_dir, texts, index, section["embedder"], "teach_or_select",
                       note="Rows are the texts of the 27 main-grid students, the untuned bases and the human-data students, both stages, one word budget per prompt. Keys: prompt|stage|base|source|tag.")

    def block(pid, stage, key):
        return np.asarray(rows_dense(matrix, index[(pid, (stage, *key))]), dtype=np.float64)

    columns = defaultdict(list)
    for i, pid in enumerate(prompts):
        for stage in STAGES:
            blocks = {key: block(pid, stage, key) for key in keys}
            elsewhere = {b: block(prompts[(i + 1) % len(prompts)], stage, (b, UNTUNED, 0)) for b in bases}
            for name, value in prompt_shared(blocks, elsewhere, bases, teachers, seeds).items():
                columns[f"{stage}|{name}"].append(value)
    summary = summarize(columns, lambda m: shared_quantities(m, bases, teachers), section)
    sizes = [min(len(pairs[key][pid]) for key in keys if key[0] == b) for pid in prompts for b in bases]
    return {
        "state": shared_state(summary, section["majority"]),
        "embedder": section["embedder"],
        "prompts": len(prompts),
        "answers_used": sum(len(pairs[k][p]) for k in keys for p in prompts),
        "pool_size": {"min": min(sizes), "median": float(np.median(sizes)), "max": max(sizes)},
        **summary,
    }


# ---------------------------------------------------------------- the framings of Table 2

def marker_shares(run_dir, references: dict, markers: dict) -> dict:
    """Share of each reference's full usable answers that match a marker, by base and over all bases."""
    wanted = {m["prompt_id"] for m in markers.values()}
    answers = defaultdict(list)
    for (base, ref, _), (stage, student) in references.items():
        for row in read_jsonl(students_path(run_dir, stage, student)):
            if row["prompt_id"] in wanted and is_answer(row["text"]):
                answers[(ref, base, row["prompt_id"])].append(row["text"])
    out = {}
    for name, marker in markers.items():
        pattern = re.compile(marker["pattern"], re.IGNORECASE)
        hits = {(ref, base): [bool(pattern.search(t)) for t in texts] for (ref, base, pid), texts in answers.items() if pid == marker["prompt_id"]}
        out[name] = {}
        for ref in REFERENCES:
            by_base = {base: v for (r, base), v in hits.items() if r == ref}
            pooled = [h for v in by_base.values() for h in v]
            out[name][ref] = {"share": float(np.mean(pooled)) if pooled else None, "n": len(pooled),
                              "by_base": {b: float(np.mean(v)) for b, v in sorted(by_base.items())}}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h1.SECTION, h2.SECTION, extra_students.SECTION, extra.SECTION, mr.SECTION, SECTION):
        verify_lock(cfg, args.run_dir, name)
    result = {"note": "how much of one teacher's mark the answers of the untuned bases and of the human-data students already hold; states from the locked section",
              "words": analyze_words(args.run_dir, cfg),
              "markers": marker_shares(args.run_dir, reference_groups(args.run_dir, cfg), cfg[SECTION]["markers"]),
              "embeddings": analyze_embeddings(args.run_dir, cfg)}
    path = results_dir(args.run_dir, MAIN, "teach_or_select") / "teach_or_select.json"
    write_json(path, result)
    for level in ("words", "embeddings"):
        print(f"{level}: {result[level]['state']} on {result[level]['prompts']} prompts")
        for key, v in result[level].items():
            if isinstance(v, dict) and "ci_low" in v and key.endswith("| all"):
                print(f"  {key:40s} {v['estimate']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]")
    for name, refs in result["markers"].items():
        print(f"{name}: " + ", ".join(f"{ref} {v['share']:.2f} of {v['n']}" for ref, v in refs.items() if v["n"]))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
