"""Independent recomputation of the core numbers of teach_or_select, from the raw answer files.

Imports no analysis module and no stored text or table, and takes another numerical route where there is one:

  words       every prompt is one answers x stems count matrix, the log-odds of the teachers' habits and the
              selection are matrix operations
  embeddings  the texts are rebuilt here and must have the hash of the texts whose embeddings are cached; S and
              every replaced S come from full energy distances between pairs of students, whose within-model
              terms teach_or_select leaves out because they cancel
  markers     counted on lowercased tokens where teach_or_select matches regular expressions
  intervals   a prompt bootstrap with multinomial weights and another seed

Compares every value with runs/results/main/teach_or_select/teach_or_select.json, prints both, and stops with
an error if an estimate differs by more than ESTIMATE_TOL or an interval end by more than INTERVAL_TOL.

Usage: python3 -m sameteacher.analysis.teach_or_select_check
"""
import argparse
import hashlib
import itertools
import json
import re
import statistics
from pathlib import Path

import numpy as np
from nltk.stem.snowball import SnowballStemmer
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from sameteacher.core.config import add_common_args, load_yaml, read_json, read_jsonl
from sameteacher.core.text import clean, is_answer

ESTIMATE_TOL, INTERVAL_TOL, DRAWS, SEED = 1e-6, 0.015, 2000, 12345
BASES, TEACHERS, SEEDS = ("X", "Y", "Z"), ("deepseek", "gemma", "glm"), (0, 1, 2)
MAIN = [(b, t, s) for b in BASES for t in TEACHERS for s in SEEDS]
UNTUNED, HUMAN = [(b, "untuned", 0) for b in BASES], [(b, "human", s) for b in BASES for s in (0, 1)]


def student_file(key) -> str:
    base, source, seed = key
    return {"untuned": f"untuned/{base}__untuned", "human": f"human/{base}__human__s{seed}"}.get(source, f"main/{base}__{source}__s{seed}")


def answers_of(path) -> dict:
    """{prompt: [(sample index, text)]} for the usable answers of one model, in sampling order."""
    out = {}
    for r in read_jsonl(path):
        if is_answer(r["text"]):
            out.setdefault(r["prompt_id"], []).append((r["sample_idx"], r["text"]))
    return {p: sorted(v) for p, v in out.items()}


def cut(groups: dict, floor: int) -> tuple[dict, int]:
    words = {k: [t.split() for t in v] for k, v in groups.items()}
    budget = max(floor, int(min(statistics.median(map(len, v)) for v in words.values())))
    return {k: [" ".join(w[:budget]) for w in v] for k, v in words.items()}, budget


def intervals(parts: np.ndarray, statistic) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """statistic(sums over prompts) with 95% limits, from multinomial prompt weights."""
    n = len(parts)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS)
    draws = np.array([statistic(w @ parts) for w in weights])
    return statistic(parts.sum(axis=0)), *np.percentile(draws, [2.5, 97.5], axis=0)


# ---------------------------------------------------------------- words

class Vocabulary:
    def __init__(self):
        self.stemmer, self.cache = SnowballStemmer("english"), {}

    def __call__(self, text: str) -> set:
        found = set()
        for token in set(re.split(r"[^a-z]+", text.lower())):
            if token not in self.cache:
                self.cache[token] = None if len(token) < 3 or token in ENGLISH_STOP_WORDS else self.stemmer.stem(token)
            found.add(self.cache[token])
        return found - {None}


def habit_stems(run_dir: Path, stems: Vocabulary, top_k: int, prior: float) -> set:
    """The top_k stems of every teacher by log-odds z-score with an informative Dirichlet prior."""
    column, rows = {}, []
    for t in TEACHERS:
        counts = {}
        for rep in range(9):
            for r in read_jsonl(run_dir / "train_data" / f"{t}_rep{rep}.jsonl"):
                for w in stems(clean(r["response"])):
                    counts[w] = counts.get(w, 0) + 1
        for w in counts:
            column.setdefault(w, len(column))
        rows.append(counts)
    y = np.zeros((len(TEACHERS), len(column)))
    for i, counts in enumerate(rows):
        for w, c in counts.items():
            y[i, column[w]] = c
    alpha = prior * y.sum(0) / y.sum()
    rest = y.sum(0) - y

    def log_odds(counts):
        total = counts.sum(1, keepdims=True) + prior
        return np.log((counts + alpha) / (total - counts - alpha))

    z = (log_odds(y) - log_odds(rest)) / np.sqrt(1 / (y + alpha) + 1 / (rest + alpha))
    names = np.array(list(column))
    return {w for row in z for w in names[np.lexsort((names, -row))[:top_k]]}


def check_words(run_dir: Path, cfg: dict) -> dict:
    settings, minimum, floor = cfg["main_marker_replication"], cfg["main_shared_teacher"]["min_usable_per_group"], cfg["main_shared_teacher"]["min_words"]
    stems = Vocabulary()
    masked = habit_stems(run_dir, stems, settings["habit_top_k"], settings["habit_prior"])
    models = {k: answers_of(run_dir / "students" / f"{student_file(k)}.jsonl") for k in [*MAIN, *UNTUNED, *HUMAN]}
    for t in TEACHERS:
        models[("teacher", t)] = {}
    for r in sorted(read_jsonl(run_dir / "teachers" / "main_test.jsonl"), key=lambda r: r["sample_idx"]):
        if r.get("variant", "baseline") == "baseline" and r["teacher"] in TEACHERS and is_answer(r["text"]):
            models[("teacher", r["teacher"])].setdefault(r["prompt_id"], []).append((r["sample_idx"], r["text"]))
    prompts = {r["prompt_id"]: r["prompt"] for r in read_jsonl(run_dir / "prompts" / "main_test.jsonl")}

    parts, selections = [], 0
    for pid in sorted(prompts):
        if any(len(m.get(pid, [])) < minimum for m in models.values()):
            continue
        texts, _ = cut({k: [clean(t) for _, t in m[pid]] for k, m in models.items()}, floor)
        sets = [(k, stems(t)) for k, v in texts.items() for t in v]
        own_words = stems(prompts[pid])
        names = sorted(set().union(*(s for _, s in sets)) - masked - own_words)
        at = {w: i for i, w in enumerate(names)}
        uses = np.zeros((len(sets), len(names)), dtype=np.int32)
        for i, (_, s) in enumerate(sets):
            uses[i, [at[w] for w in s if w in at]] = 1
        labels = [k[:2] for k, _ in sets]

        def total(*groups):
            rows = [i for i, g in enumerate(labels) if g in groups]
            return uses[rows].sum(0), len(rows)

        def share(*groups):
            hits, n = total(*groups)
            return hits / n

        own = {(b, t): share((b, t)) for b in BASES for t in TEACHERS}
        other = {(b, t): share(*((b, o) for o in TEACHERS if o != t)) for b in BASES for t in TEACHERS}
        row = np.zeros(7)
        for h, t in itertools.product(BASES, TEACHERS):
            chosen = np.all([own[(b, t)] - other[(b, t)] >= settings["select_min"] - 1e-12 for b in BASES if b != h], axis=0)
            seen = total((h, "untuned"), (h, "human"))[0] > 0
            gain = own[(h, t)] - other[(h, t)]
            row += [chosen.sum(), own[(h, t)][chosen].sum(), other[(h, t)][chosen].sum(), share((h, "untuned"))[chosen].sum(),
                    share((h, "human"))[chosen].sum(), share(("teacher", t))[chosen].sum(), gain[chosen & ~seen].sum()]
        parts.append(row)
        selections += int(row[0])

    def statistic(s):
        n, own_sum, other_sum, untuned, human, teacher, unseen = s
        gain = own_sum - other_sum
        return np.array([own_sum / n, other_sum / n, untuned / n, human / n, teacher / n, gain / n,
                         (untuned - other_sum) / gain, (human - other_sum) / gain, unseen / gain])

    names = ["own", "other", "untuned", "human", "teacher answers", "preference", "position untuned", "position human", "unseen share"]
    estimate, low, high = intervals(np.array(parts), statistic)
    return {"prompts": len(parts), "selections": selections, **{f"{n} | all": v for n, v in zip(names, zip(estimate, low, high))}}


# ---------------------------------------------------------------- embeddings

def paired_answers(run_dir: Path, settings: dict) -> tuple[dict, list[str]]:
    """{model: {prompt: [(answer, rewrite)]}} from the first usable answers, and the prompts of all models."""
    rewrites = {}
    for name in ("main_students", "extra_students"):
        for r in read_jsonl(run_dir / "style_norm" / f"{name}.jsonl"):
            if r["finish_reason"] != "length" and is_answer(r["text"]):
                rewrites[(r["student"], r["prompt_id"], r["sample_idx"])] = r["text"]
    pairs = {}
    for key in [*MAIN, *UNTUNED, *HUMAN]:
        path = student_file(key)
        found = {pid: [(t, rewrites[(path.split("/")[1], pid, i)]) for i, t in v[: settings["samples_per_cell"]] if (path.split("/")[1], pid, i) in rewrites]
                 for pid, v in answers_of(run_dir / "students" / f"{path}.jsonl").items()}
        pairs[key] = {pid: v for pid, v in found.items() if len(v) >= settings["min_pairs"]}
    return pairs, sorted(set.intersection(*(set(v) for v in pairs.values())))


def effect(first: dict, second: dict) -> float:
    """S of one base pair, averaged over the teacher pairs, from the energy distance between every student in
    `first` and every student in `second`: {(teacher, seed): answers} on each base."""
    def spread(x):
        return cdist(x, x).sum() / (len(x) * (len(x) - 1))

    inside = [{k: spread(v) for k, v in side.items()} for side in (first, second)]
    between = {(t, u): np.mean([2 * cdist(x, y).mean() - inside[0][k] - inside[1][q] for k, x in first.items() if k[0] == t for q, y in second.items() if q[0] == u])
               for t in TEACHERS for u in TEACHERS}
    return float(np.mean([(between[(a, b)] + between[(b, a)] - between[(a, a)] - between[(b, b)]) / 2 for a, b in itertools.combinations(TEACHERS, 2)]))


def check_embeddings(run_dir: Path, cfg: dict, stage: int, sample: int) -> dict:
    """S and the replaced S of the untuned, human-data and three-teacher pools on every sample-th prompt."""
    settings, embedder = cfg["main_style_norm"], cfg["main_teach_or_select"]["embedder"]
    version = ("written", "rewritten")[stage]
    pairs, prompts = paired_answers(run_dir, settings)
    texts = {}
    for pid in prompts:
        groups = {(name, *k): [clean(p[s]) for p in pairs[k][pid]] for s, name in enumerate(("written", "rewritten")) for k in pairs}
        texts |= {"|".join(map(str, (pid, *k))): v for k, v in cut(groups, settings["min_words"])[0].items()}
    stem = run_dir / "cache" / f"teach_or_select__{embedder.replace('/', '-')}"
    cached = json.loads(stem.with_suffix(".json").read_text())
    rows = cached["index"]
    in_order = "\n".join(t for key in sorted(rows, key=lambda key: rows[key][0]) for t in texts[key])
    if rows.keys() != texts.keys() or cached["texts_sha256"] != hashlib.sha256(in_order.encode()).hexdigest():
        raise SystemExit("The texts rebuilt here are not the ones whose embeddings are cached.")
    matrix = np.load(stem.with_suffix(".npy"), mmap_mode="r")

    parts = []
    for pid in prompts[::sample]:
        block = {k: np.asarray(matrix[rows["|".join(map(str, (pid, version, *k)))]], dtype=np.float64) for k in pairs}
        row = np.zeros(4)
        for h in BASES:
            n = min(len(v) for k, v in block.items() if k[0] == h)
            own = {(t, s): block[(h, t, s)] for t in TEACHERS for s in SEEDS}
            pools = [(1, 1.0, SEEDS, block[(h, "untuned", 0)][:n])] + [(2, 0.5, SEEDS, block[(h, "human", s)][:n]) for s in (0, 1)]
            for k in SEEDS:
                turn = TEACHERS[k:] + TEACHERS[:k]
                pools.append((3, 1 / 3, [s for s in SEEDS if s != k], np.stack([block[(h, turn[i % 3], k)][i // 3] for i in range(n)])))
            replaced = [(i, w, {(t, s): pool[cdist(own[(t, s)], pool).argmin(1)] for t in TEACHERS for s in seeds}) for i, w, seeds, pool in pools]
            for y in BASES:
                if y == h:
                    continue
                away = {(t, s): block[(y, t, s)] for t in TEACHERS for s in SEEDS}
                row[0] += effect(own, away)
                for i, w, answers in replaced:
                    row[i] += w * effect(answers, away)
        parts.append(row / 6)
    names = ["S", "kept untuned", "kept human", "kept teachers", "reach untuned", "reach human"]
    estimate, low, high = intervals(np.array(parts), lambda s: np.array([s[0] / len(parts), *(s[1:] / s[0]), s[1] / s[3], s[2] / s[3]]))
    return {"prompts": len(prompts), "checked prompts": len(parts), **{f"{version} {n} | all": v for n, v in zip(names, zip(estimate, low, high))}}


def check_markers(run_dir: Path, cfg: dict) -> dict:
    out = {}
    for name, marker in cfg["main_teach_or_select"]["markers"].items():
        start = marker["pattern"].startswith("\\b")
        word = marker["pattern"].replace("\\b", "")
        for ref, keys in (("untuned", UNTUNED), ("human", HUMAN)):
            texts = [t for k in keys for _, t in answers_of(run_dir / "students" / f"{student_file(k)}.jsonl").get(marker["prompt_id"], [])]
            hits = sum(any(w.startswith(word) if start else word in w for w in re.findall(r"\w+", t.lower())) for t in texts)
            out[(name, ref)] = (hits / len(texts), len(texts))
    return out


def compare(found: dict, reported: dict, exact: bool = True) -> list[str]:
    """Print both values of every quantity; return the ones that disagree."""
    wrong = []
    for name, value in found.items():
        if isinstance(value, tuple):
            r = reported[name]
            gaps = [abs(value[0] - r["estimate"]), max(abs(value[1] - r["ci_low"]), abs(value[2] - r["ci_high"]))]
            ok = not exact or (gaps[0] <= ESTIMATE_TOL and gaps[1] <= INTERVAL_TOL)
            print(f"{name:32s} here {value[0]:+.5f} [{value[1]:+.4f}, {value[2]:+.4f}]  reported {r['estimate']:+.5f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]{'' if ok else '  DIFFERS'}")
        elif name in reported:
            ok = value == reported[name]
            print(f"{name:32s} here {value}  reported {reported[name]}{'' if ok else '  DIFFERS'}")
        else:
            ok = True
            print(f"{name:32s} here {value}")
        if not ok:
            wrong.append(name)
    return wrong


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_args(parser)
    parser.add_argument("part", nargs="?", choices=("words", "written", "rewritten"), help="Check one part only (default: all)")
    parser.add_argument("--every", type=int, default=1, help="Embeddings on every n-th prompt; estimates then differ from the reported ones")
    args = parser.parse_args()
    run_dir, cfg = Path(args.run_dir), load_yaml(args.config)
    reported = read_json(run_dir / "results" / "main" / "teach_or_select" / "teach_or_select.json")
    wrong = []
    if args.part in (None, "words"):
        wrong += compare(check_words(run_dir, cfg), reported["words"])
        for (name, ref), (share, n) in check_markers(run_dir, cfg).items():
            r = reported["markers"][name][ref]
            ok = n == r["n"] and abs(share - r["share"]) < ESTIMATE_TOL
            print(f"{name + ' ' + ref:32s} here {share:.4f} of {n}  reported {r['share']:.4f} of {r['n']}{'' if ok else '  DIFFERS'}")
            wrong += [] if ok else [name]
    for stage, version in enumerate(("written", "rewritten")):
        if args.part in (None, version):
            wrong += compare(check_embeddings(run_dir, cfg, stage, args.every), reported["embeddings"], exact=args.every == 1)
    if wrong:
        raise SystemExit(f"{len(wrong)} values differ: {wrong}")
    print("every value agrees")


if __name__ == "__main__":
    main()
