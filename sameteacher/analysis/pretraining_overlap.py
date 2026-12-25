"""Do the test prompts occur in the pretraining data of a base model, and do the results depend on it?

Infinity-Chat takes its prompts from WildChat conversations. The base Olmo 3 was midtrained on an extended version
of Tulu 3 SFT, which contains WildChat conversations too, and the files of this mix are public.

  count    looks up every test prompt in the documents of these files. A prompt occurs in a document when its
           words appear there in the same order (verbatim), or when the document opens with nearly the same words.
           The totals are over the prompts of H1.
  compare  measures S and the carryover (H1) and R (H2) on the prompts that occur in no document (absent), on the
           other prompts (present), and the difference between the two. Answers, word budgets and embeddings are
           those of H1 and H2.

The files, the matching rule and the bootstrap are in the locked `main_pretraining_overlap` config section.

Usage: python3 -m sameteacher.analysis.pretraining_overlap count --data-dir <folder with the .jsonl.zst files>
       python3 -m sameteacher.analysis.pretraining_overlap compare
Results: runs/results/main/pretraining_overlap/{matches,compare}.json
"""
import argparse
import io
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow

from sameteacher.analysis import cut_robustness as cut
from sameteacher.analysis import main_shared_teacher as h1
from sameteacher.core.config import add_common_args, load_yaml, read_json, read_jsonl, write_json
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, prompts_path, results_dir
from sameteacher.eval.stats import bootstrap_means
from sameteacher.style_norm import main_retention as h2
from sameteacher.style_norm.pilot_retention import STAGES

SECTION = "main_pretraining_overlap"
ALL, ABSENT, PRESENT, DIFFERENCE = "all", "absent", "present", "absent - present"


# ---------------------------------------------------------------- count

def words_of(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b)


class Lookup:
    """The test prompts, indexed by word so that a document is compared with few of them."""

    def __init__(self, prompts: dict[str, str], floor: float):
        self.floor = floor
        self.words = {pid: words_of(text) for pid, text in prompts.items()}
        self.longest = max(map(len, self.words.values()))
        self.anchor, self.holders = defaultdict(list), defaultdict(list)
        for pid, words in self.words.items():
            self.anchor[max(words, key=len)].append(pid)
            for w in set(words):
                self.holders[w].append(pid)

    def verbatim(self, words: list[str]) -> list[str]:
        """The prompts whose words appear in the document in the same order, without a gap."""
        candidates = [pid for w in self.anchor.keys() & set(words) for pid in self.anchor[w]]
        text = f" {' '.join(words)} " if candidates else ""
        return [pid for pid in candidates if f" {' '.join(self.words[pid])} " in text]

    def opening(self, words: list[str]) -> dict[str, float]:
        """{prompt: word-set Jaccard with the equally long opening of the document}, from `floor` up."""
        shared = Counter()
        for w in set(words[:self.longest]):
            shared.update(self.holders.get(w, ()))
        out = {}
        for pid, n in shared.items():
            own = set(self.words[pid])
            if n >= self.floor * len(own):
                value = jaccard(own, set(words[:len(self.words[pid])]))
                if value >= self.floor:
                    out[pid] = value
        return out


def documents(path):
    """The rows of one compressed file of JSON lines."""
    with pyarrow.input_stream(str(path), compression="zstd") as stream:
        for line in io.TextIOWrapper(stream, encoding="utf-8"):
            yield json.loads(line)


def scan(path, prompts: dict[str, str], floor: float) -> tuple[Counter, dict]:
    """Documents per source in one file, and per prompt its matches: verbatim documents by source, the closest
    opening, and the ids of the first verbatim and the closest document."""
    lookup, sources, found = Lookup(prompts, floor), Counter(), {}
    for row in documents(path):
        source, words = row["metadata"]["dataset"], words_of(row["text"])
        sources[source] += 1
        for pid in lookup.verbatim(words):
            entry = found.setdefault(pid, {"verbatim": Counter(), "opening": 0.0})
            entry["verbatim"][source] += 1
            entry.setdefault("verbatim_id", row["id"])
        for pid, value in lookup.opening(words).items():
            entry = found.setdefault(pid, {"verbatim": Counter(), "opening": 0.0})
            if value > entry["opening"]:
                entry["opening"], entry["opening_id"] = value, row["id"]
    return sources, found


def merge(parts) -> tuple[Counter, dict]:
    sources, found = Counter(), {}
    for file_sources, file_found in parts:
        sources.update(file_sources)
        for pid, new in file_found.items():
            entry = found.setdefault(pid, {"verbatim": Counter(), "opening": 0.0})
            entry["verbatim"].update(new["verbatim"])
            if "verbatim_id" in new:
                entry.setdefault("verbatim_id", new["verbatim_id"])
            if new["opening"] > entry["opening"]:
                entry["opening"], entry["opening_id"] = new["opening"], new["opening_id"]
    return sources, found


def count(run_dir, cfg, data_dir, workers: int) -> dict:
    section = cfg[SECTION]
    prompts = {r["prompt_id"]: r["prompt"] for r in read_jsonl(prompts_path(run_dir, cfg["main_grid"]["test_split"]))}
    h1_prompts = read_json(results_dir(run_dir, MAIN, "shared_teacher") / "h1.json")["per_prompt"].keys()
    files = sorted(Path(data_dir).glob("*.jsonl.zst"))
    if len(files) != section["files"]:
        raise SystemExit(f"{len(files)} files in {data_dir}, but {SECTION} names {section['files']}.")
    floor = min(section["near"], section["loose"])
    with ProcessPoolExecutor(workers) as pool:
        sources, found = merge(pool.map(scan, files, [prompts] * len(files), [floor] * len(files)))
    rows = {pid: found.get(pid, {"verbatim": {}, "opening": 0.0}) for pid in sorted(prompts)}
    verbatim = {pid for pid in h1_prompts if rows[pid]["verbatim"]}
    near = {pid for pid in h1_prompts if rows[pid]["opening"] >= section["near"]} - verbatim
    loose = {pid for pid in h1_prompts if rows[pid]["opening"] >= section["loose"]} - verbatim - near
    return {"dataset": section["dataset"], "revision": section["revision"], "files": len(files), "documents": sum(sources.values()),
            "documents_by_source": dict(sources.most_common()), "prompts": len(h1_prompts),
            "verbatim": len(verbatim), "near": len(near), "loose": len(loose), "per_prompt": rows}


# ---------------------------------------------------------------- compare

def h1_columns(run_dir, cfg) -> tuple[list[str], dict]:
    """The per-prompt building blocks of S, T and N, from the texts and embeddings of H1."""
    main_cfg = cfg["main_grid"]
    bases, teachers, seeds, cells = h2.grid(main_cfg)
    texts, index, prompts, _ = h1.build_texts(run_dir, cfg)
    matrix = cut.embed(run_dir, texts, index, cfg[h1.SECTION]["embedder"], "pretraining_overlap_h1", reuse="main_h1")
    return prompts, h1.columns_for(h1.distance_tables(matrix, index, prompts, cells), prompts, bases, teachers, seeds, with_teachers=False)


def h2_columns(run_dir, cfg) -> tuple[list[str], dict]:
    """The same blocks for the answers as written and rewritten, from the texts and embeddings of H2."""
    bases, teachers, seeds, cells = h2.grid(cfg["main_grid"])
    groups, prompts = cut.h2_groups(run_dir, cfg)
    texts, index, _ = cut.cut_groups(groups, cfg[h2.SECTION]["min_words"], cut.FIRST_CUT)
    matrix = cut.embed(run_dir, texts, index, cfg[h2.SECTION]["embedder"], "pretraining_overlap_h2", reuse="main_h2")
    columns = defaultdict(list)
    for pid in prompts:
        for stage in STAGES:
            table = h1.prompt_table(matrix, index, pid, [(stage, cell) for cell in cells])

            def dist(first, second, table=table, stage=stage):
                return table[((stage, first), (stage, second))]

            for k, v in h1.student_columns(dist, bases, teachers, seeds).items():
                columns[f"{stage} {k}"].append(v)
    return prompts, {k: np.array(v) for k, v in columns.items()}


def by_group(columns: dict, present: np.ndarray, derive, section: dict) -> dict:
    """derive(column means) on all prompts, on each group and for their difference. Each group is resampled on
    its own, so that the difference keeps both group sizes. A group below min_prompts is only counted."""
    masks = {ALL: np.ones(len(present), dtype=bool), ABSENT: ~present, PRESENT: present}
    out, points, sampled = {}, {}, {}
    for offset, (name, mask) in enumerate(masks.items()):
        out[name] = {"prompts": int(mask.sum())}
        if mask.sum() < section["min_prompts"]:
            continue
        point, draws = bootstrap_means({k: v[mask] for k, v in columns.items()}, section["bootstrap"], section["bootstrap_seed"] + offset)
        points[name], sampled[name] = derive(point), [derive(d) for d in draws]
        out[name] |= cut.interval_summary(points[name], sampled[name], section["ci_level"])
    if not {ABSENT, PRESENT} <= points.keys():
        return out

    def difference(a, b):
        return {group: {k: a[group][k] - b[group][k] for k in a[group]} for group in a}

    out[DIFFERENCE] = cut.interval_summary(difference(points[ABSENT], points[PRESENT]),
                                           [difference(a, b) for a, b in zip(sampled[ABSENT], sampled[PRESENT])], section["ci_level"])
    return out


def occurs(row: dict, threshold: float) -> bool:
    return bool(row["verbatim"]) or row["opening"] >= threshold


def compare(run_dir, cfg) -> dict:
    section = cfg[SECTION]
    bases, teachers, _, _ = h2.grid(cfg["main_grid"])
    matches = read_json(results_dir(run_dir, MAIN, "pretraining_overlap") / "matches.json")["per_prompt"]
    parts = {"h1": (h1_columns(run_dir, cfg), lambda m: h1.quantities(m, bases, teachers)),
             "h2": (h2_columns(run_dir, cfg), lambda m: h2.retention(m, bases, teachers))}
    out = {"note": "main_pretraining_overlap: H1 and H2 on the test prompts that occur in no document of the data (absent) and on the others (present); no state"}
    for rule in ("near", "loose"):
        out[rule] = {part: by_group(columns, np.array([occurs(matches[p], section[rule]) for p in prompts]), derive, section)
                     for part, ((prompts, columns), derive) in parts.items()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("step", choices=["count", "compare"])
    parser.add_argument("--data-dir", help="count: folder with the files named in the config section")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h1.SECTION, h2.SECTION, SECTION):
        verify_lock(cfg, args.run_dir, name)
    out_dir = results_dir(args.run_dir, MAIN, "pretraining_overlap")
    if args.step == "count":
        if not args.data_dir:
            parser.error("count needs --data-dir")
        result, path = count(args.run_dir, cfg, args.data_dir, args.workers), out_dir / "matches.json"
        write_json(path, result)
        print(f"{result['documents']} documents in {result['files']} files; of {result['prompts']} test prompts "
              f"{result['verbatim']} occur verbatim, {result['near']} more nearly, {result['loose']} more loosely")
    else:
        result, path = compare(args.run_dir, cfg), out_dir / "compare.json"
        write_json(path, result)
        for rule, (part, names) in ((r, p) for r in ("near", "loose") for p in (("h1", ("S", "carryover")), ("h2", ("R",)))):
            for group, values in result[rule][part].items():
                pooled = values.get("pooled", {})
                row = "  ".join(f"{n} {pooled[n]['estimate']:+.4f} [{pooled[n]['ci_low']:+.4f}, {pooled[n]['ci_high']:+.4f}]" for n in names if n in pooled)
                print(f"  {rule:5s} {part} {group:16s} {values.get('prompts', ''):>4}  {row or 'not measured'}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
