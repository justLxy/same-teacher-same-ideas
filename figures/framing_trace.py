"""Framing trace: do Table 2's framings survive the neutral rewrite, and in H3 do they follow the content teacher
or the rewriting teacher? Counts the markers of figures/qual_markers.py on teachers, main-grid students and H3
students, as written and after the main_style_norm rewrite, as locked in main_framing_trace (configs/experiment.yaml).
Writes runs/results/main/qualitative/framing_trace.json.

  python3 -m figures.framing_trace
"""
import argparse
import itertools
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from figures.qual_markers import MARKERS, PROMPTS
from sameteacher.core.config import add_common_args, load_yaml, read_json, read_jsonl, stable_seed, write_json
from sameteacher.core.lock import verify_lock
from sameteacher.core.text import is_answer
from sameteacher.eval.stats import percentile_interval

SECTION = "main_framing_trace"
WRITTEN, REWRITTEN, PAIRED = "written", "rewritten", "written_paired"
FRAMING = [m for m, (_, _, kind) in MARKERS.items() if kind == "framing"]
FACT = [m for m, (_, _, kind) in MARKERS.items() if kind == "fact"]
MOVED, STAYED, REVERSED = "MOVED", "STAYED", "REVERSED"
HOLDS, PARTIAL, FAILS = "HOLDS", "PARTIAL", "FAILS"
H3_SELF = ("h3 deepseek_in_deepseek", "h3 gemma_in_gemma")   # position 0 and 1
COMPARISONS = {  # name: (group expected higher, group expected lower)
    "P2a": ("h3 deepseek_in_gemma", "h3 deepseek_in_deepseek"),
    "P2b": ("h3 gemma_in_gemma", "h3 gemma_in_deepseek"),
}


# ---------- statistics ----------

def hits_of(texts, marker: str) -> np.ndarray:
    rx = re.compile(MARKERS[marker][1], re.IGNORECASE)
    return np.array([bool(rx.search(t)) for t in texts], dtype=float)


def share_draws(hits: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap draws of the share, resampling answers."""
    hits = np.asarray(hits, dtype=float)
    if len(hits) == 0:
        return np.full(n_boot, np.nan)
    rng = np.random.default_rng(seed)
    return hits[rng.integers(0, len(hits), (n_boot, len(hits)))].mean(axis=1)


def summarize(point: float, draws: np.ndarray, level: float, **extra) -> dict:
    low, high = percentile_interval(draws, level) if np.isfinite(draws).any() else (float("nan"), float("nan"))
    return {"value": float(point), "low": low, "high": high, **extra}


def reading(low: float, high: float) -> str:
    if low > 0:
        return MOVED
    if high < 0:
        return REVERSED
    return STAYED


def prediction_2_state(readings: list[str]) -> str:
    moved = sum(r == MOVED for r in readings)
    return HOLDS if moved == len(readings) else FAILS if moved == 0 else PARTIAL


def retention_draws(written: np.ndarray, rewritten: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Draws of share rewritten / share written, resampling the paired answers jointly."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(written), (n_boot, len(written)))
    w, r = written[idx].mean(axis=1), rewritten[idx].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(w > 0, r / w, np.nan)


def position(value, low_ref, high_ref):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(high_ref != low_ref, (value - low_ref) / (high_ref - low_ref), np.nan)


# ---------- answers ----------

def h3_group(student: str) -> str:
    return f"h3 {student.split('__')[1]}"


def load_answers(run_dir: Path, cfg: dict):
    """texts[version][group][prompt name] -> list of texts; pairs[group][prompt] -> (written, rewritten) texts;
    records[group][prompt] -> written rows (for excerpts)."""
    wanted = {pid: name for name, pid in PROMPTS.items()}
    texts = {v: defaultdict(lambda: defaultdict(list)) for v in (WRITTEN, REWRITTEN, PAIRED)}
    pairs = defaultdict(lambda: defaultdict(list))
    records = defaultdict(lambda: defaultdict(list))
    source = {}                                  # key -> (groups, written text)

    for r in read_jsonl(run_dir / "teachers" / "main_test.jsonl"):
        if r["prompt_id"] in wanted and r.get("variant", "baseline") == "baseline" and is_answer(r["text"]):
            texts[WRITTEN][f"teacher {r['teacher']}"][wanted[r["prompt_id"]]].append(r["text"])

    main, h3 = cfg["main_grid"], cfg["h3_cross_style"]
    students = {}                                # name -> (stage, groups)
    for base, teacher, seed in itertools.product(main["bases"], main["teachers"], main["seeds"]):
        students[f"{base}__{teacher}__s{seed}"] = ("main", [f"main {teacher}", f"main {base} {teacher}"])
    for base, a, s, seed in itertools.product(h3["bases"], h3["teachers"], h3["teachers"], h3["seeds"]):
        name = f"{base}__{a}_in_{s}__s{seed}"
        students[name] = ("h3", [h3_group(name)])

    for name, (stage, groups) in students.items():
        path = run_dir / "students" / stage / f"{name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        for r in read_jsonl(path):
            if r["prompt_id"] not in wanted or not is_answer(r["text"]):
                continue
            prompt = wanted[r["prompt_id"]]
            key = f"{name}|{r['prompt_id']}|{r['sample_idx']}"
            source[key] = (groups, r["text"])
            for g in groups:
                texts[WRITTEN][g][prompt].append(r["text"])
            if stage == "h3":
                records[groups[0]][prompt].append({"key": key, "text": r["text"]})

    for file in ("main_students.jsonl", "h3_students.jsonl"):
        for r in read_jsonl(run_dir / "style_norm" / file):
            key = r.get("key") or f"{r['student']}|{r['prompt_id']}|{r['sample_idx']}"
            if r["prompt_id"] not in wanted or key not in source or not is_answer(r["text"]):
                continue
            prompt = wanted[r["prompt_id"]]
            groups, written = source[key]
            for g in groups:
                texts[REWRITTEN][g][prompt].append(r["text"])
                texts[PAIRED][g][prompt].append(written)
                pairs[g][prompt].append((written, r["text"]))
    return texts, pairs, records


# ---------- analysis ----------

def analyze(texts, pairs, records, sec: dict, main_cfg: dict, table2: dict | None) -> dict:
    n_boot, level, seed0 = sec["bootstrap"], sec["ci_level"], sec["bootstrap_seed"]
    shares, draws = {}, {}
    for version, groups in texts.items():
        shares[version] = {}
        for g in sorted(groups):
            shares[version][g] = {}
            for m, (prompt, _, _) in MARKERS.items():
                hits = hits_of(groups[g][prompt], m)
                d = share_draws(hits, n_boot, stable_seed(seed0, version, g, m))
                draws[(version, g, m)] = d
                shares[version][g][m] = summarize(hits.mean() if len(hits) else np.nan, d, level,
                                                  n=len(hits), count=int(hits.sum()))

    def diff(version, hi, lo, m):
        point = shares[version][hi][m]["value"] - shares[version][lo][m]["value"]
        return summarize(point, draws[(version, hi, m)] - draws[(version, lo, m)], level)

    # Prediction 1: main, rewritten
    p1 = {}
    for m in FRAMING:
        out = diff(REWRITTEN, "main gemma", "main deepseek", m)
        out["held"] = bool(out["low"] > sec["far_min"])
        p1[m] = out
    for version in (WRITTEN, PAIRED):            # reported: the same gap before the rewrite
        for m in FRAMING:
            p1[m][f"{version}_gap"] = diff(version, "main gemma", "main deepseek", m)
    prediction_1 = {"markers": p1, "far_min": sec["far_min"],
                    "state": HOLDS if all(v["held"] for v in p1.values()) else FAILS}

    # Prediction 2: H3, written (state) and rewritten (reported)
    prediction_2 = {}
    for version in (WRITTEN, REWRITTEN):
        comps, readings = {}, []
        for m in FRAMING:
            comps[m] = {}
            for name, (hi, lo) in COMPARISONS.items():
                out = diff(version, hi, lo, m)
                out["reading"] = reading(out["low"], out["high"])
                readings.append(out["reading"])
                comps[m][name] = out
        prediction_2[version] = {"comparisons": comps, "state": prediction_2_state(readings)}
    prediction_2["state"] = prediction_2[WRITTEN]["state"]

    # Control: fact markers near zero in every H3 group
    h3_groups = sorted(g for g in texts[WRITTEN] if g.startswith("h3 "))
    control = {"near_zero_max": sec["near_zero_max"], "shares": {}}
    for version in (WRITTEN, REWRITTEN):
        control["shares"][version] = {g: {m: shares[version][g][m]["value"] for m in FACT} for g in h3_groups}
    control["holds"] = all(v <= sec["near_zero_max"] for g in h3_groups for v in control["shares"][WRITTEN][g].values())

    # Retention of Gemma's framings through the rewrite (main gemma; deepseek and H3 also reported)
    retention = {}
    for g in ["main gemma", "main deepseek", *h3_groups]:
        retention[g] = {}
        for m in FRAMING:
            prompt = MARKERS[m][0]
            w = hits_of([p[0] for p in pairs[g][prompt]], m)
            r = hits_of([p[1] for p in pairs[g][prompt]], m)
            point = r.mean() / w.mean() if w.sum() else float("nan")
            d = retention_draws(w, r, n_boot, stable_seed(seed0, "retention", g, m))
            retention[g][m] = summarize(point, d, level, written=float(w.mean()), rewritten=float(r.mean()), n=len(w))
    retention_reading = {"most_low": main_cfg.get("most_low"),
                         "gemma_keeps_most": {m: bool(retention["main gemma"][m]["low"] >= main_cfg.get("most_low", 0.5))
                                              for m in FRAMING}}

    # Position of each H3 group between the two self-rewrite groups
    positions = {}
    for version in (WRITTEN, REWRITTEN):
        positions[version] = {}
        for g in h3_groups:
            positions[version][g] = {}
            for m in FRAMING:
                lo, hi = (shares[version][s][m]["value"] for s in H3_SELF)
                point = position(shares[version][g][m]["value"], lo, hi)
                d = position(draws[(version, g, m)], draws[(version, H3_SELF[0], m)], draws[(version, H3_SELF[1], m)])
                positions[version][g][m] = summarize(float(point), d, level)

    # Excerpts: dog-island answers per H3 group, drawn for reading
    excerpts = {}
    for g in h3_groups:
        rows = sorted(records[g]["dog island"], key=lambda r: r["key"])
        rng = np.random.default_rng(stable_seed(sec["excerpt_seed"], g))
        pick = rng.choice(len(rows), size=min(sec["excerpts_per_group"], len(rows)), replace=False)
        excerpts[g] = [{**rows[i], "markers": [m for m in MARKERS if MARKERS[m][0] == "dog island"
                                                and hits_of([rows[i]["text"]], m)[0]]} for i in sorted(pick)]

    # Table 2 must be reproduced by the written teacher and per-base main cells
    table2_match = None
    if table2 is not None:
        table2_match = all(abs(shares[WRITTEN][g if g.startswith("teacher") else f"main {g}"][m]["value"] - v) < 1e-9
                           for m, row in table2.items() for g, v in row["shares"].items())

    return {"shares": shares, "table2_match": table2_match, "prediction_1": prediction_1,
            "prediction_2": prediction_2, "control": control, "retention": retention,
            "retention_reading": retention_reading, "position": positions, "excerpts": excerpts}


def print_table(out: dict) -> None:
    rows = ["teacher deepseek", "teacher gemma", "teacher glm", "main deepseek", "main gemma", "main glm",
            "h3 deepseek_in_deepseek", "h3 deepseek_in_gemma", "h3 gemma_in_deepseek", "h3 gemma_in_gemma"]
    short = {m: MARKERS[m][1].replace("\\b", "") for m in MARKERS}
    for version in (WRITTEN, REWRITTEN):
        print(f"\n{version}:" + "".join(f"{short[m]:>24s}" for m in MARKERS))
        for g in rows:
            if g not in out["shares"][version]:
                continue
            cells = out["shares"][version][g]
            print(f"  {g:26s}" + "".join(f"  {c['value']:.2f} [{c['low']:.2f},{c['high']:.2f}] n={c['n']:<4d}"
                                         for c in cells.values()))
    print(f"\nTable 2 reproduced: {out['table2_match']}")
    print(f"Prediction 1: {out['prediction_1']['state']}   Prediction 2: {out['prediction_2']['state']} "
          f"(rewritten: {out['prediction_2'][REWRITTEN]['state']})   Fact control holds: {out['control']['holds']}")


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    cfg = load_yaml(args.config)
    for name in ("main_grid", "h3_cross_style", "main_style_norm", SECTION):
        verify_lock(cfg, run_dir, name)
    texts, pairs, records = load_answers(run_dir, cfg)
    markers_path = run_dir / "results" / "main" / "qualitative" / "markers.json"
    table2 = read_json(markers_path)["markers"] if markers_path.exists() else None
    out = analyze(texts, pairs, records, cfg[SECTION], cfg["main_style_norm"], table2)
    out = {"note": __doc__.strip().splitlines()[0], "section": cfg[SECTION], **out}
    path = run_dir / "results" / "main" / "qualitative" / "framing_trace.json"
    write_json(path, out)
    print_table(out)
    return path


if __name__ == "__main__":
    print(main())
