"""How many requests does it take to see which two models share a teacher?

Four students, two bases x and y and two teachers a and b, answer the same requests once each. A request
gives the contrast

    c = cos(xa, ya) + cos(xb, yb) - cos(xa, yb) - cos(xb, ya),

and the sign of its sum over k requests matches the models across the bases. The exact mean and variance
of c over a random prompt and random answers give the accuracy Phi(sqrt(k) mu / sigma) of one
configuration (base pair, teacher pair, one seed per base); a simulation checks the normal formula from
sim_min_k requests on. For one request, where c is skewed, the accuracy is also counted exactly (added after
the lock; it changes no locked quantity and not the reading). The answers are those of the H2 analysis, as written and rewritten. The settings and the reading are in the
locked `main_model_matching` config section.

Usage: python3 -m sameteacher.analysis.model_matching
Result: runs/results/main/model_matching/model_matching.json
"""
import argparse
import itertools

import numpy as np
from scipy.special import ndtr

from sameteacher.analysis.attribution_probe import build_texts
from sameteacher.analysis.main_shared_teacher import joined
from sameteacher.analysis.teacher_match import embed_cached
from sameteacher.core.config import add_common_args, load_yaml, write_json
from sameteacher.core.lock import verify_lock
from sameteacher.core.paths import MAIN, results_dir
from sameteacher.eval.embed import rows_dense
from sameteacher.eval.stats import percentile_interval
from sameteacher.style_norm import main_retention as h2
from sameteacher.style_norm.pilot_retention import STAGES

SECTION = "main_model_matching"


def configurations(bases, teachers, seeds) -> list[tuple]:
    """((x, y), (a, b), (seed on x, seed on y)) for every set of four students."""
    return list(itertools.product(itertools.combinations(bases, 2), itertools.combinations(teachers, 2), itertools.product(seeds, seeds)))


def contrasts(xa, xb, ya, yb) -> np.ndarray:
    """c for every choice of one answer per student, indexed by the rows of xa, xb, ya and yb."""
    aa, bb, ab, ba = xa @ ya.T, xb @ yb.T, xa @ yb.T, xb @ ya.T
    return aa[:, None, :, None] + bb[None, :, None, :] - ab[:, None, None, :] - ba[None, :, :, None]


def table_of(matrix, index, prompts, config, stage) -> list[np.ndarray]:
    """The contrasts of one configuration on every prompt, flattened."""
    (x, y), (a, b), (sx, sy) = config
    cells = ((x, a, sx), (x, b, sx), (y, a, sy), (y, b, sy))
    return [contrasts(*(np.asarray(rows_dense(matrix, index[(pid, (stage, *c))]), dtype=np.float64) for c in cells)).ravel() for pid in prompts]


def moments(table) -> tuple[np.ndarray, np.ndarray]:
    """Mean of c and of c squared on every prompt of one configuration."""
    return np.array([c.mean() for c in table]), np.array([np.square(c).mean() for c in table])


def one_request(table) -> np.ndarray:
    """Share of right matches over every choice of answers on every prompt; c of exactly 0 counts as half."""
    return np.array([((np.sign(c) + 1) / 2).mean() for c in table])


def signal(first, second, rows=None) -> tuple[np.ndarray, np.ndarray]:
    """mu and sigma of c per configuration, from prompts x configurations moments over the prompts in `rows`."""
    m, s = (first, second) if rows is None else (first[rows], second[rows])
    mu = m.mean(axis=0)
    return mu, np.sqrt(np.maximum(s.mean(axis=0) - mu**2, 1e-12))


def accuracy(mu, sigma, k) -> float:
    return float(ndtr(np.sqrt(k) * mu / sigma).mean())


def requests_needed(mu, sigma, target: float, k_max: int) -> int:
    """The smallest k in 1..k_max whose accuracy reaches the target, or k_max."""
    values = ndtr(np.sqrt(np.arange(1, k_max + 1))[:, None] * (mu / sigma)[None, :]).mean(axis=1)
    reached = np.flatnonzero(values >= target)
    return int(reached[0]) + 1 if len(reached) else k_max


def groups_of(configs) -> dict[str, list[int]]:
    out = {"pooled": list(range(len(configs)))}
    for i, (bases, teachers, _) in enumerate(configs):
        out.setdefault(f"teacher {joined(teachers)}", []).append(i)
        out.setdefault(f"base {joined(bases)}", []).append(i)
    return out


def derive(mu, sigma, groups, section) -> dict:
    head = section["headline_k"]
    out = {f"pooled accuracy k={k}": accuracy(mu, sigma, k) for k in section["k_grid"]}
    out |= {"mean mu": float(mu.mean()), "mean sigma": float(sigma.mean())}
    out["lowest configuration accuracy"] = float(ndtr(np.sqrt(head) * mu / sigma).min())
    for name, ids in groups.items():
        out[f"{name} requests needed"] = requests_needed(mu[ids], sigma[ids], section["target"], section["k_max"])
        if name != "pooled":
            out[f"{name} accuracy k={head}"] = accuracy(mu[ids], sigma[ids], head)
    return out


def simulate(table, k_grid, trials: int, rng) -> np.ndarray:
    """Accuracy of simulated matchings of one configuration; a sum of exactly 0 counts as half right."""
    sizes = np.array([len(c) for c in table])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    prompt = rng.integers(0, len(sizes), (trials, max(k_grid)))
    answer = (rng.random(prompt.shape) * sizes[prompt]).astype(np.int64)
    total = np.cumsum(np.concatenate(table)[starts[prompt] + answer], axis=1)
    return np.array([((np.sign(total[:, k - 1]) + 1) / 2).mean() for k in k_grid])


def reading(row: dict, at: float) -> str:
    if row["ci_low"] >= at:
        return "ACCUMULATES"
    return "WEAK" if row["ci_high"] < at else "UNCLEAR"


def analyze(matrix, index, prompts, configs, section) -> dict:
    groups = groups_of(configs)
    draws = np.random.default_rng(section["bootstrap_seed"])
    samples = [draws.integers(0, len(prompts), len(prompts)) for _ in range(section["bootstrap"])]
    checked = [k for k in section["k_grid"] if k >= section["sim_min_k"]]
    out = {}
    for stage in STAGES:
        rng, first, second, single, simulated = np.random.default_rng(section["sim_seed"]), [], [], [], []
        for config in configs:
            table = table_of(matrix, index, prompts, config, stage)
            m, s = moments(table)
            first.append(m)
            second.append(s)
            single.append(one_request(table))
            simulated.append(simulate(table, checked, section["sim_trials"], rng))
        first, second = np.array(first).T, np.array(second).T
        estimate = derive(*signal(first, second), groups, section)
        sampled = [derive(*signal(first, second, rows), groups, section) for rows in samples]
        result = {}
        for name, value in estimate.items():
            low, high = percentile_interval([s[name] for s in sampled], section["ci_level"])
            result[name] = {"estimate": value, "ci_low": low, "ci_high": high}
        single = np.mean(single, axis=0)  # per prompt, over configurations
        low, high = percentile_interval([single[rows].mean() for rows in samples], section["ci_level"])
        result["pooled exact accuracy k=1"] = {"estimate": float(single.mean()), "ci_low": low, "ci_high": high}
        simulated = dict(zip(checked, np.mean(simulated, axis=0).tolist()))
        gaps = {k: simulated[k] - estimate[f"pooled accuracy k={k}"] for k in checked}
        result["simulated pooled accuracy"] = {str(k): v for k, v in simulated.items()}
        result["largest simulation gap"] = max(gaps.values(), key=abs)
        result["formula holds"] = all(abs(g) <= section["sim_tolerance"] for g in gaps.values())
        out[stage] = result
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    for name in ("main_grid", h2.SECTION, SECTION):
        verify_lock(cfg, args.run_dir, name)
    section = cfg[SECTION]
    bases, teachers, seeds, _ = h2.grid(cfg["main_grid"])
    configs = configurations(bases, teachers, seeds)
    texts, index, prompts, _ = build_texts(args.run_dir, cfg)
    matrix = embed_cached(args.run_dir, texts, index, section["embedder"], name="main_h2",
                          note="Rows are the main_style_norm texts (first usable answers and their rewrites), cut to one word budget per prompt. Keys: prompt|stage|base|teacher|seed.")
    stages = analyze(matrix, index, prompts, configs, section)
    head = f"pooled accuracy k={section['headline_k']}"
    result = {"state": reading(stages[STAGES[1]][head], section["accumulates_at"]), "prompts": len(prompts),
              "configurations": len(configs), "chance": 0.5, "headline_k": section["headline_k"], "target": section["target"], **stages}
    path = results_dir(args.run_dir, MAIN, "model_matching") / "model_matching.json"
    write_json(path, result)
    print(f"state {result['state']}; {len(configs)} configurations on {len(prompts)} prompts")
    for stage in STAGES:
        for name, v in stages[stage].items():
            if isinstance(v, dict) and "ci_low" in v:
                print(f"{stage:11s} {name:44s} {v['estimate']:9.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}]")
        print(f"{stage:11s} simulated {stages[stage]['simulated pooled accuracy']} gap {stages[stage]['largest simulation gap']:+.4f} formula holds {stages[stage]['formula holds']}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
