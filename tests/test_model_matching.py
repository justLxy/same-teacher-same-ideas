"""Matching models by their teacher over many requests: the contrast and its moments are exact, matching is
at chance without a shared effect, and it follows shared ideas but not a shared voice after rewriting."""
import itertools
import json

import numpy as np
import pytest

from sameteacher.analysis import model_matching as mm
from tests.test_main_retention import VOICES, prepare, write_students


def unit(rng, center, n):
    v = center + rng.normal(size=(n, len(center)))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_contrast_matches_the_definition():
    rng = np.random.default_rng(0)
    xa, xb, ya, yb = (unit(rng, np.zeros(5), n) for n in (2, 3, 4, 5))
    c = mm.contrasts(xa, xb, ya, yb)
    assert c.shape == (2, 3, 4, 5)
    for i, j, m, n in itertools.product(range(2), range(3), range(4), range(5)):
        assert c[i, j, m, n] == pytest.approx(xa[i] @ ya[m] + xb[j] @ yb[n] - xa[i] @ yb[n] - xb[j] @ ya[m])


def table(shift, n_prompts=40, seed=0):
    """One configuration: teacher a moves its students by +shift and b by -shift; bases differ too."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_prompts):
        topic, teacher, base = (rng.normal(size=16) for _ in range(3))
        cells = [unit(rng, topic + t * shift * teacher + b * base, 8) for b, t in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
        out.append(mm.contrasts(*cells).ravel())
    return out


def test_formula_agrees_with_simulation_and_needs_a_shared_effect():
    for shift in (0.0, 0.25):
        t = table(shift)
        mu, sigma = mm.signal(*(m[:, None] for m in mm.moments(t)))
        assert mu[0] == pytest.approx(np.mean([c.mean() for c in t]))
        for k, simulated in zip((10, 50, 200), mm.simulate(t, [10, 50, 200], 4000, np.random.default_rng(0))):
            assert simulated == pytest.approx(mm.accuracy(mu, sigma, k), abs=0.03)
    assert mm.accuracy(mu, sigma, 200) > 0.9


def test_one_request_is_counted_exactly():
    t = table(0.25)
    exact = mm.one_request(t)
    assert exact[0] == pytest.approx(np.mean([1.0 if c > 0 else 0.5 if c == 0 else 0.0 for c in t[0]]))
    assert mm.simulate(t, [1], 40000, np.random.default_rng(1))[0] == pytest.approx(exact.mean(), abs=0.01)
    assert mm.one_request([np.zeros(4)])[0] == 0.5


def test_requests_needed_is_the_first_k_that_reaches_the_target():
    mu, sigma = np.array([0.1, 0.05]), np.array([1.0, 1.0])
    k = mm.requests_needed(mu, sigma, 0.9, 5000)
    assert mm.accuracy(mu, sigma, k) >= 0.9 > mm.accuracy(mu, sigma, k - 1)
    assert mm.requests_needed(-mu, sigma, 0.9, 100) == 100


def test_reading():
    assert mm.reading({"ci_low": 0.9, "ci_high": 0.95}, 0.9) == "ACCUMULATES"
    assert mm.reading({"ci_low": 0.7, "ci_high": 0.89}, 0.9) == "WEAK"
    assert mm.reading({"ci_low": 0.85, "ci_high": 0.92}, 0.9) == "UNCLEAR"


def run(ws) -> dict:
    ws.cfg[mm.SECTION].update({"embedder": "tfidf", "bootstrap": 100, "sim_trials": 200})
    ws.save_config()
    for name in ("main_grid", "main_style_norm", mm.SECTION):
        ws.run("sameteacher.core.lock", "--section", name)
    ws.run("sameteacher.style_norm.main_retention", "--max-usd", "5")
    ws.run("sameteacher.analysis.model_matching")
    return json.loads((ws.run_dir / "results" / "main" / "model_matching" / "model_matching.json").read_text())


def test_shared_ideas_match_models_before_and_after_rewriting(workspace):
    ws = workspace(separation=1.0)
    prepare(ws)
    write_students(ws, lambda base, teacher, prompt, rng: f"{teacher}{rng.randrange(3)}", voice_of=VOICES.get)
    out = run(ws)
    assert out["state"] == "ACCUMULATES" and out["configurations"] == 81
    assert out["rewritten"]["pooled requests needed"]["estimate"] < out["headline_k"]


def test_shared_voice_matches_models_only_before_rewriting(workspace):
    ws = workspace(separation=1.0)
    prepare(ws)
    write_students(ws, lambda base, teacher, prompt, rng: str(rng.randrange(3)), voice_of=VOICES.get)
    out = run(ws)
    assert out["written"]["pooled accuracy k=187"]["estimate"] > 0.95
    assert out["rewritten"]["pooled accuracy k=187"]["estimate"] < 0.8
    assert out["state"] != "ACCUMULATES"
