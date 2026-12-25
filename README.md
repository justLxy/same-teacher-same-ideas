# Same Teacher, Same Ideas

Many open language models are fine-tuned on answers written by the same few strong models. This repository tests
whether a shared teacher makes base models from different families converge in what they say, beyond how they say
it. It holds the code, configuration, offline tests, prompt splits, locks, model metadata, annotation sheets and
result summaries of the study.

## Main findings

- Base models from three families (Qwen3-4B-Base, Olmo-3-1025-7B and SmolLM3-3B-Base), fine-tuned on the answers of
  three teachers (DeepSeek-V4.1-Flash, Gemma-4-26B-A4B and GLM-5.2), give closer answer distributions on 188 held-out
  open-ended prompts when they share a teacher. Two thirds of the difference that a change of teacher makes on one
  base also appears on the others (carryover 0.67, 95% interval [0.65, 0.70]).
- After gpt-oss-120b rewrites the answers into plain prose, 79% [75, 83] of this shared-teacher effect remains, so
  it lies mostly in content. On the prompts with the largest effect, students adopt their teacher's framing, the
  angle from which it approaches a prompt.
- A teacher mostly reinforces patterns that each base already has but rarely shows. The words that one teacher's
  students prefer on two bases appear in 34% of its students' answers on the third base, in 11% of the answers of the
  untuned base and in 10% of those of students trained on human answers. Words that these two references use at least
  once in 90 answers account for 89% of the preference.
- Released DeepSeek-R1 distills on Qwen and Llama are about half as far apart as other developers' models of these
  families.
- A few hundred teacher answers already produce most of the effect. A balanced mix of the three teachers barely moves
  students toward students trained on human answers. A second fine-tuning stage on human answers erases the teacher's
  influence but leaves the bases closer than before fine-tuning.

## Study design

| Part | Setting |
|---|---|
| Students | 3 bases × 3 teachers × 3 seeds = 27 rank-16 LoRA students, trained for 600 steps on 4,938 Dolly prompts, each on an independent draw of its teacher's answers |
| Test prompts | 200 Infinity-Chat prompts, 30 answers per model at temperature 1.0; 188 prompts enter the main analysis |
| Distance | energy distance between the all-mpnet-base-v2 embeddings of two models' answers to one prompt, averaged over prompts |
| H1 | the shared-teacher effect `S` and its carryover `S/(T-N)` |
| H2 | the retention `R`, the share of `S` that remains after the answers are rewritten into plain prose (gpt-oss-120b, with Llama 4 Maverick as a second rewriter) |
| H3 | students trained on one teacher's answers rewritten in another teacher's style |
| Further comparisons | released R1 distills, untuned bases, data scaling, human-data students, a mix of teachers, a second fine-tuning stage |

## Repository layout

```
configs/
  experiment.yaml     one section per study part: data, training, analyses and their decision rules
  models.yaml         hosted model backends for the teachers and rewriters
sameteacher/
  core/               config, the layout of runs/, model client and offline mock, text cleaning, locks, the grid
  data/               prompt splits, teacher answers and training draws, run lists for every student group
  train/              LoRA training, student sampling, drivers for the main grid and the other student groups
  eval/               embeddings, energy distance and bootstrap, rewrite checks, human-evaluation sheets
  style_norm/         plain-prose rewriting and the retention R
  analysis/           H1, H3, baselines, released models, second stage, robustness and qualitative analyses
figures/              scripts that draw the figures and write the table rows from the result summaries
tests/                offline tests on a mock backend (no network, no cost)
runs/                 run outputs (see "What the repository includes")
```

`sameteacher/core/paths.py` documents the layout of `runs/`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest -q
```

Requires Python 3.10+. Code verification and figure/table regeneration run offline with no GPU or API keys:
`python3 -m pytest -q` runs all 161 offline tests on a mock backend (a few minutes on CPU, including small
end-to-end LoRA training and sampling tests), `python3 -m figures.make_all` redraws all four figures into `figures/`,
and `python3 -m figures.make_tables` writes the LaTeX table rows into `paper/tables/`.

Full training and sampling need a GPU (we used one NVIDIA L4). Teachers and rewriters are called through Vertex AI:
authenticate with `gcloud auth login`, set the default project, and run `python3 -m sameteacher.core.check_models` to
confirm that each configured model responds. Prices in `configs/models.yaml` are placeholders used only by the budget
guard. Embedding and analysis run on a laptop; set `SAMETEACHER_EMBED_DEVICE=cpu` if Apple's MPS runs out of memory.

## Pipeline

Run every step from the repository root as `python3 -m <module>`; `--help` lists the options of each step. Steps
that call hosted models resume where they stopped and halt at `--max-usd`. Training and sampling skip finished
students, and analyses recompute their result files.

| Step | Module | Where |
|---|---|---|
| Cut the prompt splits from the Infinity-Chat pool (already in `runs/prompts/`) | `sameteacher.data.make_splits`, `sameteacher.data.make_test_split` | laptop |
| Teacher answers to the test prompts and their quality check | `sameteacher.data.sample_teachers --split main_test --teachers deepseek gemma glm --no-controls`, `sameteacher.data.quality_check` | hosted API |
| Nine training draws per teacher: the first four of DeepSeek and Gemma, then the rest | `sameteacher.data.pilot_training_data`, `sameteacher.data.training_draws` | hosted API |
| Train and sample the 27 main-grid students | `sameteacher.train.run_main` | GPU |
| H1: shared-teacher effect and carryover | `sameteacher.analysis.main_shared_teacher` | laptop |
| H2: plain-prose rewrite and retention | `sameteacher.style_norm.main_retention` | hosted API, laptop |
| H2 with a second rewriter | `sameteacher.style_norm.second_rewriter` | hosted API, laptop |
| Hand checks of the rewrites | `sameteacher.eval.rewrite_check`, `sameteacher.eval.h3_check`, `sameteacher.eval.external_annotation` | laptop |
| H3 training data: cross and self rewrites | `sameteacher.data.h3_data` | hosted API |
| Run lists of the other student groups | `sameteacher.data.extra_students`, `sameteacher.data.stretch_students`, `sameteacher.data.released_untuned`, `sameteacher.data.second_stage`, `sameteacher.data.mixed_teacher` | laptop |
| Train and sample those students | `sameteacher.train.run_extra --manifest <group>` | GPU |
| Plain-prose rewrite of those students | `sameteacher.style_norm.rewrite_students` | hosted API |
| H3 analysis | `sameteacher.analysis.h3_analysis` | laptop |
| Data scaling, human-data students and untuned bases | `sameteacher.analysis.extra_baselines` | laptop |
| Released models and the second stage | `sameteacher.analysis.stretch`, `sameteacher.analysis.released_untuned`, `sameteacher.analysis.second_stage`, `sameteacher.analysis.second_stage_files` | laptop |
| Mixed teachers | `sameteacher.analysis.mixed_teacher` | laptop |
| Human evaluation of answer pairs | `sameteacher.eval.human_eval`, `sameteacher.eval.human_eval_followup` | laptop |
| Robustness to the embedder, the answer cut, sentence order and prompt overlap | `sameteacher.analysis.robustness`, `sameteacher.analysis.cut_robustness`, `sameteacher.analysis.order_shuffle`, `sameteacher.analysis.prompt_overlap` | laptop |
| Test prompts in the pretraining data of Olmo 3, and H1 and H2 without them | `sameteacher.analysis.pretraining_overlap count --data-dir <folder>`, `sameteacher.analysis.pretraining_overlap compare` | laptop |
| Teacher identification from single answers | `sameteacher.analysis.attribution_probe` | laptop |
| Matching models by their teacher over many prompts | `sameteacher.analysis.model_matching` | laptop |
| Categories, examples, cross-fitted word preferences and the framing trace | `sameteacher.analysis.qualitative`, `sameteacher.analysis.marker_replication`, `sameteacher.analysis.marker_replication_checks`, `figures.qual_markers`, `figures.framing_trace` | laptop |
| Words and answers of the teachers' students that the bases already have, and an independent recomputation | `sameteacher.analysis.teach_or_select`, `sameteacher.analysis.teach_or_select_check` | laptop |
| Descriptive statistics: spread, answer cuts, draw overlap, style of the H3 training data | `sameteacher.analysis.diversity`, `sameteacher.analysis.cut_stats`, `sameteacher.analysis.draw_overlap`, `sameteacher.analysis.h3_training_style` | laptop |
| Data of Figure 1: the answers to one prompt and the distances on every prompt | `figures.overview_data` | laptop |
| Figures and table rows | `figures.make_all`, `figures.make_tables` | laptop |

`pretraining_overlap count` reads the 75 files in `data/tulu-3-sft` of the public dataset
`allenai/dolma3_dolmino_mix-100B-1025` (1.5 GB), which are not part of this repository.

## Locks

Each analysis has its own section in `configs/experiment.yaml`, which fixes its prompts, quantities and decision
rule. Before any result is computed, the section is frozen with

```bash
python3 -m sameteacher.core.lock --section <name>
```

which writes `runs/locks/<name>.json`. An analysis refuses to run if its section is not locked or has changed since
locking, and locks are never rewritten. A new analysis gets a new section and its own lock.

## Figures and tables

Every figure and table is computed from the result summaries under `runs/results/main/`, so no number is typed by
hand. `python3 -m figures.make_all` redraws the figures into `figures/`, and `python3 -m figures.make_tables` writes
the LaTeX rows of the tables into `paper/tables/`. Numbers below follow the paper.

| Figure or table | Result summaries in `runs/results/main/` | Script |
|---|---|---|
| Figure 1: one prompt in the answers of every model, and the distances on every prompt | `overview/example.json`, `overview/distances.json`, `style_norm/h2.json` | `figures/overview_data.py`, `figures/gen_fig_distances.py` |
| Figure 2: released models | `stretch/released.json`, `stretch/released_untuned.json` | `figures/gen_fig_released.py` |
| Figure 3: positions of the cross-rewrite students | `h3/h3.json` | `figures/gen_fig_positions.py` |
| Figure 4: amount of teacher data, spread against distance, and a second fine-tuning stage | `extra/scaling.json`, `mixed_teacher/mixed_teacher.json`, `stretch/persistence.json` | `figures/gen_fig_data_training.py` |
| Table 1: H1 and H2 | `shared_teacher/h1.json`, `style_norm/h2.json`, `style_norm/h2_second_rewriter.json` | `figures/make_tables.py` |
| Table 2: framing markers | `qualitative/markers.json` | `figures/qual_markers.py`, `figures/make_tables.py` |
| Table 4: untuned bases | `extra/untuned.json` | `figures/make_tables.py` |
| Table 5: prompt categories | `qualitative/categories.json` | `figures/make_tables.py` |
| Table 6: other embedders | `shared_teacher/robustness__*.json`, `robustness/h2__*.json` | `figures/make_tables.py` |
| Table 7: positions of the cross-rewrite students with intervals | `h3/h3.json` | `figures/make_tables.py` |
| Table 10: second fine-tuning stage | `stretch/second_stage.json` | `figures/make_tables.py` |
| Table 11: spread within one model | `diversity/diversity.json` | `figures/make_tables.py` |
| Table 12: mixed teachers | `mixed_teacher/mixed_teacher.json` | `figures/make_tables.py` |
| Table 13: patterns that the bases already have | `teach_or_select/teach_or_select.json` | `figures/make_tables.py` |

Table 3 lists the training and sampling settings of `configs/experiment.yaml`. Tables 8 and 9 quote raw answers,
which `sameteacher.analysis.qualitative` and `sameteacher.analysis.h3_example` select by a fixed rule. The results of
matching models over many prompts (Appendix B) are in `runs/results/main/model_matching/model_matching.json`, and those
of the check for test prompts in the pretraining data (Appendix C) in `runs/results/main/pretraining_overlap/`.

## What the repository includes

Included:

- `figures/`: the paper's four figures (PDF and PNG) and plotting/table scripts
- `runs/results/main/`: result summaries of every analysis
- `runs/prompts/`: the prompt splits
- `runs/locks/`: the frozen config sections
- `runs/models_meta/`: training metadata of each main-grid student
- `runs/train_data/`: run manifests for the student groups
- `runs/human_eval/`: the blinded annotation sheets with the labels of the authors and of the external annotators

Kept local: raw teacher and student answers, rewrites, training data, LoRA adapters, logs and caches, and the keys
that link blinded annotation items to models.

## License

The code and result summaries in this repository are released under the [MIT License](LICENSE). Base models, hosted
models and source prompt datasets (Dolly and Infinity-Chat) remain subject to their respective licenses.
