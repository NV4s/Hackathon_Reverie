# Two Questions and a Clipboard

**Triaging diabetes screening when you cannot afford to test everyone**

ReverieHacks 2026 — Datathon track

**[Try the Triage Dial](https://nv4s.github.io/Hackathon_Reverie/)** ·
[Full report](reports/report.md) ·
[EDA notebook](notebooks/eda.ipynb)

---

## What this is

Free community screenings run out of test kits before they run out of people,
and who gets tested is then decided by queue order. The Triage Dial decides it
with two spoken questions and no equipment: how is your health in general, and
how old are you.

Testing the top-ranked fifth of a queue finds about half of all diabetes cases,
two and a half times what queue order finds. It was checked against laboratory
blood work on 16,373 adults from a second national survey, runs in a browser
with the wifi off, and fits on an index card.

## The problem

More than 1 in 4 American adults with diabetes does not know they have it:
[11.0 million people](https://www.cdc.gov/diabetes/php/data-research/index.html),
per the CDC's National Diabetes Statistics Report.

Community organisations run free screening events to reach these people, on
donated supplies. When more people show up than there are kits, someone decides
who gets tested. Usually that decision is queue order.

This project asks how well it can be made with no clinical equipment at all:
a volunteer asking questions at a folding table.

## The finding

| | | 95% CI |
|---|---|---|
| Cases found by testing the top-ranked 20% of attendees, no equipment | **49.8%** | 48.7-50.8% |
| How much better than testing 20% at random | **2.49×** | — |
| Cases found by a **two-question** form at the same capacity | **47.1%** | 46.0-48.1% |
| Two questions as a share of a full clinical workup | **83%** | — |

The 83% holds under two independent measures: 83.0% of the cases the clinical
model finds, and 83.1% of its ranking skill above chance. Resting the claim on
the more flattering one alone would not have been safe.

The two questions are self-rated general health and age band. They separate the
population from a 2.4% diabetes rate in the lowest priority tier to 34.2% in
the highest.

**Two is a deployment judgment, not a statistical one.** A stopping rule
declared before scoring (shortest form within 0.005 cross-validated AUC of the
best) picks **five** questions. Questions three to five buy about +0.009 AUC
between them while tripling the length of the form. Ask five when there is
time; the argument here is that a site which can only afford two is not thereby
excluded from doing something useful. Section 4 of the
[report](reports/report.md) shows the whole curve.

Against the rule clinics use today,
[USPSTF 2021](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/screening-for-prediabetes-and-type-2-diabetes)
(screen adults 35-69 with BMI≥25), the guideline spends half its kits to find
59.3% of cases. Two questions, given the same kits, find **84.4%**.

![Screening yield](figures/screening_yield.png)

## Checked against blood

Everything above is measured on held-out rows of the same telephone survey the
model was trained on, where "diabetes" means self-reported diagnosis. So the
65-cell card was applied, unchanged and unrefitted, to **NHANES**, an
in-person examination survey that draws blood.

| The card, scored on 16,373 NHANES adults | ROC-AUC | Found at 20% capacity |
|---|---|---|
| against self-reported diagnosis | **0.8023** | 51.1% — 2.55× random |
| against **laboratory HbA1c ≥ 6.5%** | **0.7783** | 48.2% — 2.41× random |

Per cycle the lab figure is 0.7729 (2013–14), 0.7890 (2015–16) and 0.7696
(2017–18). The claim survives both a change of survey and a change from
self-report to a laboratory measurement.

### Where it does not

Of the 2,042 people whose blood said diabetes, **493 had never been told**:
the people a free screening event exists to find. At 20% capacity the card
flags:

- **54.3%** of those already diagnosed
- **31.9%** of those never told

The report predicted this gap from the shape of the training label, but it was
an argument from first principles until NHANES measured it. It is a
**22.4-point** deficit and the most important number in the project.

31.9% still beats the 20% queue order would reach for the same group. But it is
far short of what the headline implies: plan against 1.6×, not 2.5×, for the
population you most want to reach.

![External validation](figures/external_validation.png)

## Bringing your own numbers

The card is for a volunteer with nothing but a clipboard. The Triage Dial also
handles someone who already has numbers: a BMI, a blood-pressure history, a
recent check-up.

**Full intake** asks all 21 questions and shows which answers moved the
estimate, and by how much. **Upload a queue** takes a CSV with one row per
person, matches your column names, ranks everyone and hands back a prioritised
list.

Both run a logistic regression exported to `results/model_weights.json`
(0.8192 held-out ROC-AUC), embedded as about forty numbers. That choice buys
three things:

- **Nothing leaves your device.** No server, no network request, no analytics.
  The file is read in the browser and it works with the wifi off.
- **The page cannot disagree with the analysis.** `src/export_model.py` refuses
  to write the file if the exported arithmetic drifts from scikit-learn by more
  than 1e-9; the shipped build round-trips at 7e-16.
- **It explains itself.** A linear model decomposes into per-answer
  contributions, so the tool can say why a score landed where it did.

Gradient boosting scores 0.8303 cross-validated against this model's 0.8233 and
was not used. Exporting 300 trees means shipping a megabyte of thresholds and
trusting the browser's traversal to match; 0.007 AUC is a cheap price for an
exact, explicable model.

**These are associations, not causes.** The largest coefficient belongs to
"cholesterol checked in the last five years", which does not cause diabetes.
It marks people already inside the health system. Read the breakdown as what
makes this person resemble a diagnosed case, not as advice.

## The datasets

Neither is committed here; both are downloaded and integrity-checked by
scripts.

### 1. Training and held-out testing

**CDC Diabetes Health Indicators** — UCI Machine Learning Repository, dataset 891

- **Source:** https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
- **Kaggle mirror:** https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
- **DOI:** [10.24432/C53919](https://doi.org/10.24432/C53919)
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Origin:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015
- **Size:** 253,680 respondents, 21 features, binary target (13.93% prevalence)
- **Outcome:** self-reported diagnosis
- **Fetched by:** `src/fetch_data.py`, which writes nothing whose sha256 does
  not match the pinned value.

### 2. External validation

**CDC NHANES** — cycles 2013–2014, 2015–2016 and 2017–2018

- **Source:** https://wwwn.cdc.gov/nchs/nhanes/
- **License:** public domain (US Government work), no credentials required
- **Size:** 16,373 examined adults with a lab result and both card answers
- **Outcome:** **laboratory HbA1c ≥ 6.5%**, the ADA diagnostic threshold
- **Files:** `DEMO` (age, sex), `HUQ` (self-rated health), `GHB` (HbA1c),
  `DIQ` (ever diagnosed), `BMX` (measured BMI), per cycle
- **Fetched by:** `src/fetch_external.py`, which records a checksum manifest on
  first download and validates the XPORT magic bytes. CDC serves its 404 page
  with a 200 status, so a status check alone caches an error page as data.

NHANES is a different survey, conducted in person, that measures diabetes
instead of asking about it. That is what lets the project test its own biggest
stated weakness rather than only declare it.

**Pima Indians Diabetes was considered and rejected:** 768 rows, women only,
one population, and zero-coded missing values. It would have raised the dataset
count without strengthening a claim.

## Approach

Features are grouped by **what it costs a screening site to collect them**,
rather than thrown at a classifier together:

| Tier | Features | What it takes | Test ROC-AUC |
|---|---|---|---|
| `conversation` | 17 | A conversation. No equipment. | 0.7881 |
| `plus_scale` | 18 | Plus a scale and tape measure (~$30) | 0.8103 |
| `plus_clinical` | 21 | Plus a BP cuff and cholesterol history | 0.8270 |

The question becomes what each piece of equipment actually buys. Most of the
signal is free.

## Running it

Requires Python 3.11+.

```bash
make setup      # install dependencies
make pipeline   # download both datasets and run everything (~17 min)
```

### The minimum to run it locally

Three things, plus Python 3.11+:

```
src/             the pipeline
requirements.txt the dependencies
Makefile         the entry points
```

Everything else regenerates. `data/`, `results/`, `figures/` and `tool/` are
build outputs; `make clean` deletes them. `tests/`, `scripts/`, `notebooks/`
and `reports/` are worth having but produce no numbers.

For the finished tool alone, `tool/index.html` is one self-contained file. Open
it in any browser — no server, no build step, no network.

Or the one command that checks the central claim:

```bash
make verify
```

That deletes every generated file, rebuilds from nothing, runs the linters and
tests, and prints a receipt listing each artifact, the checksum of the
downloaded data, and every statistic quoted in the report rebuilt from
`results/*.json`. It exits non-zero if the prose and the data disagree.

Individual steps:

```bash
python src/fetch_data.py     # download from UCI, verify checksum    (~10 s)
python src/train.py          # 9 model fits, 5-fold CV               (~2.5 min)
python src/evaluate.py       # held-out scoring, CIs, figures        (~1 min)
python src/parsimony.py      # greedy question selection             (~3 min)
python src/fairness.py       # subgroup equity audit                 (~30 s)
python src/baselines.py      # compare against USPSTF screening rules (~30 s)
python src/export_tool.py    # build the 65-cell lookup table        (~10 s)
python src/export_model.py   # export the 21-question model to JSON  (~20 s)
python src/fetch_external.py # download 3 NHANES cycles              (~40 s)
python src/external_validation.py  # score the card against blood work (~30 s)
python src/build_tool.py     # inject it all into the tool           (instant)
python src/tune.py           # optional: hyperparameter search       (~4 min)
```

Then open `tool/index.html`, or run the notebook:

```bash
jupyter notebook notebooks/eda.ipynb
```

All randomness is seeded (`random_state=42`); consecutive runs produce
identical metrics.

## Checks

```bash
make check                 # lint, type check, and test
```

`ruff` (line length and rule set matching scikit-learn's), `mypy`, and
**191 tests** in about 8 seconds.

```bash
make mutation              # ~4 minutes
```

That seeds **30 deliberate bugs** into `src/`, one at a time, and reports
whether any test noticed. It first confirms the suite is green, because a
single pre-existing failure would score every mutation as caught. All 30 are
caught, split rather than left as one flattering number:

- **19 change what the code computes.** The risk ranking reversed, a feature
  left untyped so `ColumnTransformer` silently drops it, an off-by-one in
  cases-found, the checksum check disabled, the atomic write broken, the
  bootstrap interval narrowed, coefficients attached to the wrong question, an
  unanswered question meaning "no" instead of "average". This is behavioural
  coverage.
- **11 change a pinned constant** — the seed, the split ratio, the confidence
  level, the stopping margin. The tests that catch them assert the value back,
  which guards the constant rather than the behaviour around it. Worth having,
  not worth counting as the same thing.

`scripts/mutation_test.py --list` prints every mutation and its category.

`tests/test_published_numbers.py` rebuilds every statistic quoted in
`reports/report.md` and `README.md` from `results/*.json` and fails if the text
and the data disagree.

## What is in here

```
src/fetch_data.py       Download + integrity assertions
src/preprocess.py       Cleaning, the three equipment tiers, train/test split
src/train.py            3 tiers x 3 estimators, cross-validated
src/evaluate.py         Held-out scoring, screening yield, calibration
src/parsimony.py        How short can the questionnaire get?
src/fairness.py         Subgroup equity audit
src/baselines.py        Head-to-head against the USPSTF screening guideline
src/fetch_external.py   Download the NHANES cycles, checksum them
src/external_validation.py  Score the shipped card against laboratory HbA1c
src/export_model.py     Export the 21-question model for the browser
src/stats.py            Bootstrap confidence intervals
src/tune.py             Hyperparameter search (result: tuning gains nothing)
src/receipt.py          Verification receipt printed by `make verify`
src/export_tool.py      Export the 2-question model as a 65-cell lookup table
src/build_tool.py       Inject that table into the tool
src/tool_template.html  Source for the screening tool

tests/                  191 tests
scripts/mutation_test.py 30 seeded bugs; run `make mutation` to check them
Makefile                make verify -- rebuild everything and check the report
notebooks/eda.ipynb     Exploratory analysis, with outputs
reports/report.md       Full write-up: method, results, limitations
results/*.json          Every number cited anywhere, machine-readable
figures/*.png           All charts, regenerated by the scripts
tool/index.html         The Triage Dial (self-contained, works offline)
```

## Where to try it

`tool/index.html` is one self-contained file, so anything that can serve a
static page will do.

| | |
|---|---|
| **[nv4s.github.io/Hackathon_Reverie](https://nv4s.github.io/Hackathon_Reverie/)** | Live. Public, no sign-in. Redeployed by `.github/workflows/pages.yml` on every push that touches `tool/`. |
| [rawcdn.githack.com](https://rawcdn.githack.com/NV4s/Hackathon_Reverie/64ac90ddd3f860cfa8fd0d16795eb42c64917314/tool/index.html) | A mirror through a third-party CDN, pinned to a commit, if the Pages site is ever down. |
| Local | `git clone`, then open `tool/index.html`. No server, no build step, no network. |

The workflow passes `enablement: true` to `actions/configure-pages`, which turns
Pages on through the API. Without it the step fails on a repository that has
never had Pages enabled, and the upload and deploy steps are skipped.

### Deploying to Vercel

`vercel.json` and `.vercelignore` are set up for it. Import the repository and
deploy; no settings to change and nothing to configure in the dashboard.

Vercel would otherwise read `requirements.txt` and `pyproject.toml` at the root,
decide this is a Python app, and fail with:

```
No python entrypoint found. Set "tool.vercel.entrypoint" in pyproject.toml
```

There is no entrypoint because there is no server. `vercel.json` declares
`framework: null`, empty install and build commands, and `outputDirectory:
"tool"`, so the site root *is* the tool. `.vercelignore` then keeps the Python
files out of the upload entirely, so the detection never runs.

The same config works on Netlify, Cloudflare Pages, or any static host: publish
directory `tool`, no build command.

## Honesty notes

1. **The target is self-reported diagnosis, not a lab result**, and that costs
   real recall. On NHANES blood work the card flags 54.3% of already-diagnosed
   cases but only 31.9% of people who have diabetes and were never told. The
   limitation is a 22.4-point measurement, not a suspicion.

2. **This is a priority ordering, not a diagnosis.** At 20% testing capacity it
   still misses about half of all cases.

3. **Every number in the report is generated by these scripts** and written to
   `results/*.json`. None was typed from memory or estimated.

## License

Code is MIT ([LICENSE](LICENSE)). The dataset is CC BY 4.0 and is not
redistributed here — see attribution above.
