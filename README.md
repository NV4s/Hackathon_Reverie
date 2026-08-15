# Two Questions and a Clipboard

**Triaging diabetes screening when you cannot afford to test everyone**

ReverieHacks 2026 — Datathon track

[The Triage Dial](tool/index.html) ·
[Full report](reports/report.md) ·
[EDA notebook](notebooks/eda.ipynb)

---

## In one paragraph

Free community health screenings run out of test kits before they run out of
people. When that happens, who gets tested is decided by queue order — which is
to say, by chance. **The Triage Dial** replaces that coin flip with two spoken
questions and no equipment: how is your health in general, and how old are you.
Testing the top-ranked fifth of a queue finds about half of all diabetes cases,
roughly two and a half times what queue order finds. It was checked against
laboratory blood work on 16,373 adults from a second national survey, it runs
in a browser with the wifi off, and it fits on an index card.

## The problem

More than 1 in 4 American adults with diabetes does not know they have it —
[11.0 million people](https://www.cdc.gov/diabetes/php/data-research/index.html),
per the CDC's National Diabetes Statistics Report.

Community organisations run free screening events to reach exactly these
people, but they run on donated supplies. When more people show up than there
are blood test kits, someone has to decide who gets tested. Usually that
decision is queue order.

This project asks how well that decision can be made with **no clinical
equipment at all** — just a volunteer asking questions at a folding table.

## The finding

| | | 95% CI |
|---|---|---|
| Cases found by testing the top-ranked 20% of attendees, no equipment | **49.8%** | 48.7-50.8% |
| How much better than testing 20% at random | **2.49×** | — |
| Cases found by a **two-question** form at the same capacity | **47.1%** | 46.0-48.1% |
| Two questions as a share of a full clinical workup | **83%** | — |

That 83% holds under two independent measures — 83.0% of the cases the clinical
model finds, and 83.1% of its ranking skill above chance — which is why the
claim is made at all rather than resting on the more flattering of the two.

The two questions are self-rated general health and age band. Together they
separate the population from a 2.4% diabetes rate in the lowest priority tier
to 34.2% in the highest.

**Two is a deployment judgment, not a statistical one.** A stopping rule
declared before scoring — shortest form within 0.005 cross-validated AUC of the
best — picks **five** questions, not two. Questions three to five buy about
+0.009 AUC between them while tripling the length of the form a volunteer
administers to everyone in a queue. Ask five when there is time; the argument
here is that a site that can only afford two is not thereby excluded from doing
something useful. Section 4 of the [report](reports/report.md) shows the whole
curve.

Against the rule clinics use today — [USPSTF 2021](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/screening-for-prediabetes-and-type-2-diabetes),
screen adults 35-69 with BMI≥25 — the guideline spends half its kits to find
59.3% of cases. Two questions, given the same number of kits, find **84.4%**.

![Screening yield](figures/screening_yield.png)

## Does it survive contact with a blood test?

Everything above is measured on held-out rows of the same telephone survey the
model was trained on, where "diabetes" means *self-reported diagnosis*. That is
the standard thing to do and it leaves the obvious question open.

So the 65-cell card was applied, unchanged and unrefitted, to **NHANES** — an
in-person examination survey that draws blood.

| The card, scored on 16,373 NHANES adults | ROC-AUC | Found at 20% capacity |
|---|---|---|
| against self-reported diagnosis | **0.8023** | 51.1% — 2.55× random |
| against **laboratory HbA1c ≥ 6.5%** | **0.7783** | 48.2% — 2.41× random |

Per cycle the lab figure is 0.7729 (2013–14), 0.7890 (2015–16) and 0.7696
(2017–18), so this is not one lucky snapshot. The headline claim survives both
a change of survey and a change from self-report to a laboratory measurement.

### And where it does not

Of the 2,042 people whose blood said diabetes, **493 had never been told**.
Those are precisely the people a free screening event exists to find. At 20%
capacity the card flags:

- **54.3%** of those already diagnosed
- **31.9%** of those never told

The report has always predicted this gap — the model was trained to recognise
people who had already been through a clinic — but it was an argument from
first principles until NHANES measured it. It is now a **22.4-point** deficit,
and it is the most important number in the project.

It is not a wash: 31.9% still beats the 20% that queue order would reach for
the same group. But it is far short of what the headline number implies, and
anyone deploying this should plan against 1.6× rather than 2.5× for the
population they most want to reach.

![External validation](figures/external_validation.png)

## Bringing your own numbers

The two-question card is for a volunteer with nothing but a clipboard. The
Triage Dial also handles the other case: someone who already has numbers — a
BMI, a blood-pressure history, a recent check-up — and wants them used.

**Full intake** asks all 21 questions and shows not just a risk estimate but a
breakdown of which answers moved it, and by how much.

**Upload a queue** takes a CSV with one row per person, matches your column
names automatically, ranks everyone, and hands back a prioritised list. A whole
sign-in sheet at once.

Both run a logistic regression exported to `results/model_weights.json`
(0.8192 held-out ROC-AUC), embedded in the page as about forty numbers. Three
things follow from that choice:

- **Nothing leaves your device.** No server, no network request, no analytics.
  The file is read in the browser. It works with the wifi off.
- **The page cannot disagree with the analysis.** The exported arithmetic
  reproduces scikit-learn's output to floating-point — `src/export_model.py`
  refuses to write the file if it drifts by more than 1e-9, and the shipped
  build round-trips at 7e-16.
- **It explains itself.** A linear model decomposes into per-answer
  contributions, so the tool can say *why* a score landed where it did.

Gradient boosting scores 0.8303 cross-validated against this model's 0.8233,
and was not used. Exporting 300 trees would mean shipping a megabyte of
thresholds and hoping the browser's traversal matched; 0.007 AUC is a cheap
price for an exact, explicable model.

**These are associations, not causes.** The largest coefficient in the model
belongs to "cholesterol checked in the last five years", which does not cause
diabetes — it marks people already inside the health system. Read the breakdown
as *what makes this person resemble a diagnosed case*, never as advice.

## The datasets

Two, doing different jobs. Neither is committed to this repository; both are
downloaded and integrity-checked by scripts, so provenance is unambiguous.

### 1. Training and held-out testing

**CDC Diabetes Health Indicators** — UCI Machine Learning Repository, dataset 891

- **Source:** https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
- **Kaggle mirror:** https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
- **DOI:** [10.24432/C53919](https://doi.org/10.24432/C53919)
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Origin:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015
- **Size:** 253,680 respondents, 21 features, binary target (13.93% prevalence)
- **Outcome:** self-reported diagnosis — "has a doctor ever told you…"
- **Fetched by:** `src/fetch_data.py`, which refuses to write anything whose
  sha256 does not match the pinned value.

### 2. External validation, against blood

**CDC NHANES** — cycles 2013–2014, 2015–2016 and 2017–2018

- **Source:** https://wwwn.cdc.gov/nchs/nhanes/
- **License:** public domain (US Government work), no credentials required
- **Size:** 16,373 examined adults with a lab result and both card answers
- **Outcome:** **laboratory HbA1c ≥ 6.5%**, the ADA diagnostic threshold
- **Files:** `DEMO` (age, sex), `HUQ` (self-rated health), `GHB` (HbA1c),
  `DIQ` (ever diagnosed), `BMX` (measured BMI), per cycle
- **Fetched by:** `src/fetch_external.py`, which records a checksum manifest on
  first download and validates the XPORT magic bytes — CDC serves its 404 page
  with a 200 status, so a status check alone would cache an error page as data.

NHANES is the one that matters. It is a different survey, conducted in person
rather than by telephone, and it measures diabetes instead of asking about it.
That combination is what lets the project test its own biggest stated weakness
rather than only declaring it.

**Pima Indians Diabetes was considered and rejected.** 768 rows, women only,
one population, and zero-coded missing values that are a well-known trap.
Including it would have raised the dataset count without strengthening a single
claim.

## Approach

Rather than maximising accuracy with all 21 features, features are grouped by
**what it costs a screening site to collect them**:

| Tier | Features | What it takes | Test ROC-AUC |
|---|---|---|---|
| `conversation` | 17 | A conversation. No equipment. | 0.7881 |
| `plus_scale` | 18 | Plus a scale and tape measure (~$30) | 0.8103 |
| `plus_clinical` | 21 | Plus a BP cuff and cholesterol history | 0.8270 |

The question becomes *what does each piece of equipment actually buy you?* —
and the answer is that most of the signal is free.

## Running it

Requires Python 3.11+.

```bash
make setup      # install dependencies
make pipeline   # download both datasets and run everything (~17 min)
```

### The minimum you need to run it locally

Only three things, plus Python 3.11+:

```
src/             the pipeline
requirements.txt the dependencies
Makefile         the entry points
```

Everything else regenerates. `data/`, `results/`, `figures/` and `tool/` are all
build outputs — `make pipeline` downloads both datasets and rebuilds the lot,
and `make clean` deletes them again. `tests/`, `scripts/`, `notebooks/` and
`reports/` are worth having but are not needed to produce a single number.

If you only want the finished tool and nothing else, `tool/index.html` is a
single self-contained file. Open it in any browser; it needs no server, no
build step and no network.

Or the one command that checks the project's central claim:

```bash
make verify
```

That deletes every generated file, rebuilds from nothing, runs the linters and
the tests, and prints a receipt listing each artifact, the checksum of the
downloaded data, and **every statistic quoted in the report rebuilt from
`results/*.json`**. It exits non-zero if the prose and the data disagree.

Individual steps, if you would rather watch them:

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

Then open `tool/index.html` in any browser, or run the notebook:

```bash
jupyter notebook notebooks/eda.ipynb
```

All randomness is seeded (`random_state=42`); two consecutive runs produce
identical metrics.

## Checks

```bash
make check                 # lint, type check, and test
```

That runs `ruff` (line length and rule set matching scikit-learn's), `mypy`,
and **187 tests** in about 10 seconds.

The suite is not decorative, and you do not have to take that on trust:

```bash
make mutation              # ~4 minutes
```

That seeds **30 deliberate bugs** into `src/`, one at a time, and reports
whether any test noticed. All 30 are caught — but the harness splits that
total rather than leaving one flattering number to do the work:

- **19 change what the code computes.** The risk ranking reversed, a feature
  left untyped so `ColumnTransformer` silently drops it, an off-by-one in
  cases-found, the checksum check disabled, the atomic write broken, the
  bootstrap interval quietly narrowed, the search estimator swapped in where
  the production one belongs, a model scored at a capacity the guideline
  never spends. Catching these is behavioural coverage.
- **11 change a pinned constant** — the seed, the split ratio, the confidence
  level, the stopping margin. The tests that catch them assert the value back,
  which proves the constant is guarded, not that the behaviour around it is
  tested. Worth having; not worth counting as the same thing.

`scripts/mutation_test.py --list` prints every mutation and its category
without running them.

`tests/test_published_numbers.py` is the important one: it rebuilds every
statistic quoted in `reports/report.md` and `README.md` from `results/*.json` and
fails if the text and the data disagree. A stale number in the write-up is worse
than a crash, so it is a test.

## What is in here

```
src/fetch_data.py       Download + integrity assertions
src/preprocess.py       Cleaning, the three equipment tiers, train/test split
src/train.py            3 tiers x 3 estimators, cross-validated
src/evaluate.py         Held-out scoring, screening yield, calibration
src/parsimony.py        How short can the questionnaire get?
src/fairness.py         Subgroup equity audit: does it work for everyone?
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

tests/                  187 tests
scripts/mutation_test.py 30 seeded bugs; run `make mutation` to check them
Makefile                make verify -- rebuild everything and check the report
notebooks/eda.ipynb     Exploratory analysis, with outputs
reports/report.md       Full write-up: method, results, limitations
results/*.json          Every number cited anywhere, machine-readable
figures/*.png           All charts, regenerated by the scripts
tool/index.html         The Triage Dial (self-contained, works offline)
```

## Honesty notes

Three things worth stating up front, developed properly in the
[report](reports/report.md):

1. **The target is self-reported *diagnosis*, not a lab result**, and that
   costs real recall. Measured on NHANES blood work, the card flags 54.3% of
   already-diagnosed cases but only 31.9% of people who have diabetes and were
   never told — the population a screening event most wants to reach. The
   limitation is no longer a suspicion; it is a 22.4-point measurement.

2. **This is a priority ordering, not a diagnosis.** At 20% testing capacity
   it still misses about half of all cases.

3. **Every number in the report is generated by these scripts** and written to
   `results/*.json`. None was typed from memory or estimated.

## License

Code is MIT ([LICENSE](LICENSE)). The dataset is CC BY 4.0 and is not
redistributed here — see attribution above.
