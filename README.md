# Two Questions and a Clipboard

**Triaging diabetes screening when you cannot afford to test everyone**

ReverieHacks 2026 — Datathon track

[Interactive screening tool](https://claude.ai/code/artifact/6eb6198f-102e-49d5-b37b-8a86f0b99fa2) ·
[Full report](reports/report.md) ·
[EDA notebook](notebooks/eda.ipynb)

---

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

## The dataset

**CDC Diabetes Health Indicators** — UCI Machine Learning Repository, dataset 891

- **Source:** https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
- **Kaggle mirror:** https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
- **DOI:** [10.24432/C53919](https://doi.org/10.24432/C53919)
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Origin:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015
- **Size:** 253,680 respondents, 21 features, binary target (13.93% prevalence)

The data is **not committed to this repository**. `src/fetch_data.py` downloads
it from UCI and verifies the row and column counts before writing it, so
provenance is unambiguous.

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
make pipeline   # download the data and run the whole analysis (~10 min)
```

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
python src/build_tool.py     # inject it into the screening tool     (instant)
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
and **156 tests** in about 9 seconds.

The suite is not decorative, and you do not have to take that on trust:

```bash
make mutation              # ~4 minutes
```

That seeds **24 deliberate bugs** into `src/`, one at a time, and reports
whether any test noticed. All 24 are caught — but the harness splits that
total rather than leaving one flattering number to do the work:

- **14 change what the code computes.** The risk ranking reversed, a feature
  left untyped so `ColumnTransformer` silently drops it, an off-by-one in
  cases-found, the checksum check disabled, the atomic write broken, the
  bootstrap interval quietly narrowed, the search estimator swapped in where
  the production one belongs, a model scored at a capacity the guideline
  never spends. Catching these is behavioural coverage.
- **10 change a pinned constant** — the seed, the split ratio, the confidence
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
src/stats.py            Bootstrap confidence intervals
src/tune.py             Hyperparameter search (result: tuning gains nothing)
src/receipt.py          Verification receipt printed by `make verify`
src/export_tool.py      Export the 2-question model as a 65-cell lookup table
src/build_tool.py       Inject that table into the tool
src/tool_template.html  Source for the screening tool

tests/                  156 tests
scripts/mutation_test.py 24 seeded bugs; run `make mutation` to check them
Makefile                make verify -- rebuild everything and check the report
notebooks/eda.ipynb     Exploratory analysis, with outputs
reports/report.md       Full write-up: method, results, limitations
results/*.json          Every number cited anywhere, machine-readable
figures/*.png           All charts, regenerated by the scripts
tool/index.html         The screening tool (self-contained, works offline)
```

## Honesty notes

Three things worth stating up front, developed properly in the
[report](reports/report.md):

1. **The target is self-reported *diagnosis*, not a lab result.** People who
   have diabetes but were never told are labelled negative. They skew toward
   those with the least access to care — so this model likely under-ranks the
   very population a screening event exists to reach. This is the largest
   limitation and it is not fixable with this dataset.

2. **This is a priority ordering, not a diagnosis.** At 20% testing capacity
   it still misses about half of all cases.

3. **Every number in the report is generated by these scripts** and written to
   `results/*.json`. None was typed from memory or estimated.

## License

Code is MIT ([LICENSE](LICENSE)). The dataset is CC BY 4.0 and is not
redistributed here — see attribution above.
