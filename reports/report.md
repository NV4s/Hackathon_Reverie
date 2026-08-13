# Two Questions and a Clipboard

**Triaging diabetes screening when you cannot afford to test everyone**

ReverieHacks 2026 — Datathon track

---

## Summary

Community health organisations run free diabetes screening events with a fixed
number of blood test kits and an open door. When more people show up than there
are kits, someone has to decide who gets tested. That decision is usually made
by queue order.

Using 253,680 CDC survey responses, this project asks how well that decision
can be made with **no clinical equipment at all** — just a volunteer asking
questions at a folding table.

The answer is that it can be made surprisingly well:

| Finding | Number | 95% CI |
|---|---|---|
| Cases found by testing the top-ranked 20% of attendees, no equipment | **49.8%** | 48.7-50.8% |
| How much better that is than testing 20% at random | **2.49x** | — |
| Cases found by a **two-question** form at the same capacity | **47.1%** | 46.0-48.1% |
| Two questions as a share of the full clinical workup's case-finding | **83%** | — |

That last figure is worth stating precisely, because there are two defensible
ways to compute it and they are usually not the same number. Measured by cases
actually found at 20% capacity it is 83.0% (47.1 / 56.7). Measured by ranking
skill above chance it is 83.1%. The two agree here, which is the reason the
claim is made at all — a ratio of ROC-AUCs alone would have been the flattering
metric, and it is not being relied on.

The practical recommendation is a two-question triage that costs nothing, runs
on paper, and finds roughly two and a half times as many cases per test kit as
first-come-first-served.

---

## 1. The problem

**More than 1 in 4 American adults with diabetes does not know they have it.**
The CDC's National Diabetes Statistics Report puts it at 27.6% of adults with
diabetes — **11.0 million people** — undiagnosed as of 2023, out of 40.1
million with the condition ([CDC, National Diabetes Statistics
Report](https://www.cdc.gov/diabetes/php/data-research/index.html)).

Undiagnosed diabetes is not a benign state — it progresses silently toward
retinopathy, kidney disease, neuropathy, and amputation, all of which are
substantially preventable if the condition is caught and managed early.

Finding those people requires testing them, and testing costs money. Free
community screening events exist precisely to reach people outside the
healthcare system, but they are run by nonprofits and volunteer clinics on
donated supplies. Kits are finite.

### Who is affected, and why the usual approach fails them

The data makes the equity problem concrete. Diabetes prevalence by household
income:

| Income band | Prevalence |
|---|---|
| Under $10k | **24.3%** |
| $10-15k | 26.2% |
| $25-35k | 17.4% |
| $50-75k | 12.2% |
| $75k+ | **8.0%** |

Prevalence is three times higher in the poorest band than the richest. And
respondents who reported that in the past year they *needed a doctor but could
not afford one* have higher prevalence than those who could (17.5% vs 13.6%).

The people at highest risk are disproportionately the people least likely to
be sitting in a clinic where a physician would order a test. A screening
programme that waits for them will not find them. One that goes to them, and
spends its limited kits well, might.

---

## 2. The data

**CDC Diabetes Health Indicators** — UCI ML Repository dataset 891
([link](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators),
DOI 10.24432/C53919), derived from the CDC's Behavioral Risk Factor
Surveillance System (BRFSS) 2015 telephone survey.

- 253,680 respondents, 21 features, 1 binary target
- No missing values
- Prevalence: 13.93% (35,346 positive)

### Cleaning, and what did not need cleaning

Honest accounting matters more here than a long cleaning section:

- **No imputation was performed**, because there are no missing values.
- **The `ID` column was dropped.** It is a row identifier, not a feature.
- **24,206 duplicate rows (9.54%) were kept.** They are not data errors. Every
  feature is a coarse category — a 13-band age, a 5-point health rating, a set
  of yes/no answers — so among 253,680 people, identical answer patterns are
  expected. Deleting them would remove real respondents and bias the
  prevalence estimates.
- **No outlier removal.** The only genuinely continuous feature is BMI, whose
  range (12-98) is implausible-looking but medically attainable, and the tree
  models used here are insensitive to it.

### The survey weights are missing, and that matters for some numbers

BRFSS is a complex stratified survey. The CDC publishes raking weights so that
respondents can be projected to the US population, correcting for unequal
selection probability and non-response. **This UCI extract does not include
them**, so every figure here is computed on unweighted respondents.

The consequence is not uniform, and it is worth separating:

- **Ranking is essentially unaffected.** ROC-AUC depends on the order of
  predicted risk within the sample, and the yield curve is a ranking statistic
  too. These are the numbers the recommendation rests on.
- **Population quantities are respondent quantities.** The 13.93% prevalence is
  the share among *respondents*, not a US estimate — the CDC's weighted figure
  is lower. The income gradient in Section 1 is likewise a respondent gradient.
  Both are used qualitatively here, and the direction of those effects is well
  established elsewhere, but the exact percentages should not be quoted as
  national statistics.
- **The tool's tier cutoffs are the real casualty.** `src/export_tool.py`
  assigns priority tiers by cumulative *respondent* share, so "Priority 1 is
  the top 17.4% of people" means the top 17.4% of BRFSS respondents. A site
  whose queue differs from the respondent mix — which it will — should expect
  the tiers to cover different fractions of its own crowd. Since the protocol
  is "work down the list until the kits run out", this affects labelling more
  than behaviour, but it is a real caveat on the tier percentages.

### The limitation that matters most

The target is **self-reported diagnosis**, not a lab result. Anyone who has
diabetes but has never been diagnosed is labelled negative.

That is exactly the population the project wants to find, and the dataset
cannot see them. The consequence is specific and worth stating plainly: this
model ranks people by *probability of having diagnosed diabetes*, and is used
here as a proxy for *probability of having diabetes*. Since undiagnosed cases
skew toward people with poor healthcare access, the model likely
**under**-ranks exactly the population a screening event most wants to reach.
This is a real weakness, it is not fixable with this dataset, and Section 7
describes what would fix it.

---

## 3. Method

### The design decision

Most published work on this dataset asks "what is the highest achievable
accuracy?" and answers it by using all 21 features. That answer is not useful
to a volunteer with a clipboard, because three of those features require a
blood pressure cuff and prior cholesterol lab work.

So the features were grouped by **what it costs a screening site to collect
them** (`src/preprocess.py`):

| Tier | Features | What it takes |
|---|---|---|
| `conversation` | 17 | Questions anyone can answer. No equipment. |
| `plus_scale` | 18 | The above plus BMI — a scale and a tape measure, ~$30. |
| `plus_clinical` | 21 | The above plus blood pressure and cholesterol history — a cuff, and a person who has a regular doctor. |

The question becomes: *what does each piece of equipment actually buy you?*

### Modelling

- **Split:** stratified 80/20, 202,944 train / 50,736 test, `random_state=42`.
  The split is made once on the full frame and columns are subset afterwards,
  so all three tiers are evaluated on exactly the same people.
- **Preprocessing:** ordinal codes with real ordering (age band, income,
  education, self-rated health) are kept as numbers and scaled; binary flags
  pass through untouched. Nothing needs one-hot encoding — every categorical
  here is either binary or a genuinely ordered scale.
- **Models:** logistic regression, random forest, and histogram gradient
  boosting, each fitted at all three tiers (9 combinations).
- **Class imbalance:** at 13.9% prevalence, the linear and forest models use
  balanced class weights; `HistGradientBoostingClassifier` has no
  `class_weight` parameter and is fitted unweighted.

  This asymmetry is a known weakness of the comparison and is stated rather
  than hidden. Two things about it. First, the earlier claim that HGB
  therefore *cannot* be weighted was wrong — it accepts `sample_weight` at
  `fit` time, so the handicap was avoidable. Second, and more importantly,
  class weighting should not help a ranking metric much either way: ROC-AUC is
  invariant to a monotone rescaling of scores, and reweighting mainly moves the
  decision threshold. The practical consequence is that the *margin* between
  HGB and logistic regression (0.7908 vs 0.7819 CV) is not a clean estimate,
  even though the winner is unlikely to change. Nothing in the recommendation
  depends on that margin.
- **Selection metric: ROC-AUC**, chosen deliberately. The deliverable is a
  *ranking* — a site works down a risk-sorted list until the kits run out — so
  what matters is whether higher-risk people sort above lower-risk people, not
  whether a probability crosses 0.5. Accuracy would be actively misleading
  here: predicting "nobody has diabetes" scores 86% accuracy and is worthless.
- **Model selection used 5-fold cross-validation on the training split only.**
  The test set was scored once, after selection was complete.

Histogram gradient boosting won at all three tiers, though the margin over
logistic regression was small (0.7908 vs 0.7819 CV ROC-AUC at the conversation
tier) — worth noting, because the logistic model is far easier to deploy on
paper.

---

## 4. Results

### What each piece of equipment buys

Held-out test set, 50,736 people:

| Tier | Features | ROC-AUC | 95% CI | PR-AUC | Brier |
|---|---|---|---|---|---|
| Conversation only | 17 | 0.7881 | 0.7830-0.7934 | 0.3544 | 0.1038 |
| + scale | 18 | 0.8103 | 0.8055-0.8155 | 0.3954 | 0.1002 |
| + clinical | 21 | **0.8270** | 0.8221-0.8318 | **0.4242** | **0.0974** |

![Equipment gain](../figures/equipment_gain.png)

Intervals are 1,000-sample bootstraps over test rows. Because the tiers are
scored on the same people, the differences between them can be resampled in
pairs, which is far more informative than comparing overlapping intervals:

| Comparison | Difference | 95% CI | Established? |
|---|---|---|---|
| + scale − conversation | +0.0222 | +0.0196 to +0.0247 | yes |
| + clinical − + scale | +0.0167 | +0.0145 to +0.0187 | yes |
| + clinical − conversation | +0.0389 | +0.0356 to +0.0419 | yes |

All three intervals exclude zero, so the ordering of the tiers is real and the
equipment recommendation in Section 6 rests on differences the data supports.

Measured against the 0.5 floor of random ranking, the conversation-only model
retains **88%** of the full clinical model's ranking skill. A $30 scale closes
57% of the remaining gap.

### What that means in test kits

ROC-AUC is not a unit any programme manager works in. The screening yield
curve converts it into one: sort attendees by predicted risk, test down the
list until the kits run out, count the cases found.

![Screening yield](../figures/screening_yield.png)

At **20% testing capacity** (100 kits, 500 attendees):

| Tier | Cases found | Share of all cases | Positive rate among tested | Lift vs random |
|---|---|---|---|---|
| Conversation only | 3,517 | 49.8% | 34.7% | **2.49x** |
| + scale | 3,808 | 53.9% | 37.5% | 2.69x |
| + clinical | 4,006 | 56.7% | 39.5% | 2.83x |

A volunteer with no equipment finds **88% as many cases as a full clinical
workup would** (49.8 vs 56.7). Roughly 1 in 3 kits spent under the
conversation-only ranking returns a positive result, against 1 in 7 under
random allocation.

Note that this 88% and the 88% in the previous section are different
quantities that happen to coincide: this one is a ratio of cases found, the
earlier one a ratio of ranking skill above chance. Both are reported because
neither alone would be persuasive.

### Which questions carry the model

![Permutation importance](../figures/permutation_importance.png)

Permutation importance was used rather than any built-in impurity measure, and
computed on held-out data. Two questions dominate so completely that the other
fifteen are nearly flat.

### How short can the questionnaire get?

That imbalance invited a direct test (`src/parsimony.py`): build the
questionnaire up one question at a time, always adding whichever remaining
question helps most.

**Methodology note:** question selection used 3-fold cross-validated ROC-AUC on
the **training split only**. Running the greedy search against the test set
would let the selection procedure peek at held-out data and overstate how well
the short form generalises. Each short form was then refitted with the same
estimator configuration `train.py` uses and scored once on the test set — the
lighter model used during the search decides only the *order* questions are
added, never a reported number. Without that, the short-form AUCs and the
clinical AUC they are divided by would come from different models, and the
ratio would silently conflate "fewer questions" with "different
hyperparameters".

![Parsimony](../figures/parsimony.png)

| Questions | Added | Test ROC-AUC | 95% CI | Cases found at 20% capacity |
|---|---|---|---|---|
| 1 | Self-rated general health | 0.7293 | 0.7235-0.7353 | 44.4% |
| 2 | + Age band | **0.7716** | 0.7663-0.7770 | **47.1%** |
| 3 | + Heart disease history | 0.7754 | 0.7703-0.7809 | 47.5% |
| 4 | + Difficulty walking | 0.7785 | 0.7731-0.7835 | 48.4% |
| 5 | + Heavy alcohol use | 0.7808 | 0.7755-0.7861 | 48.6% |
| 8 | + Smoking | 0.7855 | 0.7805-0.7908 | 49.6% |

The second question is where almost everything happens. Adding age is worth
**+0.0423** AUC; every question after it buys between +0.0002 and +0.0038,
each comfortably inside the ±0.005 width of its own interval.

**Two questions reach 83% of a full 21-feature clinical workup**, by both
measures — 83.1% of ranking skill above chance, and 83.0% of the cases the
clinical model finds at the same testing capacity. Those questions are:

1. *"Would you say that in general your health is excellent, very good, good, fair, or poor?"*
2. *"Which age band are you in?"*

The first alone separates the population 15-fold — prevalence runs from 2.5%
among people answering *excellent* to 37.9% among those answering *poor*.

**Why two, and not the number the rule picks.** A stopping rule was declared
before scoring: take the shortest questionnaire whose cross-validated AUC comes
within 0.005 of the best observed. Applied to the training-split curve, that
rule selects **five** questions, not two.

Two is therefore a deployment judgment, not a statistical one, and it is
reported as such. The case for it is that questions three through five buy
about +0.009 AUC and 1.5 percentage points of case-finding between them, while
roughly tripling the length of the form a volunteer administers to every person
in a queue. A site that can afford five questions should ask five; the argument
of this report is that a site that can afford only two is not thereby excluded
from doing something useful.

### Does the lift survive a real screening queue?

This is the most serious threat to the headline number, so it gets its own
experiment rather than a caveat.

Every figure above is computed on a random 20% of a national telephone survey.
The people who actually queue at a free screening event are not a random draw
from America — they are older, poorer, sicker, and less likely to have a regular
doctor. Lift over random depends on how much the ranked population *varies*, so
compressing that variation should shrink it.

It does. Re-scoring the conversation-tier model on subgroups that stand in for
plausible screening-event crowds:

| Who is in the queue | n | Prevalence | AUC | Cases found at 20% | Lift |
|---|---|---|---|---|---|
| Whole test set (the headline) | 50,736 | 13.9% | 0.7881 | 49.8% | **2.49x** |
| No health coverage | 2,503 | 11.3% | 0.8134 | 53.5% | 2.68x |
| Could not afford a doctor | 4,180 | 17.1% | 0.7628 | 43.6% | 2.18x |
| Aged 50 or over | 35,887 | 17.5% | 0.7485 | 43.1% | 2.15x |
| Household income under $25k | 11,418 | 22.7% | 0.7318 | 37.9% | 1.89x |
| Aged 50+ **and** under $25k | 8,634 | 26.5% | 0.6916 | 34.1% | **1.71x** |

**The headline 2.49x is optimistic for a real event.** In the most compressed
realistic crowd — an older, low-income neighbourhood — it falls to 1.71x, a
third lower. Any programme planning against this should use the number for the
population it actually serves, not the national figure.

What survives is the conclusion. Even at 1.71x, a site testing 20% of its queue
finds 34.1% of the cases present instead of 20%, at no equipment cost. The
method degrades gracefully rather than collapsing, and it never drops below
random in any subgroup tested.

There is a second, quieter reading of the same table. The subgroup where the
model does *best* — people with no health coverage, 2.68x — is the group least
likely to be diagnosed through ordinary care. That is a favourable accident for
a tool aimed at exactly them.

### Does the result depend on repeated answer patterns?

Section 2 keeps 24,206 duplicate answer patterns on the grounds that they are
real respondents. A fair objection is that a random split lets the same pattern
land in both train and test, so a model could memorise rather than generalise.

Refitting on a split where no answer pattern straddles the boundary:

| Tier | Standard split | Deduplicated split | Difference |
|---|---|---|---|
| Conversation only | 0.7881 | 0.7775 | −0.0106 |
| + scale | 0.8103 | 0.8030 | −0.0073 |
| + clinical | 0.8270 | 0.8189 | −0.0081 |

There is mild optimism — about one AUC point — so the headline figures should
be read as very slightly favourable. The tier ordering and the size of the gaps
between tiers both survive (+0.0255 and +0.0159 deduplicated, against +0.0222
and +0.0167), so the equipment conclusion does not depend on the duplicates.

### Calibration

![Calibration](../figures/calibration.png)

The predicted probabilities track observed rates closely across the range,
which is what makes it defensible to show a person a risk number rather than
just a rank.

---

## 5. Interpreting this honestly

Four things this analysis does **not** show, stated because a screening
programme acting on it needs to know them:

1. **This is not a diagnosis, and not a substitute for one.** The output is a
   priority ordering for who gets a test. Everyone flagged still needs the
   actual test; everyone not flagged can still have diabetes. At 20% capacity
   the conversation model misses half of all cases.

2. **Correlation is doing the work, not causation.** Self-rated health is a
   powerful *predictor* of diabetes. It is not a *cause*, and improving how
   people rate their health would not reduce diabetes.

3. **The age curve dips after 74**, from 21.9% in the 70-74 band to 18.5% at
   80+. The most likely explanation is survivorship — people with long-standing
   diabetes are less likely to reach 80 and answer a phone survey. A model
   learns "80+ is lower risk," which is true of *survey respondents* and
   misleading about *people*.

   **This one is corrected rather than just noted.** `src/export_tool.py`
   applies a survivorship floor: the oldest band inherits the score of the band
   below it whenever the raw estimate would be lower. Four of the 65 cells are
   affected — the shipped tool would otherwise have scored a person in poor
   health aged 80+ at 0.339, below the 0.414 it gives the same person five
   years younger. The tool shows the adjustment and the unadjusted figure side
   by side rather than hiding the intervention.

4. **The target is diagnosed diabetes.** As described in Section 2, this
   probably biases the model against the hardest-to-reach population.

5. **The order of questions three to eight is not a finding.** Greedy selection
   picks whichever candidate scores highest, and after the second question the
   candidates are separated by less than the noise in a 3-fold cross-validation.
   Under a different seed that order would very likely change. Only the first
   two positions are stable enough to describe as a result.

6. **The decision to look for a short form came from a held-out statistic.**
   Permutation importance was computed on the test set, and its lopsidedness is
   what prompted the parsimony analysis. The search itself is train-only and
   the reported numbers are honest, but the *choice to run it* was informed by
   held-out data. A stricter design would have computed that importance on a
   validation fold carved out of training.

7. **The instrument is gameable, and it rations something people want.** The
   strongest predictor is self-rated health — unverifiable, and asked of people
   standing in a queue for a scarce free test. At a recurring event, attendees
   will work out that answering *poor* moves them up the list. At that point
   `GenHlth` stops measuring health and starts measuring who has learned how
   the system works, which will not be distributed evenly.

   This is a genuine design weakness, not a hypothetical. Three mitigations
   worth taking: ask the question before explaining the protocol; treat the
   ordering as advisory for volunteers rather than a visible score; and monitor
   the answer distribution across events, since a queue that becomes uniformly
   *poor* is the signal that the instrument has stopped working. None of these
   fully solve it. Any triage tool that rations a desirable good has this
   problem, and it should be planned for rather than discovered.

There is also a fairness consideration in using income and education as
predictors. They carry real signal, but a system that routes scarce resources
using socioeconomic variables deserves scrutiny. The two-question short form
sidesteps this: **it uses neither.**

---

## 6. The recommendation

A two-tier protocol, deployable on paper:

**Tier 1 — the two-question triage (default).** Ask self-rated health and age
band. Score with the published lookup table. Test in descending score order.
Costs nothing, requires no device, works during a power cut, and finds 83% of
the cases a full clinical workup would find at the same capacity.

**Tier 1b — five questions if the queue allows.** The pre-declared stopping
rule prefers five (adding heart-disease history, difficulty walking, and heavy
alcohol use), worth about +0.009 AUC over two. Worth asking when there is time;
not worth abandoning the protocol over when there is not.

**Tier 2 — add a scale if one is available.** BMI is the single highest-value
piece of equipment at roughly $30, worth more than the blood pressure cuff and
the cholesterol history combined (+0.0222 ROC-AUC, 95% CI +0.0196 to +0.0247,
against +0.0167, CI +0.0145 to +0.0187). Both intervals exclude zero, so this
ranking is established rather than asserted.

**What not to buy.** The full clinical tier adds 0.0167 ROC-AUC over the scale
tier and requires both a BP cuff and the attendee knowing their cholesterol
history — which in practice selects for people who already have a regular
doctor, i.e. the people least likely to be undiagnosed. For a mobile screening
programme this is a poor use of budget.

---

## 7. Sustainability and scale

**Running cost after the hackathon: effectively zero.** The two-question form
is a lookup table that fits on an index card. There is no server, no API key,
and no inference cost. The interactive tool is a single static HTML file with
the model coefficients embedded — it can be emailed, hosted on any static
host, or run offline from a USB stick, which matters for screening events in
places without reliable connectivity.

**Maintenance** is one retraining run when the CDC publishes a new BRFSS wave,
which is annual. The whole pipeline is four scripts and reruns in about six
minutes.

**Path to scale.** The method transfers to any screening programme that
triages a queue under a fixed testing budget — hypertension, hepatitis C,
tuberculosis contact tracing — because the constraint being modelled is
"limited kits, unlimited queue," not anything diabetes-specific. What would
need redoing per condition is the tiering of features by collection cost.

**Responsible deployment.** Three conditions this should ship with: the tool
states it is not a diagnosis; the oldest age band is floored rather than
trusted; and the short form deliberately excludes income and education, so
scarce public health resources are not allocated on socioeconomic proxies.

**What would make it materially better.** Validation against a dataset with
*measured* HbA1c rather than self-reported diagnosis — NHANES is the obvious
candidate, since it includes lab values for participants regardless of whether
they had ever been diagnosed. That would directly address the largest
limitation in Section 2, and it is the next thing worth doing.

---

## 8. Reproducing this

```bash
pip install -r requirements.txt
python src/fetch_data.py    # downloads from UCI, verifies row/column counts
python src/train.py         # 9 model fits, 5-fold CV        (~2.5 min)
python src/evaluate.py      # held-out scoring + 4 figures   (~20 s)
python src/parsimony.py     # greedy question selection      (~3 min)
```

All randomness is seeded (`random_state=42`). Every number in this report is
produced by these scripts and written to `results/*.json`; none was typed from
memory or estimated.

---

## Data attribution

CDC Diabetes Health Indicators, UCI Machine Learning Repository (dataset 891),
DOI [10.24432/C53919](https://doi.org/10.24432/C53919). Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived from the
CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015.
