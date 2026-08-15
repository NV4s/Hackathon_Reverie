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

The comparison that matters most is not against chance, though. It is against
the rule a clinic would apply instead. The current
[USPSTF recommendation](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/screening-for-prediabetes-and-type-2-diabetes)
— screen adults 35-69 with BMI ≥ 25 — flags **50.0%** of the queue to find
**59.3%** of cases. Two spoken questions, given exactly the same number of
kits and no scale, find **84.4%**.

The practical recommendation is a two-question triage that costs nothing, runs
on paper, finds roughly two and a half times as many cases per test kit as
first-come-first-served, and beats the standing clinical guideline at the same
budget while needing less equipment than it does.

### Checked against blood, including where it fails

Everything above is measured on a survey where diabetes is *self-reported*. To
test whether that matters, the finished card was applied unchanged to **NHANES**
— an in-person examination survey that draws blood — across three cycles and
16,373 examined adults.

It transfers. Against a laboratory HbA1c ≥ 6.5% the card scores **0.7783**
ROC-AUC and finds **48.2%** of confirmed cases at 20% capacity, 2.41× what
queue order returns. Per cycle the figure is flat across 2013–2018.

It also has a real hole, and this is the finding the report would most want a
reader to take away. Of 2,042 people whose blood said diabetes, **493 had never
been told**. At 20% capacity the card flags 54.3% of the already-diagnosed and
only **31.9%** of those never told — a 22.4-point gap, in precisely the group a
free screening event exists to reach. Section 2 predicted this from the shape
of the training label; Section 4 measures it.

The tool remains worth deploying — 31.9% still beats the 20% that queue order
would reach — but a site whose purpose is finding undiagnosed cases should plan
against a 1.6× lift, not 2.5×.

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
This is a real weakness and it is not fixable *with this dataset*.

It is, however, measurable with a different one. Section 4 applies the shipped
card to NHANES, an examination survey that draws blood, and the fear turns out
to be justified: at 20% capacity the card flags **54.3%** of people whose
diabetes was already diagnosed but only **31.9%** of those whose blood says
diabetes and who had never been told. That is the single most important number
in this report, and it is a mark against the method rather than for it.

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

### Were the hyperparameters just guessed?

Originally, yes. The first version of this project used near-defaults with two
hand-picked values, and "why `max_iter=300, learning_rate=0.06`?" had no better
answer than "they looked reasonable." That is not good enough, so `src/tune.py`
runs a proper randomised search — 24 candidates over five hyperparameters,
scored by 3-fold cross-validated ROC-AUC on the training split only.

| Tier | Hand-picked | Best of 24 candidates | Gain |
|---|---|---|---|
| Conversation | 0.7902 | 0.7906 | +0.0004 |
| + scale | 0.8144 | 0.8147 | +0.0003 |
| + clinical | 0.8299 | 0.8303 | +0.0004 |

**Tuning buys essentially nothing** — four ten-thousandths of an AUC point,
against a bootstrap interval roughly ±0.005 wide. This is a negative result and
it is reported as one. It also settles a real question: with the search run and
the gain measured, keeping the simpler hand-picked configuration is now a
defensible choice rather than an unexamined one, and adopting the tuned values
would churn every published number in this report for a difference no reader
could detect.

The wider lesson is that this problem is signal-limited, not model-limited.
Gradient boosting on 21 coarse survey features is already at the ceiling those
features support; the leverage is in *which* features a screening site can
afford to collect, which is what the rest of this report is about.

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

| Tier | Cases found | Share of all cases | 95% CI | Positive rate among tested | Lift vs random |
|---|---|---|---|---|---|
| Conversation only | 3,517 | 49.8% | 48.7-50.8% | 34.7% | **2.49x** |
| + scale | 3,808 | 53.9% | 52.8-55.0% | 37.5% | 2.69x |
| + clinical | 4,006 | 56.7% | 55.6-57.7% | 39.5% | 2.83x |

A volunteer with no equipment finds **88% as many cases as a full clinical
workup would** (49.8 vs 56.7). Roughly 1 in 3 kits spent under the
conversation-only ranking returns a positive result, against 1 in 7 under
random allocation.

Note that this 88% and the 88% in the previous section are different
quantities that happen to coincide: this one is a ratio of cases found, the
earlier one a ratio of ranking skill above chance. Both are reported because
neither alone would be persuasive.

### The same result in the unit a budget is written in

Programmes do not buy AUC. They buy test kits, and the question a director has
to answer is how many kits it takes to find one undiagnosed person.

| Allocation | Kits per case found |
|---|---|
| First come, first served | **7.18** |
| Conversation only, top 20% | **2.89** |
| + scale | 2.66 |
| + clinical | 2.53 |

At a fixed budget, asking two questions and sorting the queue finds a case for
**roughly 40% of the kits** that first-come-first-served spends. Put the other
way round, the same box of kits reaches about two and a half times as many
undiagnosed people.

This is deliberately left as a ratio rather than converted to dollars.
Point-of-care HbA1c pricing varies by an order of magnitude between donated
supplies, bulk nonprofit purchasing, and retail, so any single dollar figure
would be more precise than it is true. Multiply by whatever a kit actually
costs your programme and the answer is exact for you.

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

### Does it hold up against an actual blood test?

Every number so far is measured on held-out rows of BRFSS 2015. Same survey,
same year, same sampling frame, and — critically — the same self-reported
label. Two questions remain open, and the second is the one that matters:

1. Does the card work on people it was not sampled alongside?
2. Does it work against *diabetes*, or only against *having been told you have
   diabetes*?

NHANES answers both. It is an in-person examination survey rather than a
telephone one, and it draws blood, so every examined adult carries a laboratory
glycohemoglobin. HbA1c ≥ 6.5% is the American Diabetes Association's diagnostic
threshold and it does not care whether anyone was ever told.

The 65-cell card from `results/lookup_table.json` — survivorship floor included
— was applied **by lookup, with nothing refitted**, to 16,373 examined adults
across three cycles. Refitting on NHANES would have measured a model nobody
deploys.

| Scored against | n | Cases | ROC-AUC | 95% CI | Found at 20% |
|---|---|---|---|---|---|
| Self-reported diagnosis | 16,373 | 2,398 | 0.8023 | 0.7938–0.8113 | 51.1% |
| **Laboratory HbA1c ≥ 6.5%** | 16,373 | 2,042 | **0.7783** | 0.7689–0.7871 | **48.2%** |

Both intervals exclude chance by a wide margin. The transfer figure of 0.8023
is, if anything, slightly *above* what the card scores on held-out BRFSS rows,
so nothing about it was specific to the survey it was built on. Against the lab
outcome it gives up about 0.024 AUC — real, but small enough that the
operational claim survives: 48.2% of laboratory-confirmed cases found by
testing a fifth of the queue, 2.41× what queue order would return.

Per cycle, on the lab outcome:

| Cycle | n | Prevalence | ROC-AUC | Found at 20% |
|---|---|---|---|---|
| 2013–2014 | 5,686 | 10.5% | 0.7729 | 48.2% |
| 2015–2016 | 5,432 | 12.8% | 0.7890 | 50.3% |
| 2017–2018 | 5,255 | 14.2% | 0.7696 | 45.0% |

Measured prevalence climbs across the decade, which is consistent with the
national trend, and the card's ranking skill is flat across all three. This is
not one lucky snapshot.

### The undiagnosed, measured at last

Section 2 declared that the model probably under-ranks people who have diabetes
and have never been told, because the training label rewarded it for finding
people who had already been through a clinic. That was an argument from first
principles. NHANES can settle it, because it knows both things: what the blood
says, and whether a doctor ever said it.

Of the 2,042 people whose blood said diabetes, **493 had never been told**.

At 20% capacity the card flags:

| Group | n | Flagged |
|---|---|---|
| Blood says diabetes, already diagnosed | 1,549 | **54.3%** |
| Blood says diabetes, never told | 493 | **31.9%** |

A 22.4-point gap. The AUC separating diagnosed from undiagnosed *within* the
lab-positive group is 0.655 — well above the 0.50 that would mean the card
cannot tell them apart. The declared limitation is real, and it is larger than
comfortable.

Three things follow, and none of them are that the tool should be discarded:

**It is still better than the alternative for this group.** 31.9% against the
20% that queue order reaches is a lift of 1.6×. The people a screening event
most wants to find are still found more often with the card than without it.

**The headline number is not the number to plan against.** A site whose purpose
is finding undiagnosed cases specifically should expect roughly 1.6×, not the
2.5× that the top-line figure implies. Section 6 states this in the
recommendation rather than leaving it here.

**It is a ceiling imposed by the label, not by the method.** The card is a good
detector of *what a diagnosed case looks like*. Undiagnosed cases differ from
diagnosed ones partly because they are earlier and milder, and partly because
their owners have less contact with health care — which is the same access
gradient the model reads as protective. Training on a lab-confirmed outcome
would attack this directly, and Section 7 says what that would take.

![External validation](../figures/external_validation.png)

### Against the rule a clinic would use instead

Comparing against random allocation is the easy comparison, and on its own it is
not the honest one. A screening site deciding who to test today does not roll
dice — it applies a guideline. The relevant question is whether a model beats
the guideline, so `src/baselines.py` implements three real ones exactly and
scores them on the same held-out people.

The comparison is made at **matched capacity**. A threshold rule flags whatever
share of the queue it flags; asking how it compares to a model running at some
other capacity would be meaningless. So each rule's own selection rate becomes
the budget the model is handed.

![Baselines](../figures/baselines.png)

| Rule | Needs | Flags | Cases found | Two questions, same budget | All 17, same budget |
|---|---|---|---|---|---|
| [USPSTF 2021](https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/screening-for-prediabetes-and-type-2-diabetes) — age 35-69, BMI≥25 | a scale | 50.0% | 59.3% | **84.4%** | 85.9% |
| USPSTF 2015 — age 40-69, BMI≥25 | a scale | 46.1% | 57.3% | **81.1%** | 83.3% |
| Age 45 or over | nothing | 78.4% | 93.5% | **97.5%** | 98.1% |

**The current USPSTF recommendation spends half its kits to find 59.3% of
cases. Two spoken questions, spending exactly the same number of kits, find
84.4%** — twenty-five percentage points more, without the scale the guideline
requires.

This is the result that makes the project worth something. The guideline is not
a bad rule; it is a *blunt* one, because a fixed threshold cannot rank. It sorts
the queue into two buckets and treats everyone inside the larger bucket
identically, so half the queue is flagged and the kits are spent on whoever
reaches the table first — which is the problem this project started from.

Two caveats. USPSTF's criteria are written to decide *whether a person should
ever be screened*, not to ration a same-day queue, so this compares them at a
job they were not designed for — but it is the job screening events actually
face. And the "age 45 or over" rule flags 78.4% of the queue, which is barely a
triage at all: it is included to show that a rule can post a high case-finding
rate simply by testing nearly everyone, which is exactly what a capacity-limited
site cannot do.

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

### Does it work equally well for everyone?

A tool that ranks well on average can still fail a subgroup, and the failure
mode here is concrete: if the queue reaches a smaller share of the diabetic
people in one group than another, that group gets fewer kits for the same
underlying need. Average AUC cannot see that, so `src/fairness.py` measures it
directly at the 20% operating threshold.

**The audit is run on the card that ships**, not on the richer model. Scores are
read out of the published lookup table by (self-rated health, age band), so the
survivorship floor is included and the number audited is the number a volunteer
would actually write down. Auditing the 17-question model would have examined
something no site will run; those figures are kept as a reference line below.

![Fairness](../figures/fairness.png)

Every group the audit examines is listed. Nothing is dropped for being
inconvenient or uninteresting.

| Group | n | Prevalence | AUC | Cases reached | Calibration gap |
|---|---|---|---|---|---|
| **Access to care** | | | | | |
| Has coverage | 48,233 | 14.1% | 0.7698 | 50.0% | +0.0022 |
| No coverage | 2,503 | 11.3% | 0.7905 | **42.2%** | +0.0102 |
| Could not afford a doctor | 4,180 | 17.1% | 0.7476 | 57.5% | +0.0012 |
| **Household income** | | | | | |
| Under $25k | 11,418 | 22.7% | 0.7062 | 62.2% | −0.0172 |
| $25k-50k | 12,455 | 15.5% | 0.7396 | 49.7% | +0.0056 |
| Over $50k | 26,863 | 9.5% | 0.7809 | 37.0% | +0.0097 |
| **Age** | | | | | |
| 18-44 | 10,962 | 4.2% | 0.7952 | **5.7%** | −0.0026 |
| 45-64 | 21,855 | 13.5% | 0.7662 | 40.9% | −0.0000 |
| 65+ | 17,919 | 20.5% | 0.6827 | 62.2% | +0.0091 |
| **Sex** | | | | | |
| Female | 28,531 | 12.9% | 0.7737 | 50.8% | +0.0143 |
| Male | 22,205 | 15.2% | 0.7692 | 48.5% | −0.0124 |
| **Education** | | | | | |
| High school or less | 15,225 | 19.3% | 0.7303 | 57.0% | −0.0082 |
| Some college or more | 35,511 | 11.6% | 0.7794 | 44.4% | +0.0073 |

Four things to take from this.

**Calibration is acceptable but not flawless.** Gaps run to −0.0172 for the
poorest band and +0.0143 for women — the card slightly understates risk for
low-income attendees and slightly overstates it for women. On the 17-question
model the same gaps are all inside ±0.006, so this is a cost of the short form
rather than a flaw in the approach. It is small enough not to reorder the queue
much and large enough to state.

**Most of the recall spread is the tool working correctly.** Reaching 62.2% of
cases in the poorest band and 37.0% in the richest is not a malfunction; it is
scarce kits following need, which is the entire point. Reading a large recall
gap as automatic unfairness would be the wrong inference here.

**One gap is a genuine problem.** People with **no health coverage are reached
at 42.2% against 50.0% for the insured** — the wrong direction for the group
least likely to be diagnosed anywhere else. The mechanism is visible in the same
row: their *measured* prevalence is 11.3%, below the 14.1% of the insured, which
is not credible as a statement about disease and is very credible as a statement
about diagnosis. This is the self-report limitation from Section 2, showing up
as a measurable equity cost rather than a caveat. A site serving a largely
uninsured population should treat the ranking as a starting point and lower its
threshold accordingly.

**Under-45s are effectively invisible**, reached at 5.7%. Early-onset type 2
diabetes is rising, and this instrument will not find it. That is a hard boundary
on where the tool should be deployed, and it is carried into the recommendation
in Section 6 rather than left here as a footnote.

Two questions cost something in equity terms, and it is visible in the reference
comparison. On the 17-question model the access-to-care recall gap is 0.203 and
the age gap 0.494; on the shipped card they are 0.153 and 0.565. The short form
narrows the insurance gap and widens the age gap, because with only age and
self-rated health to work with, age does more of the ranking. Both sets of
figures are in `results/fairness.json`.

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

**Who this should not be used on.** The audit in Section 4 found the
instrument reaches only 7.6% of diabetes cases among 18-44 year olds. Early-onset
type 2 diabetes is rising, and this tool will not find it: at a young-adult
event it is close to useless and should not be presented otherwise. The
recommendation above applies to general-population and older adult events. A
site screening under-45s specifically should test on capacity alone, or use a
rule built for that population.

**What to expect, honestly, for undiagnosed people.** The headline 2.5× lift is
measured against a self-reported label, which means it largely describes how
well the tool re-finds people who already know. Validated against NHANES blood
work, the lift among people who have diabetes and have never been told is
**about 1.6×** — 31.9% flagged at 20% capacity, against the 20% queue order
would reach. That is still worth having, and it is the number a programme whose
stated purpose is *finding undiagnosed cases* should write into its plan. A
site that budgets against 2.5× for that population will be disappointed.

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

### Who maintains it

The repository owner, [github.com/NV4s](https://github.com/NV4s), maintains it,
and the maintenance burden is deliberately small enough for one person to carry
indefinitely.

The only recurring task is retraining when the CDC publishes a new BRFSS wave.
That is *not* currently one command, and it would be dishonest to imply it is:
`src/fetch_data.py` is pinned to a checksummed 2015 extract and will refuse a
different file by design, which is the right behaviour for reproducing this
report and the wrong behaviour for ingesting 2024 data. Adopting a new wave
means repointing the URL, re-pinning the checksum, remapping any renamed
columns, and rerunning `make verify` to see which published figures moved. Call
it an afternoon, once a year, for someone who reads Python. There is no infrastructure to keep
alive between those runs, no dependency that expires, and no cost that accrues
while nobody is using it. A project that costs nothing to leave alone is a
project that survives its author losing interest, which is the honest failure
mode for most hackathon code.

If the repository is abandoned entirely, the printed card still works. That is
the point of shipping a lookup table instead of a model.

### Who it should be handed to

This has no partner organisation. Claiming one would be easy and false, so:
the realistic handoff targets are named as targets, not relationships.

The natural home is the free and charitable clinic sector — organisations
already running walk-in screening events on donated supplies, for whom the
constraint this project models is a weekly reality rather than a hypothetical.
[NACHC](https://www.nachc.org), the National Association of Community Health
Centers, is the umbrella body for federally qualified health centres in the US
and the most credible single point of contact; state primary care associations
and individual free clinic networks are the more likely first adopters, because
a single site can try the card at one event without anyone's permission.

What such an organisation would need beyond what exists today: the card
translated into the languages their sites actually operate in, a one-page
volunteer script, and a way to report back what the observed positive rate was
so the model can be checked against reality rather than against BRFSS.

**Licence for the card.** The code is MIT and the dataset is CC BY 4.0. The
lookup table and the printable card derived from it may be reproduced,
translated, and modified by anyone, for any purpose, provided the CDC/BRFSS
attribution in Section 9 travels with it and the "not a diagnosis" warning is
not removed. No permission needs to be sought and no notification is required.

### Path to scale

The method transfers to any screening programme that triages a queue under a
fixed testing budget — hypertension, hepatitis C, tuberculosis contact tracing
— because the constraint being modelled is "limited kits, unlimited queue,"
not anything diabetes-specific. What needs redoing per condition is the tiering
of features by collection cost, which is the analysis in Section 3 and takes an
afternoon given a suitable survey.

Scaling *this* instrument is mostly a distribution problem rather than a
technical one. The marginal cost of the ten-thousandth site is a photocopy.

### Responsible deployment

Four conditions this ships with, all of them implemented rather than
aspirational:

1. The tool states plainly that it is not a diagnosis.
2. The oldest age band is floored rather than trusted (Section 5, item 3), and
   the adjustment is disclosed in the interface.
3. The two-question short form excludes income and education, so scarce public
   health resources are not allocated on socioeconomic proxies.
4. The fairness audit in Section 4 is part of the pipeline, not a one-off, so a
   future retrain that introduces a subgroup gap will surface it.

### What would make it materially better

The obvious next step in an earlier draft of this report was *validation
against measured HbA1c*. That has now been done — Section 4 — and the result
was not flattering: the card reaches 31.9% of undiagnosed cases against 54.3%
of diagnosed ones. Validating told us the size of the problem. It did not fix
it.

Fixing it means **training** on a lab-confirmed outcome, not merely testing
against one. NHANES supports that in principle, and the harmonisation code in
`src/external_validation.py` already maps its variables onto the BRFSS
encoding. Two things stand in the way, and both are real:

- **Sample size.** 16,373 examined adults with an HbA1c, against 253,680 BRFSS
  respondents. The two-question card would survive that; the 21-question model
  probably would not, and the equipment-tier comparison would lose most of its
  resolution.
- **Survey weights.** NHANES has a complex multi-stage design with its own
  weights, and the fasting subsample carries a different weight again. Ignoring
  them is defensible for a ranking on BRFSS; it is much less defensible on
  NHANES, where the subsample is deliberately not self-weighting.

The honest version is a hybrid: train on BRFSS for resolution, then recalibrate
the tier cutoffs against NHANES so the priority bands mean what they claim for
undiagnosed people specifically. That is a real project rather than a tweak to
this one, but it is now a well-specified one, which it was not before.

Beyond that, the thing that would help most is not more data but a partner: a
screening programme willing to record what the card said, what the test found,
and how long the queue actually was. Every number in this report is
retrospective. None of it has met a folding table.

---

## 8. Reproducing this

One command checks the whole claim:

```bash
make verify
```

That deletes every generated file — data, figures, results, the tool — rebuilds
them from nothing, runs the linters and the test suite, and prints a receipt
listing each artifact, the checksum of the downloaded data, and **every
statistic quoted in this report rebuilt from `results/*.json`**. It exits
non-zero if any figure in the prose no longer matches the file it came from.

The individual steps, if you would rather watch them:

```bash
pip install -r requirements.txt
python src/fetch_data.py    # download from UCI, verify checksum   (~10 s)
python src/fetch_external.py # download 3 NHANES cycles            (~40 s)
python src/train.py         # 9 model fits, 5-fold CV              (~2.5 min)
python src/evaluate.py      # held-out scoring, CIs, 4 figures     (~1 min)
python src/parsimony.py     # greedy question selection            (~3 min)
python src/fairness.py      # subgroup equity audit                (~30 s)
python src/baselines.py     # head-to-head against USPSTF          (~30 s)
python src/export_tool.py   # build the 65-cell lookup table       (~10 s)
python src/export_model.py  # export the 21-question model to JSON (~20 s)
python src/external_validation.py  # score the card against blood  (~30 s)
python src/build_tool.py    # inject it all into the tool          (instant)
python src/tune.py          # optional: the hyperparameter search  (~4 min)
```

The two data steps are independent of each other and of everything else;
`external_validation.py` must follow `export_tool.py`, because it scores the
card that step exports rather than a model of its own.

All randomness is seeded (`random_state=42`), and consecutive runs reproduce
every `results/*.json` byte-for-byte apart from timing fields. Every number in
this report is produced by these scripts; none was typed from memory or
estimated, and `make verify` is how you confirm that rather than take it on
trust.

---

## Data attribution

CDC Diabetes Health Indicators, UCI Machine Learning Repository (dataset 891),
DOI [10.24432/C53919](https://doi.org/10.24432/C53919). Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived from the
CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015.
