"""Score the shipped card on a different survey, against a laboratory outcome.

Everything else in this project is measured on held-out rows of BRFSS 2015 --
same survey, same year, same sampling frame, same self-reported label. That is
the standard thing to do and it leaves two questions unanswered:

  1. Does the card work on people it was not sampled alongside?
  2. Does it work against *diabetes*, rather than against *having been told you
     have diabetes*?

Question 2 is the project's largest declared limitation. The report says the
model likely under-ranks undiagnosed people, and until now that was an argument
from first principles with no measurement behind it. NHANES draws blood, so it
can settle the argument: HbA1c >= 6.5% is the diagnostic threshold and applies
whether or not anyone has ever told the person.

Three things are computed here, in increasing order of how much they matter:

  * Transfer. The card's ranking skill on NHANES against the *self-reported*
    label, which is the closest match to what it was trained on. A large drop
    here would mean the card does not survive a change of survey.

  * Lab-confirmed. The same ranking skill against HbA1c >= 6.5%. This is the
    outcome a screening event actually cares about.

  * The undiagnosed test. Among people whose blood says diabetes, compare the
    card's scores for those who knew against those who did not. If the report's
    stated fear is right, the undiagnosed group scores lower and the card misses
    them at a higher rate. This prints either way.

Nothing here is refitted. The exact 65-cell table in results/lookup_table.json
-- survivorship floor included -- is applied by lookup, because that table is
what a site would print and carry. Refitting on NHANES would measure a model
nobody deploys.

Usage:
    python src/external_validation.py
"""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import fetch_external
import stats

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# The diagnostic threshold for diabetes on glycohemoglobin, per the American
# Diabetes Association's Standards of Care. Not a choice this project made.
HBA1C_DIABETES_THRESHOLD = 6.5

# NHANES codes for DIQ010, "has a doctor ever told you that you have diabetes":
# 1 = yes, 2 = no, 3 = borderline, 7 = refused, 9 = don't know.
DIQ_YES = 1

# HUQ010 uses the identical 1-5 excellent-to-poor scale as BRFSS GenHlth, which
# is what makes the card transferable at all. Codes 7 and 9 are refused/unknown.
VALID_GENHLTH = (1, 2, 3, 4, 5)

ADULT_MIN_AGE = 18

# Capacity the report plans against throughout.
CAPACITY = 0.20

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "savefig.bbox": "tight"})


def age_to_band(years: float) -> int:
    """Map NHANES age in years onto the BRFSS 5-year band code.

    BRFSS bands: 1 = 18-24, then 5-year steps, 13 = 80+. NHANES top-codes age
    at 80, which lands in band 13 either way, so the top code costs nothing.
    """
    if years < 25:
        return 1
    if years >= 80:
        return 13
    return min(13, int((years - 25) // 5) + 2)


def load_cycle(suffix: str) -> pd.DataFrame:
    """Merge one NHANES cycle into one row per examined adult."""
    def read(component: str) -> pd.DataFrame:
        path = fetch_external.local_path(component, suffix)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run `python src/fetch_external.py` first."
            )
        return pd.read_sas(path)

    demo = read("DEMO")[["SEQN", "RIDAGEYR", "RIAGENDR"]]
    huq = read("HUQ")[["SEQN", "HUQ010"]]
    ghb = read("GHB")[["SEQN", "LBXGH"]]
    diq = read("DIQ")[["SEQN", "DIQ010"]]
    bmx = read("BMX")[["SEQN", "BMXBMI"]]

    df = (
        demo.merge(huq, on="SEQN", how="inner")
        .merge(ghb, on="SEQN", how="inner")
        .merge(diq, on="SEQN", how="left")
        .merge(bmx, on="SEQN", how="left")
    )

    # Adults with both card answers and a lab result. The HbA1c subsample is
    # what limits the size: NHANES only assays a fasting subsample.
    df = df[
        (df["RIDAGEYR"] >= ADULT_MIN_AGE)
        & df["LBXGH"].notna()
        & df["HUQ010"].isin(VALID_GENHLTH)
    ].copy()

    df["GenHlth"] = df["HUQ010"].astype(int)
    df["Age"] = df["RIDAGEYR"].apply(age_to_band).astype(int)
    df["Sex"] = (df["RIAGENDR"] == 1).astype(int)  # BRFSS Sex: 1 = male
    df["BMI"] = df["BMXBMI"]

    df["lab_positive"] = (df["LBXGH"] >= HBA1C_DIABETES_THRESHOLD).astype(int)
    df["self_reported"] = (df["DIQ010"] == DIQ_YES).astype(int)
    # The people the whole project is worried about.
    df["undiagnosed"] = (
        (df["lab_positive"] == 1) & (df["self_reported"] == 0)
    ).astype(int)

    return df


def load_all_cycles() -> pd.DataFrame:
    frames = []
    for _year, suffix, label in fetch_external.CYCLES:
        cycle = load_cycle(suffix)
        cycle["cycle"] = label
        frames.append(cycle)
        print(
            f"  {label}: {len(cycle):,} examined adults, "
            f"{int(cycle['lab_positive'].sum()):,} lab-positive, "
            f"{int(cycle['undiagnosed'].sum()):,} of them never told"
        )
    return pd.concat(frames, ignore_index=True)


def shipped_card_scores(df: pd.DataFrame) -> np.ndarray:
    """Look each person up in the 65-cell table this project actually ships."""
    path = RESULTS_DIR / "lookup_table.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/export_tool.py` first."
        )
    table = json.loads(path.read_text())["table"]
    lookup = {(row["genHlth"], row["age"]): row["score"] for row in table}

    missing = {
        (g, a)
        for g, a in zip(df["GenHlth"], df["Age"], strict=True)
        if (g, a) not in lookup
    }
    if missing:
        raise KeyError(
            f"NHANES produced answer combinations absent from the card: "
            f"{sorted(missing)}. The card must cover every reachable cell."
        )

    return np.array(
        [lookup[(g, a)] for g, a in zip(df["GenHlth"], df["Age"], strict=True)]
    )


def score_against(probs: np.ndarray, actual: np.ndarray, label: str) -> dict:
    """AUC with a bootstrap interval, plus yield at the planning capacity."""
    interval = stats.auc_ci(actual, probs)
    found = stats.yield_at_capacity(probs, actual, CAPACITY)
    return {
        "outcome": label,
        "n": len(actual),
        "cases": int(actual.sum()),
        "prevalence": round(float(actual.mean()), 4),
        "roc_auc": round(interval["auc"], 4),
        "ci_low": round(interval["ci_low"], 4),
        "ci_high": round(interval["ci_high"], 4),
        "yield_at_20pct": round(float(found), 4),
        "lift_vs_random": round(float(found / CAPACITY), 2),
    }


def undiagnosed_test(df: pd.DataFrame, probs: np.ndarray) -> dict:
    """Does the card rank undiagnosed cases below diagnosed ones?

    The report predicts it does, because the training label rewarded the model
    for finding people who had already been through a clinic. Two measurements:
    the gap in mean card score, and the gap in the share each group is caught at
    the planning capacity -- the second being the one that matters operationally.
    """
    lab_positive = df["lab_positive"] == 1
    known = lab_positive & (df["self_reported"] == 1)
    unknown = lab_positive & (df["self_reported"] == 0)

    cutoff = float(np.quantile(probs, 1.0 - CAPACITY))
    tested = probs >= cutoff

    caught_known = float(tested[known.to_numpy()].mean())
    caught_unknown = float(tested[unknown.to_numpy()].mean())

    # Ranking skill measured only inside the lab-positive group: can the card
    # tell a diagnosed case from an undiagnosed one? An AUC near 0.5 means it
    # cannot, which is the *good* outcome here -- it means the card does not
    # discriminate against people who never saw a doctor.
    inside = df.loc[lab_positive, "self_reported"].to_numpy()
    inside_auc = (
        float(roc_auc_score(inside, probs[lab_positive.to_numpy()]))
        if len(set(inside)) > 1
        else float("nan")
    )

    return {
        "question": (
            "Among people whose blood says diabetes, is the card worse at "
            "surfacing those who were never diagnosed?"
        ),
        "n_lab_positive": int(lab_positive.sum()),
        "n_diagnosed": int(known.sum()),
        "n_undiagnosed": int(unknown.sum()),
        "mean_score_diagnosed": round(float(probs[known.to_numpy()].mean()), 4),
        "mean_score_undiagnosed": round(float(probs[unknown.to_numpy()].mean()), 4),
        "caught_at_20pct_diagnosed": round(caught_known, 4),
        "caught_at_20pct_undiagnosed": round(caught_unknown, 4),
        "recall_gap": round(caught_known - caught_unknown, 4),
        "auc_separating_diagnosed_from_not": round(inside_auc, 4),
        "reading": (
            "An AUC near 0.50 means the card cannot tell the two groups apart, "
            "so it is not selectively blind to the undiagnosed. Above 0.60 "
            "would confirm the limitation the report declares."
        ),
    }


def plot_validation(per_cycle, pooled_self, pooled_lab, undiagnosed, out_path):
    """Two panels: does it transfer, and does it reach the undiagnosed."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.2))

    labels = [row["cycle"] for row in per_cycle]
    x = np.arange(len(labels))
    width = 0.36

    left.bar(
        x - width / 2,
        [row["self_reported"]["roc_auc"] for row in per_cycle],
        width,
        label="vs self-reported diagnosis",
        color="#8a8f99",
    )
    left.bar(
        x + width / 2,
        [row["lab"]["roc_auc"] for row in per_cycle],
        width,
        label="vs lab HbA1c $\\geq$ 6.5%",
        color="#2b7a78",
    )
    for i, row in enumerate(per_cycle):
        left.text(
            i - width / 2, row["self_reported"]["roc_auc"] + 0.008,
            f"{row['self_reported']['roc_auc']:.3f}", ha="center", fontsize=7.5,
        )
        left.text(
            i + width / 2, row["lab"]["roc_auc"] + 0.008,
            f"{row['lab']['roc_auc']:.3f}", ha="center", fontsize=7.5,
        )

    left.axhline(0.5, color="#b0b6bd", lw=1, ls=":")
    left.text(
        len(labels) - 0.5, 0.512, "chance",
        fontsize=7, color="#8a8f99", ha="right",
    )
    left.set_xticks(x, labels, fontsize=8)
    left.set_ylim(0.45, 0.85)
    left.set_ylabel("ROC-AUC of the printed card")
    left.set_title(
        "Transfers to a different survey, and to a\nblood test",
        fontsize=10, fontweight="bold",
    )
    left.legend(fontsize=7.5, frameon=False, loc="lower left")
    left.spines[["top", "right"]].set_visible(False)

    groups = ["Already\ndiagnosed", "Never told\n(undiagnosed)"]
    caught = [
        undiagnosed["caught_at_20pct_diagnosed"],
        undiagnosed["caught_at_20pct_undiagnosed"],
    ]
    bars = right.bar(groups, caught, width=0.5, color=["#8a8f99", "#c9752f"])
    for bar, value in zip(bars, caught, strict=True):
        right.text(
            bar.get_x() + bar.get_width() / 2, value + 0.015,
            f"{value:.0%}", ha="center", fontsize=9, fontweight="bold",
        )
    right.axhline(CAPACITY, color="#b0b6bd", lw=1, ls=":")
    right.text(
        1.45, CAPACITY + 0.015, "what testing at random\nwould reach",
        fontsize=7, color="#8a8f99", ha="right",
    )
    right.set_ylim(0, 1.0)
    right.set_ylabel("Share flagged at 20% capacity")
    right.set_title(
        f"Reaching lab-confirmed cases\n"
        f"({undiagnosed['n_undiagnosed']} were never told)",
        fontsize=10, fontweight="bold",
    )
    right.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "External validation on NHANES: 3 cycles, examined adults, laboratory outcome",
        fontsize=11, fontweight="bold", y=1.02,
    )
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading NHANES cycles:")
    df = load_all_cycles()
    print(f"\nPooled: {len(df):,} examined adults across 3 cycles")

    probs = shipped_card_scores(df)
    print("Scored every one of them with the 65-cell card, unmodified.\n")

    per_cycle: list[dict[str, Any]] = []
    for _year, _suffix, label in fetch_external.CYCLES:
        mask = (df["cycle"] == label).to_numpy()
        per_cycle.append({
            "cycle": label,
            "self_reported": score_against(
                probs[mask], df.loc[mask, "self_reported"].to_numpy(),
                "self-reported diagnosis",
            ),
            "lab": score_against(
                probs[mask], df.loc[mask, "lab_positive"].to_numpy(),
                "lab HbA1c >= 6.5%",
            ),
        })

    pooled_self = score_against(
        probs, df["self_reported"].to_numpy(), "self-reported diagnosis"
    )
    pooled_lab = score_against(
        probs, df["lab_positive"].to_numpy(), "lab HbA1c >= 6.5%"
    )

    print("Pooled across cycles:")
    for row in (pooled_self, pooled_lab):
        print(
            f"  vs {row['outcome']:26s} AUC {row['roc_auc']:.4f} "
            f"[{row['ci_low']:.4f}-{row['ci_high']:.4f}]  "
            f"finds {row['yield_at_20pct']:.1%} at 20% "
            f"({row['lift_vs_random']:.2f}x random)"
        )

    print("\nPer cycle (lab outcome):")
    for row in per_cycle:
        lab = row["lab"]
        print(
            f"  {row['cycle']}  n={lab['n']:5,d}  prevalence {lab['prevalence']:5.1%}  "
            f"AUC {lab['roc_auc']:.4f}  finds {lab['yield_at_20pct']:.1%}"
        )

    undiagnosed = undiagnosed_test(df, probs)
    print("\nThe undiagnosed test:")
    print(
        f"  {undiagnosed['n_lab_positive']:,} people are lab-positive; "
        f"{undiagnosed['n_undiagnosed']:,} of them had never been told."
    )
    print(
        f"  Flagged at 20% capacity: "
        f"{undiagnosed['caught_at_20pct_diagnosed']:.1%} of the diagnosed, "
        f"{undiagnosed['caught_at_20pct_undiagnosed']:.1%} of the undiagnosed "
        f"(gap {undiagnosed['recall_gap']:+.1%})"
    )
    print(
        f"  AUC separating diagnosed from undiagnosed: "
        f"{undiagnosed['auc_separating_diagnosed_from_not']:.4f}"
    )

    plot_validation(
        per_cycle, pooled_self, pooled_lab, undiagnosed,
        FIGURES_DIR / "external_validation.png",
    )
    print("\n  figures/external_validation.png")

    output = {
        "method": (
            "The 65-cell card exported by src/export_tool.py is applied by "
            "lookup to NHANES examined adults. Nothing is refitted. NHANES is "
            "an in-person examination survey with a laboratory HbA1c, so the "
            "card can be scored against measured diabetes rather than against "
            "self-reported diagnosis."
        ),
        "source": "CDC NHANES, cycles 2013-2014, 2015-2016, 2017-2018",
        "source_url": "https://wwwn.cdc.gov/nchs/nhanes/",
        "lab_threshold": f"HbA1c >= {HBA1C_DIABETES_THRESHOLD}% (ADA diagnostic)",
        "n_pooled": len(df),
        "capacity": CAPACITY,
        "pooled": {"self_reported": pooled_self, "lab": pooled_lab},
        "per_cycle": per_cycle,
        "undiagnosed_test": undiagnosed,
    }
    path = RESULTS_DIR / "external_validation.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
