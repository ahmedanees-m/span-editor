"""Hit rates stratified by source study, and the margin with each study removed.

The corpus is concentrated: one study supplies 26 of the 41 scored entries and
every architecture in it peaks at position 5 or 6. A rate taken over the pooled
corpus therefore reports that concentration as much as it reports the model. This
script separates the two by giving the rate study by study, by removing each
study in turn and recomputing the margin over the marginal baseline, and by
reporting the profile set with the two entries the parameters were fitted on
taken out of the denominator.

Modes come from the leave-one-out run, where each position is scored with its own
deposited coordinate withheld.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from span_editor.io import read_corpus
from span_editor.metrics import cluster_bootstrap

TOLERANCE = 1
PROFILE_SOURCE = "kissling2025"


def observed_mode(entry) -> int | None:
    if entry.observed is not None:
        return int(entry.observed.mode)
    if entry.observed_window:
        return int(round(0.5 * sum(entry.observed_window)))
    return None


def family(ortholog: str) -> str:
    return "Cas12a" if ortholog == "Cas12a" else "SpCas9 family"


def rate(rows: list[dict], key: str) -> float:
    return float(np.mean([row[key] for row in rows])) if rows else float("nan")


def interval_or_none(rows: list[dict]) -> dict | None:
    """A margin interval, where more than one study contributes."""
    clusters = np.asarray([row["source_key"] for row in rows])
    if np.unique(clusters).size < 2:
        return None
    difference = np.asarray([row["model_hit"] - row["marginal_hit"] for row in rows])
    return cluster_bootstrap(difference, clusters).as_dict()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/architectures.tsv"))
    parser.add_argument("--leave-one-out", type=Path, default=Path("results/leave_one_out.json"))
    parser.add_argument("--out", type=Path, default=Path("results/study_stratified.json"))
    args = parser.parse_args(argv)

    corpus = {entry.entry_id: entry for entry in read_corpus(args.corpus)}
    if not args.leave_one_out.exists():
        print(f"{args.leave_one_out} not found; run the leave-one-out scoring first")
        return 1
    scored = json.loads(args.leave_one_out.read_text(encoding="utf-8"))["entries"]

    profile_modes = [
        int(row["observed_mode"])
        for row in scored
        if corpus[row["entry_id"]].source_key == PROFILE_SOURCE
    ]
    marginal = int(round(float(np.mean(profile_modes))))
    print(f"the marginal baseline predicts {marginal} at every entry, "
          f"from the {len(profile_modes)} entries of the fitted source")
    print()

    rows = []
    for row in scored:
        entry = corpus[row["entry_id"]]
        if row.get("loose_degenerate"):
            continue
        predicted = int(row["loose_mode"])
        observed = int(row["observed_mode"])
        rows.append(
            {
                "entry_id": entry.entry_id,
                "source_key": entry.source_key,
                "ortholog": entry.ortholog,
                "family": family(entry.ortholog),
                "set": "profile" if entry.source_key == PROFILE_SOURCE else "architecture",
                "split": entry.split,
                "observed_mode": observed,
                "predicted_mode": predicted,
                "signed_offset": predicted - observed,
                "marginal_offset": marginal - observed,
                "model_hit": float(abs(predicted - observed) <= TOLERANCE),
                "marginal_hit": float(abs(marginal - observed) <= TOLERANCE),
            }
        )

    architecture = [row for row in rows if row["set"] == "architecture"]
    profile = [row for row in rows if row["set"] == "profile"]

    # Rate by study, on everything scored, so the reader can see where the
    # pooled figure comes from.
    by_study: dict[str, list[dict]] = {}
    for row in rows:
        by_study.setdefault(row["source_key"], []).append(row)

    print(f"{'study':16s} {'n':>3s} {'SPAN':>6s} {'marginal':>9s}  offsets")
    study_rows = []
    for key in sorted(by_study):
        chosen = by_study[key]
        offsets = [row["signed_offset"] for row in chosen]
        study_rows.append(
            {
                "source_key": key,
                "n": len(chosen),
                "model_hit_rate": rate(chosen, "model_hit"),
                "marginal_hit_rate": rate(chosen, "marginal_hit"),
                "offset_min": min(offsets),
                "offset_max": max(offsets),
            }
        )
        print(
            f"{key:16s} {len(chosen):3d} {rate(chosen, 'model_hit'):6.3f} "
            f"{rate(chosen, 'marginal_hit'):9.3f}  {min(offsets):+d} to {max(offsets):+d}"
        )

    # Removing one study at a time from the architecture comparison. If the
    # margin depends on a single laboratory, this is where it shows.
    print()
    print("architecture entries, each study removed in turn")
    print(f"{'removed':16s} {'n':>3s} {'studies':>8s} {'SPAN':>6s} {'marginal':>9s} {'margin':>8s}")
    leave_out = []
    for key in sorted({row["source_key"] for row in architecture}):
        kept = [row for row in architecture if row["source_key"] != key]
        if not kept:
            continue
        interval = interval_or_none(kept)
        record = {
            "removed": key,
            "n": len(kept),
            "studies": len({row["source_key"] for row in kept}),
            "model_hit_rate": rate(kept, "model_hit"),
            "marginal_hit_rate": rate(kept, "marginal_hit"),
            "margin": rate(kept, "model_hit") - rate(kept, "marginal_hit"),
            "interval": interval,
        }
        leave_out.append(record)
        print(
            f"{key:16s} {record['n']:3d} {record['studies']:8d} "
            f"{record['model_hit_rate']:6.3f} {record['marginal_hit_rate']:9.3f} "
            f"{record['margin']:+8.3f}"
        )

    margins = [record["margin"] for record in leave_out]
    print()
    print(f"the margin runs from {min(margins):+.3f} to {max(margins):+.3f} "
          f"across the six removals")

    # The profile set, with its two fitted entries separated out, so the rate
    # can be read without them.
    fitted = [row for row in profile if row["split"] == "fit"]
    unfitted = [row for row in profile if row["split"] != "fit"]
    print()
    print(f"profile set: {len(profile)} entries, {len(fitted)} of them fitted on")
    print(f"  all {len(profile):2d}: SPAN {rate(profile, 'model_hit'):.3f}  "
          f"marginal {rate(profile, 'marginal_hit'):.3f}")
    print(f"  fitted entries removed, {len(unfitted):2d}: "
          f"SPAN {rate(unfitted, 'model_hit'):.3f}  "
          f"marginal {rate(unfitted, 'marginal_hit'):.3f}")
    print("  the set comes from one study, so neither figure carries an interval")

    # By family, on the architecture entries, with the denominator spelt out.
    print()
    families = {}
    for row in architecture:
        families.setdefault(row["family"], []).append(row)
    family_rows = []
    for name in sorted(families):
        chosen = families[name]
        hits = int(sum(row["model_hit"] for row in chosen))
        marginal_hits = int(sum(row["marginal_hit"] for row in chosen))
        offsets = [row["signed_offset"] for row in chosen]
        marginal_offsets = [row["marginal_offset"] for row in chosen]
        studies = len({row["source_key"] for row in chosen})
        interval = interval_or_none(chosen)
        family_rows.append(
            {
                "family": name,
                "n": len(chosen),
                "hits": hits,
                "marginal_hits": marginal_hits,
                "studies": studies,
                "model_hit_rate": rate(chosen, "model_hit"),
                "marginal_hit_rate": rate(chosen, "marginal_hit"),
                "margin": rate(chosen, "model_hit") - rate(chosen, "marginal_hit"),
                "offset_min": min(offsets),
                "offset_max": max(offsets),
                "marginal_offset_min": min(marginal_offsets),
                "marginal_offset_max": max(marginal_offsets),
                "interval": interval,
            }
        )
        print(
            f"  {name:16s} SPAN {hits:2d} of {len(chosen):2d} = "
            f"{rate(chosen, 'model_hit'):.3f}, offsets {min(offsets):+d} to "
            f"{max(offsets):+d}; marginal {marginal_hits:2d} of {len(chosen):2d} = "
            f"{rate(chosen, 'marginal_hit'):.3f}, offsets {min(marginal_offsets):+d} to "
            f"{max(marginal_offsets):+d}; from {studies} "
            f"stud{'y' if studies == 1 else 'ies'}"
        )

    report = {
        "tolerance": TOLERANCE,
        "marginal_prediction": marginal,
        "profile_source": PROFILE_SOURCE,
        "entries": rows,
        "by_study": study_rows,
        "leave_one_study_out": leave_out,
        "margin_range": [min(margins), max(margins)] if margins else None,
        "profile_set": {
            "n": len(profile),
            "n_fitted": len(fitted),
            "model_hit_rate": rate(profile, "model_hit"),
            "marginal_hit_rate": rate(profile, "marginal_hit"),
            "model_hit_rate_without_fitted": rate(unfitted, "model_hit"),
            "marginal_hit_rate_without_fitted": rate(unfitted, "marginal_hit"),
        },
        "by_family": family_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
