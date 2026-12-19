"""Window width scored on its own, separately from window position.

Position and width are different claims and the corpus supports them to
different degrees. Position survives any monotone link; width does not, and the
parameter that governs it is the least constrained of the three. This script
reports width alone: the signed error per entry, the mean absolute error by set
and by family, and a cluster interval wherever more than one study contributes.

Widths are read at the same threshold the main analysis uses. A reported window
given as a range contributes its span; a per-position profile contributes the run
around its peak above the threshold.

Both scoring conventions are reported. Window position is scored with each
substrate position's own coordinate withheld, and width is reported the same way
here so that the two claims rest on the same construction. The held convention,
in which every resolved coordinate is kept, is carried alongside because the
submitted version reported width that way.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from span_editor.io import read_corpus
from span_editor.metrics import cluster_bootstrap

PROFILE_SOURCE = "kissling2025"
THRESHOLD = 0.5


def observed_width(entry, threshold: float) -> int | None:
    """Measured width, taken from whichever record the entry carries."""
    if entry.observed is not None:
        return int(entry.observed.width(threshold))
    if entry.observed_width:
        return int(entry.observed_width)
    if entry.observed_window:
        return int(entry.observed_window[1] - entry.observed_window[0] + 1)
    return None


def family(ortholog: str) -> str:
    return "Cas12a" if ortholog == "Cas12a" else "SpCas9 family"


def summarise(rows: list[dict], label: str, key: str = "signed_error") -> dict:
    errors = np.asarray([row[key] for row in rows if row[key] is not None], dtype=float)
    rows = [row for row in rows if row[key] is not None]
    clusters = np.asarray([row["source_key"] for row in rows])
    interval = (
        cluster_bootstrap(errors, clusters).as_dict()
        if np.unique(clusters).size >= 2
        else None
    )
    record = {
        "set": label,
        "n": len(rows),
        "studies": int(np.unique(clusters).size),
        "mean_signed_error": float(np.mean(errors)),
        "mean_absolute_error": float(np.mean(np.abs(errors))),
        "error_min": int(np.min(errors)),
        "error_max": int(np.max(errors)),
        "within_one": float(np.mean(np.abs(errors) <= 1)),
        "within_two": float(np.mean(np.abs(errors) <= 2)),
        "interval": interval,
    }
    bounds = ""
    if interval is not None:
        bounds = f"  [{interval['lower']:+.2f}, {interval['upper']:+.2f}]"
    print(
        f"  {label:22s} n={record['n']:2d} studies={record['studies']:d}  "
        f"signed {record['mean_signed_error']:+6.2f}  absolute "
        f"{record['mean_absolute_error']:5.2f}  range {record['error_min']:+d} to "
        f"{record['error_max']:+d}  within 1 nt {record['within_one']:.2f}{bounds}"
    )
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/architectures.tsv"))
    parser.add_argument("--leave-one-out", type=Path, default=Path("results/leave_one_out.json"))
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--out", type=Path, default=Path("results/width_evaluation.json"))
    args = parser.parse_args(argv)

    corpus = {entry.entry_id: entry for entry in read_corpus(args.corpus)}
    if not args.leave_one_out.exists():
        print(f"{args.leave_one_out} not found; run the leave-one-out scoring first")
        return 1
    scored = json.loads(args.leave_one_out.read_text(encoding="utf-8"))["entries"]

    rows, without_measurement = [], []
    for record in scored:
        entry = corpus[record["entry_id"]]
        if record.get("loose_degenerate"):
            continue
        window = record.get("loose_window") or record.get("held_window")
        if not window or window[1] <= 0:
            continue
        predicted = int(window[1] - window[0] + 1)
        held = record.get("held_window")
        held_width = int(held[1] - held[0] + 1) if held and held[1] > 0 else None
        measured = observed_width(entry, args.threshold)
        if measured is None or measured <= 0:
            without_measurement.append(entry.entry_id)
            continue
        rows.append(
            {
                "entry_id": entry.entry_id,
                "source_key": entry.source_key,
                "ortholog": entry.ortholog,
                "family": family(entry.ortholog),
                "set": "profile" if entry.source_key == PROFILE_SOURCE else "architecture",
                "readout_class": entry.readout_class,
                "predicted_width": predicted,
                "held_width": held_width,
                "observed_width": measured,
                "signed_error": predicted - measured,
                "held_signed_error": None if held_width is None else held_width - measured,
            }
        )

    print(f"{len(rows)} entries carry both a predicted and a measured width")
    if without_measurement:
        print(f"{len(without_measurement)} scored entries report no width and are left out: "
              f"{', '.join(without_measurement)}")
    print()
    print(f"{'entry':38s} {'pred':>5s} {'obs':>5s} {'error':>6s}")
    for row in sorted(rows, key=lambda r: (r["set"], r["entry_id"])):
        print(
            f"{row['entry_id']:38s} {row['predicted_width']:5d} "
            f"{row['observed_width']:5d} {row['signed_error']:+6d}"
        )

    subsets = [
        ("all entries", rows),
        ("profile set", [row for row in rows if row["set"] == "profile"]),
        ("architecture set", [row for row in rows if row["set"] == "architecture"]),
        ("SpCas9 family", [row for row in rows if row["family"] == "SpCas9 family"]),
        ("Cas12a", [row for row in rows if row["family"] == "Cas12a"]),
    ]

    print()
    print("width error, each position scored with its own coordinate withheld")
    summaries = [summarise(chosen, label) for label, chosen in subsets if chosen]

    print()
    print("width error with every resolved coordinate kept, the submitted convention")
    held_summaries = [
        summarise(chosen, label, key="held_signed_error") for label, chosen in subsets if chosen
    ]

    print()
    print("Width is not reproduced and the error runs in both directions. The "
          "position claim does not rest on it.")

    report = {
        "threshold": args.threshold,
        "entries": rows,
        "without_measurement": without_measurement,
        "summaries": summaries,
        "held_summaries": held_summaries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
