"""What the intrinsic motif term does to the predicted window position.

The model multiplies the geometric capture probability by a per-position weight
for the base immediately 5' of the edited position. The weight is applied only
where a defined target sequence is modelled; a corpus entry that aggregates over
thousands of targets carries no sequence and the term is flat. This script states
which entries that leaves, and then bounds how far the term could move a
predicted mode if it were applied.

Two bounds are given. The sampled bound applies the term against random
protospacers at uniform base frequency and reports how often the mode moves. The
adversarial bound is exact: because the preceding base at each position can be
chosen independently, the term can relocate the mode to any position whose
capture probability exceeds the peak times the ratio of the smallest to the
largest weight, and to no other. Nothing about the sequence can move it further.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from span_editor.io import load_assigned_inputs, load_parameters, read_corpus
from span_editor.model import SpanModel, build_context
from span_editor.tether import TetherSampler

BASES = ("A", "C", "G", "T")


def active_entries(corpus, assigned) -> list:
    """Entries whose effector carries a weighted motif class."""
    chosen = []
    for entry in corpus:
        effector = assigned.effectors.get(entry.effector)
        if effector is None:
            continue
        motif = assigned.motifs.get(effector.motif)
        if motif is not None and motif.base_weights:
            chosen.append(entry)
    return chosen


def sampled_modes(indices, capture, motif, rng, n_sequences: int, spacer: int):
    """Predicted mode under the term, over random protospacers."""
    modes = []
    for _ in range(n_sequences):
        sequence = "".join(rng.choice(BASES, size=spacer + 2))
        weighted = capture * motif.per_index(indices, sequence)
        modes.append(int(indices[int(np.argmax(weighted))]))
    return modes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/architectures.tsv"))
    parser.add_argument("--assigned", type=Path, default=Path("configs/assigned_inputs.yaml"))
    parser.add_argument("--params", type=Path, default=Path("configs/params.yaml"))
    parser.add_argument("--structures", type=Path, default=Path("data/structures"))
    parser.add_argument("--sequences", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--out", type=Path, default=Path("results/motif_sensitivity.json"))
    args = parser.parse_args(argv)

    assigned = load_assigned_inputs(args.assigned)
    parameters = load_parameters(args.params)
    corpus = read_corpus(args.corpus)

    classes = {
        name: {"base_weights": motif.base_weights, "reference": motif.reference}
        for name, motif in sorted(assigned.motifs.items())
    }
    assignment = {
        name: effector.motif for name, effector in sorted(assigned.effectors.items())
    }
    weighted_classes = [name for name, motif in assigned.motifs.items() if motif.base_weights]

    print("motif classes")
    for name, record in classes.items():
        weights = record["base_weights"] or "flat"
        print(f"  {name:10s} {weights}")
    print()
    print("effector to motif class")
    for name, motif_name in assignment.items():
        print(f"  {name:18s} {motif_name}")
    print()

    # The corpus schema carries no target sequence, so the term is flat for
    # every entry in every reported result. This is the first thing to state.
    carries_sequence = [
        entry.entry_id for entry in corpus if getattr(entry, "sequence", "")
    ]
    print(f"corpus entries carrying a target sequence: {len(carries_sequence)} of "
          f"{len(corpus)}")
    print("the term is therefore flat in every reported prediction")
    print()

    chosen = active_entries(corpus, assigned)
    print(f"{len(chosen)} entries use an effector whose class carries weights "
          f"({', '.join(sorted(weighted_classes))}); these are the entries the term "
          f"would act on if a sequence were supplied")
    print()

    sampler = TetherSampler(
        compositions=assigned.compositions,
        n_chains=assigned.sampling.get("tether_chains", 20000),
        seed=assigned.sampling.get("seed", 0),
        target_surviving=assigned.sampling.get("target_surviving", 0),
    )
    model = SpanModel(sampler)
    rng = np.random.default_rng(args.seed)

    rows, skipped = [], []
    for entry in chosen:
        effector = assigned.effectors[entry.effector]
        motif = assigned.motifs[effector.motif]
        try:
            context = build_context(entry, assigned, args.structures)
            profile = model.predict(context, parameters)
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            skipped.append({"entry_id": entry.entry_id, "reason": str(error)})
            continue
        if profile.capture is None or profile.degenerate:
            skipped.append({"entry_id": entry.entry_id, "reason": "no window"})
            continue

        capture = np.asarray(profile.capture, dtype=float)
        indices = np.asarray(profile.indices, dtype=int)
        flat_mode = int(profile.mode)

        modes = sampled_modes(
            indices, capture, motif, rng, args.sequences, entry.spacer_length
        )
        moved = [mode for mode in modes if mode != flat_mode]

        # Exact bound. The smallest-to-largest weight ratio is the most the term
        # can discount one position relative to another.
        weights = list(motif.base_weights.values())
        ratio = min(weights) / max(weights)
        peak = float(np.max(capture))
        reachable = sorted(int(i) for i, c in zip(indices, capture) if c > ratio * peak)

        rows.append(
            {
                "entry_id": entry.entry_id,
                "effector": entry.effector,
                "motif_class": effector.motif,
                "flat_mode": flat_mode,
                "weight_ratio": ratio,
                "sampled_sequences": args.sequences,
                "sampled_modes": sorted(set(modes)),
                "fraction_moved": len(moved) / len(modes),
                "max_sampled_shift": max(abs(mode - flat_mode) for mode in modes),
                "adversarially_reachable": reachable,
                "max_adversarial_shift": max(abs(i - flat_mode) for i in reachable),
            }
        )
        print(
            f"  {entry.entry_id:32s} flat mode {flat_mode:2d}  "
            f"sampled modes {rows[-1]['sampled_modes']}  moved in "
            f"{rows[-1]['fraction_moved']:.3f} of {args.sequences}  "
            f"adversarial reach {reachable}"
        )

    for record in skipped:
        print(f"  {record['entry_id']:32s} skipped: {record['reason']}")

    print()
    if rows:
        sampled_shift = max(row["max_sampled_shift"] for row in rows)
        adversarial_shift = max(row["max_adversarial_shift"] for row in rows)
        unmoved = sum(1 for row in rows if row["fraction_moved"] == 0.0)
        print(
            f"over {len(rows)} entries the term leaves the mode where it was for "
            f"{unmoved} of them at every sampled sequence; the largest sampled shift "
            f"is {sampled_shift} nucleotides and the largest shift any sequence could "
            f"force is {adversarial_shift}"
        )
    else:
        print("no entry in the weighted classes returns a window")

    report = {
        "motif_classes": classes,
        "effector_assignment": assignment,
        "entries_with_sequence": carries_sequence,
        "entries_in_weighted_classes": [entry.entry_id for entry in chosen],
        "sequences_sampled": args.sequences,
        "seed": args.seed,
        "entries": rows,
        "skipped": skipped,
        "max_sampled_shift": max((row["max_sampled_shift"] for row in rows), default=None),
        "max_adversarial_shift": max(
            (row["max_adversarial_shift"] for row in rows), default=None
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
