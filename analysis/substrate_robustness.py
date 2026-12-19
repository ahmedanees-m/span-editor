"""Predicted window position under alternative treatments of the R-loop substrate.

The displaced strand is a worm-like chain pinned at base-paired nucleotides and
excluded from the protein. It carries no sequence-dependent stacking, no
attraction to the protein it runs along and no breathing at the pins. This script
asks what the predictions would look like if those assumptions were relaxed, one
at a time, over ranges the literature supports:

  strand persistence   the identifiability range of the fitted value
  nucleotide rise      contour per nucleotide of single-stranded DNA
  coordinate tolerance how loosely a resolved bubble coordinate is believed
  surface distance     how far the strand may stray from the nearest sphere
  anchor jitter        breathing at the pinned nucleotides

Predictions are compared at the same fitted parameters, with only the assumption
under test changed, and are read out as the predicted mode per entry and the
resulting hit rate. The structure and the linker ensemble do not depend on any of
these settings, so each entry is built once and every setting reuses it; only the
substrate ensemble is resampled.

The sweep runs on the held-out architecture entries, which are the entries every
claim in the paper rests on, rather than on the whole corpus. The profile source
supplies 26 of the 41 scored entries from one library and one assay, so
resampling the substrate for all of them costs twenty-six times over what one
entry of that set reports. Pass --include-profile to sweep them as well.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from span_editor.io import load_assigned_inputs, load_parameters, read_corpus
from span_editor.model import SpanModel, build_context
from span_editor.occupancy import predict_profile
from span_editor.tether import TetherSampler

TOLERANCE = 1

# One dial at a time. None stands for the configured setting, so every sweep
# contains its own baseline and the rows stay comparable.
SWEEPS = {
    "strand_persistence": (None, 8.0, 14.0, 30.0, 40.0),
    "nucleotide_rise": (None, 5.9, 6.6, 7.0),
    "coordinate_tolerance": (None, 48.0, 96.0),
    "surface_distance": (None, 8.0, 14.0, 20.0),
    "anchor_jitter": (None, 1.0, 2.0, 3.0),
}


def observed_mode(entry) -> int | None:
    if entry.observed is not None:
        return int(entry.observed.mode)
    if entry.observed_window:
        return int(round(0.5 * sum(entry.observed_window)))
    return None


def settings_for(defaults: dict) -> list[dict]:
    """One row per dial and value.

    The configured setting is the same build whichever dial names it, so it is
    kept once and every dial points at it.
    """
    settings = [
        {"dial": "configured", "value": float("nan"), "is_default": True, "slot": 0}
    ]
    for dial, values in SWEEPS.items():
        for value in values:
            if value is None:
                continue
            settings.append(
                {
                    "dial": dial,
                    "value": float(value),
                    "is_default": False,
                    "slot": len(settings),
                }
            )
    return settings


def score_one(entry, assigned, parameters, structures, defaults, settings, samples):
    """One entry under every setting. Entries are independent, so this is a task."""
    try:
        context = build_context(entry, assigned, structures)
    except (ValueError, FileNotFoundError) as error:
        return entry.entry_id, {
            slot: {"mode": None, "reason": str(error)} for slot in range(len(settings))
        }
    if samples:
        context.n_samples = samples
    sampler = TetherSampler(
        compositions=assigned.compositions,
        n_chains=assigned.sampling.get("tether_chains", 20000),
        seed=assigned.sampling.get("seed", 0),
        target_surviving=assigned.sampling.get("target_surviving", 0),
    )
    return entry.entry_id, score_entry(
        context, SpanModel(sampler), parameters, defaults, settings
    )


def score_entry(context, model, parameters, defaults, settings) -> dict[int, dict]:
    """Predicted mode for one entry under every setting, reusing the build."""
    field_ = model.sampler.sample(
        linker=context.entry.linker,
        effector=context.effector,
        anchor=context.anchor,
        occupancy=context.occupancy,
        structure_id=context.entry.structure_id or "none",
        closure=context.closure,
    )
    produced = {}
    for slot, setting in enumerate(settings):
        chosen = dict(defaults)
        if not setting["is_default"]:
            chosen[setting["dial"]] = setting["value"]
        if context.rise != chosen["nucleotide_rise"]:
            # The substrate cache is not keyed on the rise, so a change to it
            # invalidates every ensemble held for this entry.
            context._ensembles.clear()
            context.rise = chosen["nucleotide_rise"]
        context.observed_spread = chosen["coordinate_tolerance"]
        context.surface_distance = chosen["surface_distance"]
        try:
            substrate = context.substrate(
                chosen["strand_persistence"], anchor_jitter=chosen["anchor_jitter"]
            )
            profile = predict_profile(
                tether=field_,
                substrate=substrate,
                parameters=replace(
                    parameters, ssdna_persistence=chosen["strand_persistence"]
                ),
                motif=context.motif,
                sequence=context.sequence,
                indices=context.indices,
            )
        except (ValueError, RuntimeError) as error:
            produced[slot] = {"mode": None, "reason": str(error)}
            continue
        if profile.degenerate:
            produced[slot] = {"mode": None, "reason": "no window"}
            continue
        produced[slot] = {
            "mode": int(profile.mode),
            "window": list(profile.normalised().window()),
        }
    return produced


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/architectures.tsv"))
    parser.add_argument("--assigned", type=Path, default=Path("configs/assigned_inputs.yaml"))
    parser.add_argument("--params", type=Path, default=Path("configs/params.yaml"))
    parser.add_argument("--structures", type=Path, default=Path("data/structures"))
    parser.add_argument(
        "--profile-source",
        default="kissling2025",
        help="the study whose profile entries are left out unless asked for",
    )
    parser.add_argument(
        "--include-profile",
        action="store_true",
        help="sweep the profile entries as well as the architecture entries",
    )
    parser.add_argument(
        "--substrate-samples",
        type=int,
        default=None,
        help="override the configured substrate sample count for this sweep",
    )
    parser.add_argument(
        "--jobs", type=int, default=8, help="entries scored in parallel"
    )
    parser.add_argument("--out", type=Path, default=Path("results/substrate_robustness.json"))
    args = parser.parse_args(argv)

    assigned = load_assigned_inputs(args.assigned)
    parameters = load_parameters(args.params)
    corpus = [
        entry for entry in read_corpus(args.corpus) if observed_mode(entry) is not None
    ]
    if not args.include_profile:
        corpus = [entry for entry in corpus if entry.source_key != args.profile_source]
    measured = {entry.entry_id: observed_mode(entry) for entry in corpus}

    defaults = {
        "strand_persistence": float(parameters.ssdna_persistence),
        "nucleotide_rise": float(assigned.substrate_rise),
        "coordinate_tolerance": float(assigned.observed_spread),
        "surface_distance": float(assigned.surface_distance),
        "anchor_jitter": 0.0,
    }
    settings = settings_for(defaults)
    scope = "corpus" if args.include_profile else "architecture"
    print(f"{len(corpus)} {scope} entries carry a measured window position")
    print("configured settings: " + ", ".join(
        f"{name} {value:g}" for name, value in defaults.items()))
    print(f"{len(settings)} builds per entry over {len(SWEEPS)} dials, "
          f"the configured build shared by all of them")
    if args.substrate_samples:
        print(f"substrate samples for this sweep: {args.substrate_samples}")
    print()

    task = partial(
        score_one,
        assigned=assigned,
        parameters=parameters,
        structures=args.structures,
        defaults=defaults,
        settings=settings,
        samples=args.substrate_samples,
    )
    produced: dict[str, dict[int, dict]] = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for entry_id, rows in pool.map(task, corpus):
            produced[entry_id] = rows
            modes = sorted({row["mode"] for row in rows.values() if row["mode"]})
            print(f"  {entry_id:38s} modes across all settings {modes}")

    print()
    print("hit rate and reachable modes, by setting")
    runs = []
    for slot, setting in enumerate(settings):
        rows = [
            {"entry_id": entry_id, **by_slot[slot]}
            for entry_id, by_slot in produced.items()
        ]
        scored = [row for row in rows if row["mode"] is not None]
        hits = [
            float(abs(row["mode"] - measured[row["entry_id"]]) <= TOLERANCE)
            for row in scored
        ]
        modes = sorted({row["mode"] for row in scored})
        record = {
            **setting,
            "n_scored": len(scored),
            "n_unscored": len(rows) - len(scored),
            "hit_rate": float(np.mean(hits)) if hits else None,
            "modes_seen": modes,
            "entries": rows,
        }
        runs.append(record)
        label = (
            "configured"
            if setting["is_default"]
            else f"{setting['dial']} {setting['value']:g}"
        )
        if hits:
            print(
                f"  {label:34s} scored {len(scored):2d}  hit rate "
                f"{record['hit_rate']:.3f}  modes {modes[0]} to {modes[-1]}"
            )
        else:
            print(f"  {label:34s} nothing scored")

    print()
    print("mode movement against the configured setting, by dial")
    movement = []
    baseline = {row["entry_id"]: row["mode"] for row in runs[0]["entries"]}
    for dial in SWEEPS:
        shifts = []
        for run in runs:
            if run["dial"] != dial:
                continue
            for row in run["entries"]:
                before, after = baseline.get(row["entry_id"]), row["mode"]
                if before is not None and after is not None:
                    shifts.append(abs(after - before))
        record = {
            "dial": dial,
            "median_shift": float(np.median(shifts)) if shifts else None,
            "max_shift": int(max(shifts)) if shifts else None,
            "fraction_unmoved": float(np.mean([s == 0 for s in shifts])) if shifts else None,
            "comparisons": len(shifts),
        }
        movement.append(record)
        print(
            f"  {dial:22s} median {record['median_shift']:.1f}  max "
            f"{record['max_shift']:2d}  unmoved {record['fraction_unmoved']:.2f}  "
            f"over {record['comparisons']} comparisons"
        )

    report = {
        "tolerance": TOLERANCE,
        "defaults": defaults,
        "sweeps": {dial: list(values) for dial, values in SWEEPS.items()},
        "settings": settings,
        "runs": runs,
        "movement": movement,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
