"""The accessible band under alternative treatments of the R-loop substrate.

Re-runs the enumeration over attachment sites, composition classes and contour
lengths at the extreme of each substrate dial, carrying the configured setting
alongside as a control. The structure, the occupancy map and the linker
ensembles do not depend on any dial, so each candidate's tether field is sampled
once and convolved against the ensemble of every setting in turn. Positions are
counted by how many candidates place their mode there.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import yaml

from span_editor.invert import (
    ENUMERATION_COMPOSITIONS as COMPOSITIONS,
    ENUMERATION_LENGTHS as LENGTHS,
    WINDOW_THRESHOLD as THRESHOLD,
    anchor_sites,
    as_single_linker,
)
from span_editor.io import load_assigned_inputs, load_parameters, read_corpus
from span_editor.model import SpanModel, build_context
from span_editor.occupancy import predict_profile
from span_editor.tether import TetherSampler

# The extreme of each dial over the range Section S4.2 sweeps, with the
# configured setting carried first as a control. Coordinate tolerance,
# surface distance and anchor jitter are one-sided: the configured value is
# the end of each range.
SETTINGS = (
    ("configured", None),
    ("strand_persistence", 8.0),
    ("strand_persistence", 40.0),
    ("nucleotide_rise", 5.9),
    ("nucleotide_rise", 7.0),
    ("coordinate_tolerance", 96.0),
    ("surface_distance", 8.0),
    ("anchor_jitter", 3.0),
)

POSITIONS = range(1, 21)


def label(dial: str, value: float | None) -> str:
    return dial if value is None else f"{dial} {value:g}"


def run_task(task):
    """Every contour length of one class at one site, under every setting."""
    site, composition, payload = task
    (assigned, parameters, structures, target_surviving, threshold,
     reference, samples) = payload

    sampler = TetherSampler(
        compositions=assigned.compositions,
        n_chains=assigned.sampling.get("tether_chains", 20000),
        seed=assigned.sampling.get("seed", 0),
        target_surviving=target_surviving,
    )
    model = SpanModel(sampler)
    try:
        context = build_context(as_single_linker(reference, site), assigned, structures)
    except (ValueError, FileNotFoundError) as error:
        return site, composition, [
            {"site": site, "slot": slot, "composition": composition, "length": 0,
             "buildable": False, "reason": str(error)}
            for slot in range(len(SETTINGS))
        ]
    if samples:
        context.n_samples = samples
    assert context.closure is None, "the enumeration proposes single-ended fusions"

    # One tether field per candidate, sampled before any dial is touched.
    fields: dict[int, object] = {}
    failures: dict[int, str] = {}
    for length in LENGTHS:
        trial = replace(
            context,
            entry=replace(
                context.entry,
                linker_residues=length,
                linker_composition=composition,
            ),
            _ensembles=context._ensembles,
        )
        try:
            fields[length] = model.sampler.sample(
                linker=trial.entry.linker,
                effector=trial.effector,
                anchor=trial.anchor,
                occupancy=trial.occupancy,
                structure_id=trial.entry.structure_id or "none",
                closure=None,
            )
        except (RuntimeError, ValueError) as error:
            failures[length] = str(error)

    defaults = {
        "strand_persistence": float(parameters.ssdna_persistence),
        "nucleotide_rise": float(assigned.substrate_rise),
        "coordinate_tolerance": float(assigned.observed_spread),
        "surface_distance": float(assigned.surface_distance),
        "anchor_jitter": 0.0,
    }

    rows = []
    for slot, (dial, value) in enumerate(SETTINGS):
        chosen = dict(defaults)
        if dial != "configured":
            chosen[dial] = value
        if context.rise != chosen["nucleotide_rise"]:
            # The ensemble cache is not keyed on the rise, so a change to it
            # invalidates every ensemble held at this site.
            context._ensembles.clear()
            context.rise = chosen["nucleotide_rise"]
        context.observed_spread = chosen["coordinate_tolerance"]
        context.surface_distance = chosen["surface_distance"]

        # The substrate carries no candidate-specific term, so one ensemble
        # serves every candidate at this site under this setting.
        try:
            substrate = context.substrate(
                chosen["strand_persistence"], anchor_jitter=chosen["anchor_jitter"]
            )
        except (ValueError, RuntimeError) as error:
            for length in LENGTHS:
                rows.append({"site": site, "slot": slot, "composition": composition,
                             "length": length, "buildable": False,
                             "reason": f"substrate: {error}"})
            continue

        tuned = replace(parameters, ssdna_persistence=chosen["strand_persistence"])
        for length in LENGTHS:
            if length in failures:
                rows.append({"site": site, "slot": slot, "composition": composition,
                             "length": length, "buildable": False,
                             "reason": failures[length]})
                continue
            try:
                profile = predict_profile(
                    tether=fields[length],
                    substrate=substrate,
                    parameters=tuned,
                    motif=context.motif,
                    sequence=context.sequence,
                    indices=context.indices,
                ).normalised()
            except (ValueError, RuntimeError) as error:
                rows.append({"site": site, "slot": slot, "composition": composition,
                             "length": length, "buildable": False,
                             "reason": str(error)})
                continue
            # Buildable follows the same rule as the enumeration of
            # results/inversion.json, which does not exclude a tied
            # profile, so the configured setting reproduces it.
            rows.append({
                "site": site, "slot": slot, "composition": composition,
                "length": length, "buildable": True,
                "mode": int(profile.mode),
                "window": list(profile.window(threshold)),
                "degenerate": bool(profile.degenerate),
            })
    return site, composition, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/architectures.tsv"))
    parser.add_argument("--assigned", type=Path, default=Path("configs/assigned_inputs.yaml"))
    parser.add_argument("--params", type=Path, default=Path("configs/params.yaml"))
    parser.add_argument("--structures", type=Path, default=Path("data/structures"))
    parser.add_argument("--reference", default="hnhx-ABEmax7.10")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    # The enumeration of results/inversion.json draws to 3000 surviving
    # conformations, which the configured setting here matches.
    parser.add_argument("--target-surviving", type=int, default=3000)
    parser.add_argument("--substrate-samples", type=int, default=0,
                        help="substrate samples per build; 0 uses the configured count")
    parser.add_argument("--jobs", type=int, default=26)
    parser.add_argument("--baseline", type=Path, default=Path("results/inversion.json"),
                        help="the enumeration at the configured substrate, for comparison")
    parser.add_argument("--out", type=Path,
                        default=Path("results/substrate_band_invert.json"))
    args = parser.parse_args(argv)

    fitted = args.params.with_name("fitted.yaml")
    document = yaml.safe_load((fitted if fitted.exists() else args.params).read_text("utf-8"))
    if document.get("status") != "fitted":
        print("no fitted parameters found; run the fit first")
        return 1

    assigned = load_assigned_inputs(args.assigned)
    parameters = load_parameters(args.params)
    corpus = read_corpus(args.corpus)
    reference = next((e for e in corpus if e.entry_id == args.reference), None)
    if reference is None:
        print(f"{args.reference} is not in the corpus")
        return 1

    sites = anchor_sites(assigned, reference.structure_id)
    samples = args.substrate_samples or int(assigned.sampling.get("substrate_samples", 0))
    total = len(sites) * len(COMPOSITIONS) * len(LENGTHS)
    print(f"{len(sites)} attachment sites, {len(COMPOSITIONS)} classes, "
          f"{len(LENGTHS)} contour lengths: {total} candidates")
    print(f"{len(SETTINGS)} substrate settings, {samples} substrate samples per build")
    print()

    payload = (assigned, parameters, args.structures, args.target_surviving,
               args.threshold, reference, samples)
    tasks = [(site, composition, payload)
             for site in sites for composition in COMPOSITIONS]
    print(f"{len(tasks)} tasks over {args.jobs} workers")
    collected: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for site, composition, rows in pool.map(run_task, tasks):
            collected.extend(rows)
            done += 1
            built = sum(1 for row in rows if row.get("buildable"))
            print(f"  [{done:2d}/{len(tasks)}] {site:14s} {composition:12s} "
                  f"{built} of {len(rows)} candidate-settings buildable", flush=True)

    runs = []
    for slot, (dial, value) in enumerate(SETTINGS):
        rows = [row for row in collected if row["slot"] == slot]
        built = [row for row in rows if row.get("buildable")]
        counts = Counter(row["mode"] for row in built)
        reached = sorted(counts)
        runs.append({
            "degenerate_candidates": sum(1 for row in built if row.get("degenerate")),
            "dial": dial,
            "value": value,
            "is_configured": dial == "configured",
            "label": label(dial, value),
            "candidates": len(rows),
            "buildable": len(built),
            "reachable": reached,
            "unreachable": [index for index in POSITIONS if index not in counts],
            "candidates_at_position": {str(index): counts.get(index, 0)
                                       for index in POSITIONS},
        })

    print()
    print(f"{'setting':26s} {'buildable':>10s} {'reachable':>12s}  unreachable")
    for record in runs:
        span = (f"{min(record['reachable'])} to {max(record['reachable'])}"
                if record["reachable"] else "none")
        print(f"  {record['label']:24s} {record['buildable']:10d} {span:>12s}  "
              f"{record['unreachable']}")

    never = set(POSITIONS)
    always = set(POSITIONS)
    for record in runs:
        never &= set(record["unreachable"])
        always &= set(record["reachable"])
    print()
    print(f"unreachable under every setting: {sorted(never)}")
    print(f"reachable under every setting:   {sorted(always)}")

    moved = sorted(set(POSITIONS) - never - always)
    if moved:
        print(f"positions that move between settings: {moved}")
        for index in moved:
            per = ", ".join(
                f"{record['label']}={record['candidates_at_position'][str(index)]}"
                for record in runs
            )
            print(f"  position {index}: {per}")
    else:
        print("no position changes status across the sweep")

    report = {
        "threshold": args.threshold,
        "target_surviving": args.target_surviving,
        "substrate_samples": samples,
        "reference_entry": args.reference,
        "sites": sites,
        "lengths": list(LENGTHS),
        "compositions": list(COMPOSITIONS),
        "parameters": {
            "capture_radius": float(parameters.capture_radius),
            "ssdna_persistence": float(parameters.ssdna_persistence),
            "link_alpha": float(parameters.link_alpha),
        },
        "settings": [{"dial": dial, "value": value} for dial, value in SETTINGS],
        "runs": runs,
        "grid": collected,
        "unreachable_in_every_setting": sorted(never),
        "reachable_in_every_setting": sorted(always),
        "positions_that_move": moved,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
