"""The accessible band across the assigned persistence range of every linker class.

The accessibility result is an enumeration over attachment sites, composition
classes and contour lengths, run at one persistence value per class. Two of those
classes carry wide bands: polyproline spans 20 to 130 angstrom by method and the
helical class 150 to 250. The band for the flexible classes has been walked on
the corpus entries, but not through the enumeration, which is where the claim
about unreachable positions is made.

This walks it. Each class is set to the low and high end of its own reported range
in turn and its candidates are re-enumerated, while the other classes stay at their
assigned values and are read from the enumeration already recorded in
results/inversion.json. Every combination of class, persistence and attachment site
is an independent task, so the whole sweep runs in one pool rather than one
enumeration at a time.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import yaml

from span_editor.invert import (
    ENUMERATION_COMPOSITIONS as COMPOSITIONS,
    ENUMERATION_LENGTHS as LENGTHS,
    WINDOW_THRESHOLD as THRESHOLD,
    anchor_sites,
    scan_attachment_site,
)
from span_editor.io import load_assigned_inputs, load_parameters, read_corpus


def band_values(composition) -> list[float]:
    """Low end, assigned value and high end of a class's reported range."""
    assigned = round(float(composition.persistence), 2)
    if not composition.persistence_range:
        return [assigned]
    low, high = (round(float(value), 2) for value in composition.persistence_range)
    return sorted({low, assigned, high})


def run_task(task):
    """One attachment site, one class, one persistence."""
    site, name, persistence, payload = task
    assigned, parameters, structures, target_surviving, threshold, reference = payload
    composition = assigned.compositions[name]
    swapped = dict(assigned.compositions)
    swapped[name] = replace(composition, persistence=persistence)
    rows = scan_attachment_site(
        site,
        reference=reference,
        assigned=replace(assigned, compositions=swapped),
        parameters=parameters,
        structures=structures,
        target_surviving=target_surviving,
        threshold=threshold,
        compositions=(name,),
    )
    return name, persistence, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/architectures.tsv"))
    parser.add_argument("--assigned", type=Path, default=Path("configs/assigned_inputs.yaml"))
    parser.add_argument("--params", type=Path, default=Path("configs/params.yaml"))
    parser.add_argument("--structures", type=Path, default=Path("data/structures"))
    parser.add_argument("--reference", default="hnhx-ABEmax7.10")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--target-surviving", type=int, default=1500)
    parser.add_argument("--jobs", type=int, default=26)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("results/inversion.json"),
        help="the enumeration at the assigned values, for the classes not under test",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/composition_band_invert.json")
    )
    args = parser.parse_args(argv)

    fitted = args.params.with_name("fitted.yaml")
    document = yaml.safe_load((fitted if fitted.exists() else args.params).read_text("utf-8"))
    if document.get("status") != "fitted":
        print("no fitted parameters found; run the fit first")
        return 1
    if not args.baseline.exists():
        print(f"{args.baseline} not found; run the enumeration first")
        return 1

    assigned = load_assigned_inputs(args.assigned)
    parameters = load_parameters(args.params)
    corpus = read_corpus(args.corpus)
    reference = next((e for e in corpus if e.entry_id == args.reference), None)
    if reference is None:
        print(f"{args.reference} is not in the corpus")
        return 1

    sites = anchor_sites(assigned, reference.structure_id)
    baseline_grid = json.loads(args.baseline.read_text("utf-8"))["grid"]
    baseline: dict[str, list[dict]] = defaultdict(list)
    for row in baseline_grid:
        if row.get("composition"):
            baseline[row["composition"]].append(row)

    assigned_values = {
        name: round(float(assigned.compositions[name].persistence), 2)
        for name in COMPOSITIONS
    }
    print(f"{len(sites)} attachment sites, {len(COMPOSITIONS)} classes, "
          f"{len(LENGTHS)} contour lengths")
    print(f"baseline read from {args.baseline}: " + ", ".join(
        f"{name} {len(baseline[name])} rows at {assigned_values[name]:g} A"
        for name in COMPOSITIONS))
    print(f"surviving conformations per draw for this sweep: {args.target_surviving}")
    print()

    payload = (
        assigned,
        parameters,
        args.structures,
        args.target_surviving,
        args.threshold,
        reference,
    )
    tasks = []
    for name in COMPOSITIONS:
        for persistence in band_values(assigned.compositions[name]):
            if persistence == assigned_values[name]:
                continue
            for site in sites:
                tasks.append((site, name, persistence, payload))
    print(f"{len(tasks)} tasks: "
          + ", ".join(
              f"{name} at {value:g} A"
              for name in COMPOSITIONS
              for value in band_values(assigned.compositions[name])
              if value != assigned_values[name]
          ))
    print()

    produced: dict[tuple[str, float], list[dict]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for name, persistence, rows in pool.map(run_task, tasks):
            produced[(name, persistence)].extend(rows)
            built = sum(1 for row in rows if row["buildable"])
            print(f"  {name:12s} {persistence:7.2f} A  one site done, {built} buildable")

    runs = []
    indices = list(range(1, reference.spacer_length + 1))
    for name in COMPOSITIONS:
        for persistence in band_values(assigned.compositions[name]):
            if persistence == assigned_values[name]:
                own = baseline[name]
            else:
                own = produced[(name, persistence)]
            grid = list(own)
            for other in COMPOSITIONS:
                if other != name:
                    grid.extend(baseline[other])

            built = [row for row in grid if row["buildable"]]
            reached: dict[int, int] = defaultdict(int)
            for row in built:
                reached[row["mode"]] += 1
            in_class = [row for row in built if row["composition"] == name]
            class_modes = sorted({row["mode"] for row in in_class})
            unreachable = [index for index in indices if index not in reached]

            record = {
                "composition": name,
                "persistence": persistence,
                "is_assigned": persistence == assigned_values[name],
                "buildable": len(built),
                "buildable_in_class": len(in_class),
                "reachable": sorted(reached),
                "reachable_in_class": class_modes,
                "unreachable": unreachable,
                "density": {str(mode): reached[mode] for mode in sorted(reached)},
            }
            runs.append(record)

    print()
    print(f"{'class':12s} {'persistence':>12s} {'buildable':>10s} {'in class':>9s} "
          f"{'reachable':>12s}  class reaches")
    for record in runs:
        marker = "*" if record["is_assigned"] else " "
        span = f"{min(record['reachable'])} to {max(record['reachable'])}"
        print(
            f"{record['composition']:12s} {record['persistence']:11.2f}{marker} "
            f"{record['buildable']:10d} {record['buildable_in_class']:9d} "
            f"{span:>12s}  {record['reachable_in_class']}"
        )
    print("* the assigned value, read from the baseline enumeration")

    never = set(indices)
    always = set(indices)
    for record in runs:
        never &= set(record["unreachable"])
        always &= set(record["reachable"])
    boundary = sorted(set(indices) - never - always)

    print()
    print(f"unreachable in every run across every band: {sorted(never)}")
    print(f"reachable in every run across every band:   {sorted(always)}")
    print(f"positions that change between runs:         {boundary}")

    report = {
        "reference_entry": args.reference,
        "sites": sites,
        "lengths": list(LENGTHS),
        "compositions": list(COMPOSITIONS),
        "threshold": args.threshold,
        "target_surviving": args.target_surviving,
        "baseline": str(args.baseline),
        "parameters": parameters.as_dict(),
        "runs": runs,
        "unreachable_in_every_run": sorted(never),
        "reachable_in_every_run": sorted(always),
        "boundary_positions": boundary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
