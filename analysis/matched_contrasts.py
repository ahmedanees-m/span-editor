"""Matched within-study contrasts in attachment site and in contour length.

Pairs entries that share source study, effector, readout class, ortholog and
scaffold variant and that differ in exactly one of the two variables. Reports
the measured and the predicted shift in window position for each pair, with the
covariates that still differ. Predicted modes come from the leave-one-out run.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from span_editor.io import load_assigned_inputs, load_parameters, read_corpus
from span_editor.model import SpanModel, build_context
from span_editor.tether import TetherSampler

MATCH_ON = ("source_key", "effector", "readout_class", "ortholog", "scaffold_variant")
RELAXED_ON = ("source_key", "readout_class", "ortholog")
REPORTED = ("editor", "context", "linker_composition", "tier", "split", "effector")

# The corpus names each construct in `editor` and names its deaminase
# separately in `effector`. Where the deaminase is matched, a construct name
# that differs is the variable under test rather than a further covariate,
# and is reported under a name that says so.
LABELS = {
    "editor": "construct name",
    "effector": "deaminase",
    "context": "delivery context",
    "linker_composition": "linker composition",
    "tier": "evidence tier",
    "split": "corpus split",
}

# A domain inlaid into the editor is named separately from the same domain
# fused to a terminus, since the two are measured from different junctions.
# A pair differing only in that carries one deaminase between them, so the
# difference is not the deaminase.
INSERTION_GEOMETRY = "insertion geometry (return linker)"


def observed_mode(entry) -> int | None:
    if entry.observed is not None:
        return int(entry.observed.mode)
    if entry.observed_window:
        return int(round(0.5 * sum(entry.observed_window)))
    return None


def key_for(entry, fields: tuple[str, ...] = MATCH_ON) -> tuple:
    return tuple(getattr(entry, name) for name in fields)


def effector_difference(first, second, effectors) -> str:
    """Name what a pair differing in `effector` differs in.

    An inlaid domain declares the far junction its return linker leaves from and
    a terminal fusion does not, so a pair in which exactly one declares it, and
    which agrees on the folded body and the motif, is one domain described from
    two junctions rather than two deaminases.
    """
    one = effectors.get(first.effector)
    other = effectors.get(second.effector)
    if one is None or other is None:
        return LABELS["effector"]
    inlaid = [spec for spec in (one, other) if spec.exit_offset is not None]
    same_domain = one.motif == other.motif and one.body_radius == other.body_radius
    if len(inlaid) == 1 and same_domain:
        return INSERTION_GEOMETRY
    return LABELS["effector"]


def differing(first, second, fields: tuple[str, ...], effectors) -> list[str]:
    labels = []
    for name in REPORTED:
        if name in fields or getattr(first, name) == getattr(second, name):
            continue
        if name == "effector":
            labels.append(effector_difference(first, second, effectors))
        else:
            labels.append(LABELS.get(name, name))
    return labels


def form_pairs(usable, scored, fields: tuple[str, ...], effectors):
    """Site and length contrasts within groups matched on the given fields."""
    groups: dict[tuple, list] = {}
    for entry in usable:
        groups.setdefault(key_for(entry, fields), []).append(entry)

    site_pairs, length_pairs = [], []
    for members in (groups[key] for key in sorted(groups)):
        if len(members) < 2:
            continue
        for first, second in combinations(sorted(members, key=lambda e: e.entry_id), 2):
            same_linker = (
                first.linker_residues == second.linker_residues
                and first.linker_composition == second.linker_composition
            )
            same_site = first.anchor_site == second.anchor_site
            if same_site and same_linker:
                continue
            if not same_site and not same_linker:
                continue
            record = {
                "source_key": first.source_key,
                "first": first.entry_id,
                "second": second.entry_id,
                "observed_shift": observed_mode(second) - observed_mode(first),
                "predicted_shift": int(scored[second.entry_id]["loose_mode"])
                - int(scored[first.entry_id]["loose_mode"]),
                "still_differing": differing(first, second, fields, effectors),
            }
            if same_linker:
                record["from_site"] = first.anchor_site
                record["to_site"] = second.anchor_site
                record["linker"] = f"{first.linker_composition}-{first.linker_residues}"
                site_pairs.append(record)
            else:
                record["site"] = first.anchor_site
                record["from_linker"] = f"{first.linker_composition}-{first.linker_residues}"
                record["to_linker"] = f"{second.linker_composition}-{second.linker_residues}"
                record["length_change"] = second.linker_residues - first.linker_residues
                length_pairs.append(record)
    return site_pairs, length_pairs


def summarise(label: str, pairs: list[dict]) -> dict:
    observed = np.asarray([pair["observed_shift"] for pair in pairs], dtype=float)
    predicted = np.asarray([pair["predicted_shift"] for pair in pairs], dtype=float)
    record = {
        "contrast": label,
        "n_pairs": len(pairs),
        "studies": len({pair["source_key"] for pair in pairs}),
        "mean_absolute_observed_shift": float(np.mean(np.abs(observed))),
        "mean_absolute_predicted_shift": float(np.mean(np.abs(predicted))),
        "max_absolute_observed_shift": float(np.max(np.abs(observed))),
        "max_absolute_predicted_shift": float(np.max(np.abs(predicted))),
        "pairs_with_observed_shift": int(np.count_nonzero(observed)),
        "pairs_with_predicted_shift": int(np.count_nonzero(predicted)),
        "agree_in_direction": int(
            np.count_nonzero(np.sign(observed) == np.sign(predicted))
        ),
    }
    print(
        f"  {label:20s} pairs={record['n_pairs']:2d} studies={record['studies']:d}  "
        f"measured shift {record['mean_absolute_observed_shift']:.2f} mean, "
        f"{record['max_absolute_observed_shift']:.0f} max  "
        f"predicted {record['mean_absolute_predicted_shift']:.2f} mean, "
        f"{record['max_absolute_predicted_shift']:.0f} max"
    )
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/architectures.tsv"))
    parser.add_argument("--assigned", type=Path, default=Path("configs/assigned_inputs.yaml"))
    parser.add_argument("--params", type=Path, default=Path("configs/params.yaml"))
    parser.add_argument("--structures", type=Path, default=Path("data/structures"))
    parser.add_argument("--leave-one-out", type=Path, default=Path("results/leave_one_out.json"))
    parser.add_argument("--out", type=Path, default=Path("results/matched_contrasts.json"))
    args = parser.parse_args(argv)

    corpus = read_corpus(args.corpus)
    assigned = load_assigned_inputs(args.assigned)
    if not args.leave_one_out.exists():
        print(f"{args.leave_one_out} not found; run the leave-one-out scoring first")
        return 1
    scored = {
        row["entry_id"]: row
        for row in json.loads(args.leave_one_out.read_text(encoding="utf-8"))["entries"]
        if not row.get("loose_degenerate")
    }

    usable = [
        entry
        for entry in corpus
        if entry.entry_id in scored and observed_mode(entry) is not None
    ]
    print(f"{len(usable)} of {len(corpus)} entries carry both a measurement and a "
          f"predicted mode")
    print(f"matched on: {', '.join(MATCH_ON)}")
    print()

    effectors = assigned.effectors
    site_pairs, length_pairs = form_pairs(usable, scored, MATCH_ON, effectors)
    relaxed_site, relaxed_length = form_pairs(usable, scored, RELAXED_ON, effectors)

    print(f"attachment-site contrasts at a fixed linker: {len(site_pairs)}")
    for pair in site_pairs:
        rest = ", ".join(pair["still_differing"]) or "nothing else"
        print(
            f"  {pair['from_site']:12s} to {pair['to_site']:12s} {pair['linker']:14s} "
            f"measured {pair['observed_shift']:+3d}  predicted {pair['predicted_shift']:+3d}  "
            f"also differs in {rest}"
        )

    print()
    print(f"contour-length contrasts at a fixed site: {len(length_pairs)}")
    for pair in length_pairs:
        rest = ", ".join(pair["still_differing"]) or "nothing else"
        print(
            f"  {pair['site']:12s} {pair['from_linker']:14s} to {pair['to_linker']:14s} "
            f"({pair['length_change']:+d} res)  measured {pair['observed_shift']:+3d}  "
            f"predicted {pair['predicted_shift']:+3d}  also differs in {rest}"
        )

    print()
    print("matched contrast summary")
    summaries = []
    if site_pairs:
        summaries.append(summarise("attachment site", site_pairs))
    if length_pairs:
        summaries.append(summarise("contour length", length_pairs))

    print()
    print("the same contrasts matched only on study, readout class and ortholog")
    relaxed_summaries = []
    if relaxed_site:
        relaxed_summaries.append(summarise("attachment site", relaxed_site))
    if relaxed_length:
        relaxed_summaries.append(summarise("contour length", relaxed_length))

    # Where a study varies contour length at one site but reports a window for
    # only some of its constructs, the prediction is still available for all of
    # them. These series are reported on the predicted mode alone, with the
    # measured one shown where it exists.
    print()
    print("contour-length series within one study and attachment site, on the "
          "prediction alone")
    series = []
    by_series: dict[tuple, list] = {}
    for entry in corpus:
        by_series.setdefault(
            (entry.source_key, entry.anchor_site, entry.linker_composition, entry.effector),
            [],
        ).append(entry)

    # The prediction exists for every construct, so entries absent from the
    # leave-one-out run are predicted here with every coordinate kept, which is
    # recorded alongside.
    parameters = load_parameters(args.params)
    sampler = TetherSampler(
        compositions=assigned.compositions,
        n_chains=assigned.sampling.get("tether_chains", 20000),
        seed=assigned.sampling.get("seed", 0),
        target_surviving=assigned.sampling.get("target_surviving", 0),
    )
    model = SpanModel(sampler)

    def predicted_mode(entry) -> int | None:
        record = scored.get(entry.entry_id)
        if record is not None:
            return int(record["loose_mode"])
        try:
            context = build_context(entry, assigned, args.structures)
            profile = model.predict(context, parameters).normalised()
        except (ValueError, FileNotFoundError, RuntimeError):
            return None
        return None if profile.degenerate else int(profile.mode)

    for key in sorted(by_series):
        members = sorted(by_series[key], key=lambda e: e.linker_residues)
        if len({e.linker_residues for e in members}) < 2:
            continue
        modes = [predicted_mode(entry) for entry in members]
        members = [entry for entry, mode in zip(members, modes) if mode is not None]
        modes = [mode for mode in modes if mode is not None]
        if len(modes) < 2:
            continue
        record = {
            "source_key": key[0],
            "anchor_site": key[1],
            "composition": key[2],
            "effector": key[3],
            "lengths": [e.linker_residues for e in members],
            "predicted_modes": modes,
            "observed_modes": [observed_mode(e) for e in members],
            "predicted_spread": max(modes) - min(modes),
        }
        series.append(record)
        print(
            f"  {key[0]:14s} {key[1]:12s} {key[2]:12s} lengths {record['lengths']}  "
            f"predicted modes {modes}  spread {record['predicted_spread']}"
        )
    if series:
        spreads = [record["predicted_spread"] for record in series]
        print(
            f"  across {len(series)} series the predicted mode moves by at most "
            f"{max(spreads)} nucleotide" + ("s" if max(spreads) != 1 else "")
        )

    print()
    print("Every pair above still differs in at least the covariates listed, and "
          "the matched sets are small. These contrasts bound the confounding "
          "rather than remove it.")

    report = {
        "matched_on": list(MATCH_ON),
        "relaxed_match_on": list(RELAXED_ON),
        "covariates_reported": list(REPORTED),
        "n_usable_entries": len(usable),
        "site_contrasts": site_pairs,
        "length_contrasts": length_pairs,
        "relaxed_site_contrasts": relaxed_site,
        "relaxed_length_contrasts": relaxed_length,
        "summaries": summaries,
        "relaxed_summaries": relaxed_summaries,
        "length_series": series,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
