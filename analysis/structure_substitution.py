"""How much of the SpCas9 result is a property of the deposition it is read from.

The model reads three things from a structure: the anchor frame of the residue
the effector is fused to, the excluded volume of the protein, and the nucleotides
of the displaced strand that are held by base pairing. All three are properties
of one file as much as of the protein, so what they imply is tested against
every other deposited complex of the same protein.

This compares every cached SpCas9 complex against the one in use. Each is
superposed on the shared protein core, and three quantities are reported: the
deviation of the core, the displacement of each attachment site the model
anchors on, and the change in distance from each attachment site to each
protospacer position where both files resolve the displaced strand there. The
first two need no R-loop at all, so they bound the substitution across every
deposition. The third is available only where the strand is resolved in common.

Depositions resolve different amounts of the displaced strand. One that resolves
less does not thereby disagree; it pins fewer positions and predicts more of
them. Which positions each file resolves is therefore reported alongside, so the
comparison is read against what each file can actually say.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from biotite.sequence import ProteinSequence
from biotite.sequence.align import SubstitutionMatrix, align_optimal
from biotite.structure import filter_amino_acids, filter_nucleotides, superimpose

from span_editor.io import load_assigned_inputs
from span_editor.structures import load_structure

# Protein chain per deposition, read from the entity descriptions. Only the
# SpCas9 complexes are listed; the Cas12a substitution has its own analysis.
PROTEIN_CHAINS = {
    "5F9R": "B",
    "4UN3": "B",
    "4OO8": "A",
    "6O0X": "A",
    "6O0Y": "A",
    "6O0Z": "A",
    "7S38": "P",
    "7Z4C": "B",
    "7Z4E": "B",
    "7Z4G": "B",
    "7Z4H": "B",
    "6VPC": "B",
}

# Displaced-strand chain and the offset from protospacer index to residue
# number, where the file resolves one. An entry of None means the file carries
# no displaced strand the protospacer can be placed on.
STRAND_CHAINS = {
    "5F9R": ("D", 0),
    "6O0X": ("D", 10),
    "6O0Y": ("D", 10),
    "6O0Z": ("D", 10),
    "4UN3": (None, 0),
    "4OO8": (None, 0),
    "7S38": (None, 0),
    "7Z4C": (None, 0),
    "7Z4E": (None, 0),
    "7Z4G": (None, 0),
    "7Z4H": (None, 0),
    "6VPC": ("D", 19),
}

# 6VPC numbers its SpCas9 chain 197 residues ahead of the canonical sequence.
NUMBERING_OFFSET = {"6VPC": 197}


def alpha_carbons(structure, chain: str):
    chosen = structure[filter_amino_acids(structure)]
    chosen = chosen[chosen.chain_id == chain]
    return chosen[chosen.atom_name == "CA"]


def one_letter(chain) -> ProteinSequence:
    return ProteinSequence(
        "".join(ProteinSequence.convert_letter_3to1(name) for name in chain.res_name)
    )


def paired(first, second):
    """Alpha carbons paired by an optimal alignment of the two sequences."""
    matrix = SubstitutionMatrix.std_protein_matrix()
    alignment = align_optimal(
        one_letter(first), one_letter(second), matrix, gap_penalty=(-10, -1)
    )[0]
    trace = alignment.trace
    kept = trace[(trace[:, 0] >= 0) & (trace[:, 1] >= 0)]
    return first[kept[:, 0]], second[kept[:, 1]]


def sugar_coordinates(structure, chain: str, offset: int, spacer: int) -> dict[int, np.ndarray]:
    """C1' of each resolved protospacer position, keyed by protospacer index."""
    if chain is None:
        return {}
    nucleic = structure[filter_nucleotides(structure)]
    chosen = nucleic[(nucleic.chain_id == chain) & (nucleic.atom_name == "C1'")]
    found = {}
    for residue, coord in zip(chosen.res_id, chosen.coord):
        index = int(residue) - offset
        if 1 <= index <= spacer:
            found[index] = np.asarray(coord, dtype=float)
    return found


def residue_coordinate(chain, residue: int) -> np.ndarray | None:
    ids = list(chain.res_id)
    if residue not in ids:
        return None
    return np.asarray(chain.coord[ids.index(residue)], dtype=float)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assigned", type=Path, default=Path("configs/assigned_inputs.yaml"))
    parser.add_argument("--structures", type=Path, default=Path("data/structures"))
    parser.add_argument("--reference", default="5F9R")
    parser.add_argument("--spacer-length", type=int, default=20)
    parser.add_argument(
        "--out", type=Path, default=Path("results/structure_substitution.json")
    )
    args = parser.parse_args(argv)

    assigned = load_assigned_inputs(args.assigned)
    geometry = assigned.structure_geometry.get(args.reference, {})
    sites = dict((geometry.get("anchor_sites") or {}))
    if not sites:
        print(f"{args.reference} carries no attachment sites in {args.assigned}")
        return 1

    reference_path = args.structures / f"{args.reference}.cif.gz"
    if not reference_path.exists():
        print(f"{reference_path} not found; fetch the structures first")
        return 1
    reference = load_structure(reference_path)
    reference_chain = alpha_carbons(reference, PROTEIN_CHAINS[args.reference])
    strand_chain, strand_offset = STRAND_CHAINS[args.reference]
    reference_sugars = sugar_coordinates(
        reference, strand_chain, strand_offset, args.spacer_length
    )

    print(f"reference {args.reference}, protein chain "
          f"{PROTEIN_CHAINS[args.reference]}, {len(reference_chain)} alpha carbons")
    print(f"it resolves protospacer positions "
          f"{sorted(reference_sugars) if reference_sugars else 'none'} "
          f"on the displaced strand")
    print(f"attachment sites the model uses: {', '.join(sorted(sites))}")
    print()

    rows = []
    for accession, protein_chain in sorted(PROTEIN_CHAINS.items()):
        if accession == args.reference:
            continue
        path = args.structures / f"{accession}.cif.gz"
        if not path.exists():
            print(f"{accession}: not cached, skipped")
            continue
        structure = load_structure(path)
        chain = alpha_carbons(structure, protein_chain)
        if len(chain) == 0:
            print(f"{accession}: chain {protein_chain} carries no alpha carbons, skipped")
            continue

        left, right = paired(reference_chain, chain)
        fitted, transform = superimpose(left, right)
        deviation = float(
            np.sqrt(np.mean(np.sum((left.coord - fitted.coord) ** 2, axis=1)))
        )

        moved = chain.copy()
        moved.coord = transform.apply(chain.coord)
        shift = int(NUMBERING_OFFSET.get(accession, 0))

        site_rows = {}
        for name, residue in sorted(sites.items()):
            source = residue_coordinate(reference_chain, int(residue))
            target = residue_coordinate(moved, int(residue) + shift)
            if source is None or target is None:
                site_rows[name] = None
                continue
            site_rows[name] = float(np.linalg.norm(source - target))

        other_chain, other_offset = STRAND_CHAINS.get(accession, (None, 0))
        other_sugars = sugar_coordinates(
            structure, other_chain, other_offset, args.spacer_length
        )
        for index in list(other_sugars):
            other_sugars[index] = transform.apply(other_sugars[index][None, :])[0]
        shared = sorted(set(reference_sugars) & set(other_sugars))

        distance_rows = {}
        for name, residue in sorted(sites.items()):
            source = residue_coordinate(reference_chain, int(residue))
            if source is None or not shared:
                continue
            changes = [
                abs(
                    float(np.linalg.norm(source - other_sugars[index]))
                    - float(np.linalg.norm(source - reference_sugars[index]))
                )
                for index in shared
            ]
            distance_rows[name] = {
                "positions": shared,
                "max_change": float(max(changes)),
                "mean_change": float(np.mean(changes)),
            }

        measured = [value for value in site_rows.values() if value is not None]
        record = {
            "accession": accession,
            "protein_chain": protein_chain,
            "aligned_pairs": int(len(left)),
            "core_rmsd": deviation,
            "numbering_offset": shift,
            "site_displacement": site_rows,
            "max_site_displacement": float(max(measured)) if measured else None,
            "median_site_displacement": float(np.median(measured)) if measured else None,
            "sites_not_resolved": [k for k, v in site_rows.items() if v is None],
            "strand_positions_resolved": sorted(other_sugars),
            "strand_positions_shared": shared,
            "distance_change": distance_rows,
        }
        rows.append(record)
        print(
            f"{accession}  {len(left):4d} pairs  core {deviation:5.2f} A  "
            f"anchor shift median {record['median_site_displacement'] or float('nan'):5.2f} "
            f"max {record['max_site_displacement'] or float('nan'):5.2f} A  "
            f"strand resolved at {record['strand_positions_resolved'] or 'no protospacer position'}"
        )

    print()
    print("attachment-site displacement after superposition, by site")
    print(f"{'site':14s}" + "".join(f"{row['accession']:>8s}" for row in rows))
    for name in sorted(sites):
        line = "".join(
            f"{row['site_displacement'][name]:8.2f}"
            if row["site_displacement"].get(name) is not None
            else f"{'.':>8s}"
            for row in rows
        )
        print(f"{name:14s}{line}")

    shifts = [
        value
        for row in rows
        for value in row["site_displacement"].values()
        if value is not None
    ]
    changes = [
        record["max_change"]
        for row in rows
        for record in row["distance_change"].values()
    ]
    print()
    if shifts:
        print(
            f"over {len(rows)} depositions and {len(shifts)} resolved site "
            f"comparisons, an attachment site moves by a median of "
            f"{np.median(shifts):.2f} angstrom and at most {max(shifts):.2f}"
        )
    if changes:
        print(
            f"where the displaced strand is resolved in common, the distance from "
            f"an attachment site to a protospacer position changes by at most "
            f"{max(changes):.2f} angstrom"
        )
    else:
        print(
            "no other deposition resolves a protospacer position that the reference "
            "also resolves, so the strand comparison is not available and the "
            "substitution is bounded by the protein geometry alone"
        )

    report = {
        "reference": args.reference,
        "spacer_length": args.spacer_length,
        "sites": sites,
        "reference_strand_positions": sorted(reference_sugars),
        "comparisons": rows,
        "median_site_displacement": float(np.median(shifts)) if shifts else None,
        "max_site_displacement": float(max(shifts)) if shifts else None,
        "max_distance_change": float(max(changes)) if changes else None,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
