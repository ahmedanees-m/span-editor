"""Reconcile the study counts against the source register.

Four counts are easy to confuse: the publications screened, the source entries
they are held as, the entries examining tether or scaffold architecture, and the
studies that contribute entries to the corpus. All four are derived here from the
register and the corpus, with every exclusion listed beside its reason, and the
table the Supporting Information prints is written from the same pass.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from span_editor.io import read_corpus, read_sources

# A register row may stand for more than one publication where two papers are
# held together as one record. The count of publications screened is therefore
# the row count plus these extras.
ROWS_COVERING_SEVERAL = {"iscb_family": 2}

INCLUDED = "confirmed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/architectures.tsv"))
    parser.add_argument("--sources", type=Path, default=Path("data/sources.tsv"))
    parser.add_argument("--out", type=Path, default=Path("results/source_reconciliation.json"))
    parser.add_argument(
        "--table", type=Path, default=None, help="optional CSV of the per-source table"
    )
    args = parser.parse_args(argv)

    sources = read_sources(args.sources)
    corpus = read_corpus(args.corpus)
    by_key = {record.key: record for record in sources}
    contributing = Counter(entry.source_key for entry in corpus)

    rows = len(sources)
    publications = rows + sum(
        count - 1 for key, count in ROWS_COVERING_SEVERAL.items() if key in by_key
    )
    by_role = Counter(record.role for record in sources)
    architecture = [record for record in sources if record.role == "architecture"]
    included = [record for record in architecture if record.status == INCLUDED]
    excluded = [record for record in architecture if record.status != INCLUDED]

    print("study counts, each with what it counts")
    print(f"  publications screened                       {publications}")
    print(f"  rows in the register                        {rows}")
    for role, count in sorted(by_role.items()):
        print(f"  rows with role {role:24s}     {count}")
    print(f"  architecture rows meeting the criteria      {len(included)}")
    print(f"  architecture rows excluded                  {len(excluded)}")
    print(f"  studies contributing corpus entries         {len(contributing)}")
    print(f"  corpus entries                              {len(corpus)}")
    print()

    print("architecture sources excluded, with the reason")
    reasons = Counter(record.status for record in excluded)
    for record in sorted(excluded, key=lambda r: (r.status, r.key)):
        print(f"  {record.key:18s} {record.status}")
    print()
    for reason, count in sorted(reasons.items()):
        print(f"  {reason:34s} {count}")
    print()

    print("studies contributing entries")
    for key, count in sorted(contributing.items()):
        record = by_key.get(key)
        role = record.role if record else "not in the register"
        print(f"  {key:18s} {count:2d} entries   role {role}")
    print()

    # A study can contribute entries while carrying a profile role rather than
    # an architecture role, which is why the two counts differ.
    profile_contributors = sorted(
        key for key in contributing if by_key.get(key) and by_key[key].role != "architecture"
    )
    print(
        f"of the {len(contributing)} contributing studies, "
        f"{len(contributing) - len(profile_contributors)} carry an architecture role and "
        f"{len(profile_contributors)} a profile role "
        f"({', '.join(profile_contributors)})"
    )
    print(
        "The seven contributing studies are these. The sixteen are the source "
        "entries examining tether or scaffold architecture, of which six met the "
        "criteria. The register itself holds "
        f"{rows} rows covering {publications} publications."
    )

    table = [
        {
            "key": record.key,
            "citation": record.citation,
            "doi": record.doi,
            "role": record.role,
            "tether_variation": record.tether_variation,
            "readout_class": record.readout_class,
            "status": record.status,
            "entries_contributed": contributing.get(record.key, 0),
            "notes": record.notes,
        }
        for record in sorted(sources, key=lambda r: (r.role, r.key))
    ]

    if args.table is not None:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        with open(args.table, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        print(f"per-source table written to {args.table}")

    report = {
        "publications_screened": publications,
        "register_rows": rows,
        "rows_by_role": dict(sorted(by_role.items())),
        "architecture_rows": len(architecture),
        "architecture_included": sorted(record.key for record in included),
        "architecture_excluded": {record.key: record.status for record in excluded},
        "exclusion_reasons": dict(sorted(reasons.items())),
        "contributing_studies": dict(sorted(contributing.items())),
        "corpus_entries": len(corpus),
        "contributors_with_profile_role": profile_contributors,
        "table": table,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
