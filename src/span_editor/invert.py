"""The inverse problem: which tether puts the window where it is wanted.

Given a target window, the model is run forward over a grid of candidate
linkers and the candidates are ranked by how closely the predicted profile
matches. The comparison that matters is against the modal linker, since
reported constructs cluster on a few lengths and proposing the most common one
already scores well against a loose tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .model import ArchitectureContext, SpanModel, build_context
from .occupancy import ModelParameters, Profile
from .tether import LinkerSpec, TetherSampler

__all__ = [
    "ENUMERATION_COMPOSITIONS",
    "ENUMERATION_LENGTHS",
    "WINDOW_THRESHOLD",
    "InversionResult",
    "anchor_sites",
    "as_single_linker",
    "candidate_linkers",
    "invert_window",
    "reachable_positions",
    "scan_attachment_site",
]

# The enumeration the accessibility result is taken over: every attachment site
# a structure resolves, three composition classes and seven contour lengths.
ENUMERATION_LENGTHS = (4, 8, 12, 16, 24, 32, 48)
ENUMERATION_COMPOSITIONS = ("xten", "polyproline", "helical")
WINDOW_THRESHOLD = 0.5


@dataclass(frozen=True)
class InversionResult:
    linker: LinkerSpec
    predicted_mode: int
    predicted_width: int
    mode_error: int
    shape_error: float

    def as_dict(self) -> dict:
        return {
            "linker_residues": self.linker.n_residues,
            "linker_composition": self.linker.composition,
            "predicted_mode": self.predicted_mode,
            "predicted_width": self.predicted_width,
            "mode_error": self.mode_error,
            "shape_error": self.shape_error,
        }


def candidate_linkers(
    compositions: list[str], lengths: range | list[int]
) -> list[LinkerSpec]:
    """Every combination of composition class and contour length in residues."""
    return [
        LinkerSpec(n_residues=int(length), composition=composition)
        for composition in compositions
        for length in lengths
    ]


def _with_linker(context: ArchitectureContext, linker: LinkerSpec) -> ArchitectureContext:
    entry = replace(
        context.entry,
        linker_residues=linker.n_residues,
        linker_composition=linker.composition,
    )
    return replace(context, entry=entry, _ensembles=context._ensembles)


def invert_window(
    model: SpanModel,
    context: ArchitectureContext,
    parameters: ModelParameters,
    target: Profile | int,
    candidates: list[LinkerSpec],
) -> list[InversionResult]:
    """Rank candidate linkers by how well they reproduce a target window.

    target may be a full profile or a single mode. Results are sorted by mode
    error first and shape error second, so a candidate that puts the window in
    the right place is preferred over one that matches an overall shape while
    peaking elsewhere.
    """
    if isinstance(target, Profile):
        target_mode = target.mode
        target_profile: Profile | None = target.normalised()
    else:
        target_mode = int(target)
        target_profile = None

    results = []
    for linker in candidates:
        trial = _with_linker(context, linker)
        predicted = model.predict(trial, parameters).normalised()
        shape_error = float("nan")
        if target_profile is not None:
            shared = np.intersect1d(predicted.indices, target_profile.indices)
            if shared.size:
                left = predicted.values[np.isin(predicted.indices, shared)]
                right = target_profile.values[np.isin(target_profile.indices, shared)]
                shape_error = float(np.mean((left - right) ** 2))
        results.append(
            InversionResult(
                linker=linker,
                predicted_mode=predicted.mode,
                predicted_width=predicted.width(),
                mode_error=abs(predicted.mode - target_mode),
                shape_error=shape_error,
            )
        )

    return sorted(
        results,
        key=lambda item: (
            item.mode_error,
            item.shape_error if np.isfinite(item.shape_error) else 0.0,
        ),
    )


def reachable_positions(
    model: SpanModel,
    context: ArchitectureContext,
    parameters: ModelParameters,
    candidates: list[LinkerSpec],
    threshold: float = 0.5,
) -> dict[int, list[LinkerSpec]]:
    """Map each protospacer position to the linkers that put the window on it."""
    reachable: dict[int, list[LinkerSpec]] = {}
    for linker in candidates:
        trial = _with_linker(context, linker)
        profile = model.predict(trial, parameters).normalised()
        for index, value in zip(profile.indices, profile.values):
            if value >= threshold:
                reachable.setdefault(int(index), []).append(linker)
    return reachable


def anchor_sites(assigned, accession: str) -> list[str]:
    """Attachment sites a deposited structure resolves, in name order."""
    settings = assigned.structure_geometry.get(accession, {})
    return sorted((settings.get("anchor_sites") or {}))


def as_single_linker(entry, site: str):
    """The entry as a terminal fusion at one attachment site.

    A search over where to attach asks for one connection, so an entry that
    carries two is reduced to the first. Insertions are therefore proposed as
    single-ended fusions and would need a second specification before they
    could be built.
    """
    return replace(
        entry,
        entry_id=f"{entry.entry_id}@{site}",
        anchor_site=site,
        return_site="",
        return_residues=0,
        effector=entry.effector.replace("_inserted", ""),
    )


def scan_attachment_site(
    site: str,
    reference,
    assigned,
    parameters: ModelParameters,
    structures: Path,
    target_surviving: int,
    threshold: float = WINDOW_THRESHOLD,
    seed: int | None = None,
    lengths: tuple[int, ...] = ENUMERATION_LENGTHS,
    compositions: tuple[str, ...] = ENUMERATION_COMPOSITIONS,
) -> list[dict]:
    """Every composition and contour length at one attachment site.

    One worker holds one site, so the occupancy map and the substrate ensemble
    are built once and shared across the whole scan at that site.
    """
    sampler = TetherSampler(
        compositions=assigned.compositions,
        n_chains=assigned.sampling.get("tether_chains", 20000),
        seed=assigned.sampling.get("seed", 0) if seed is None else seed,
        target_surviving=target_surviving,
    )
    model = SpanModel(sampler)
    try:
        context = build_context(as_single_linker(reference, site), assigned, structures)
    except (ValueError, FileNotFoundError) as error:
        return [
            {
                "site": site,
                "buildable": False,
                "reason": str(error),
                "composition": "",
                "length": 0,
            }
        ]

    rows = []
    for composition in compositions:
        for length in lengths:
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
                profile = model.predict(trial, parameters).normalised()
            except RuntimeError as error:
                rows.append(
                    {
                        "site": site,
                        "composition": composition,
                        "length": length,
                        "buildable": False,
                        "reason": str(error),
                    }
                )
                continue
            rows.append(
                {
                    "site": site,
                    "composition": composition,
                    "length": length,
                    "buildable": True,
                    "mode": int(profile.mode),
                    "window": list(profile.window(threshold)),
                    "width": int(profile.width(threshold)),
                }
            )
    return rows
