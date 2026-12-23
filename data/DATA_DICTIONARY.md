# Data dictionary

Two tables. `sources.tsv` registers the studies counted before curation
began. `architectures.tsv` is the corpus: one row per architecture per readout.

Values in `architectures.tsv` are read from a primary figure or supplementary
table, and the `panel` column records which one.

## sources.tsv

| Column | Values | Meaning |
|---|---|---|
| `key` | short identifier | Used as `source_key` in the corpus and as the cluster label in bootstrap resampling |
| `citation` | free text | Author, journal, year, volume and pages where known |
| `doi` | DOI or blank | Present once the bibliographic record has been resolved against Crossref |
| `role` | `architecture`, `profile`, `external` | Architecture sources vary the tether. Profile sources supply per-position windows but vary deaminase or PAM variant. External sources are TALE-system work used as a check |
| `tether_variation` | free text, `none` | What the study varies |
| `readout_class` | `amplicon_sequencing`, `functional_selection`, `plant_system`, `in_vitro_deamination`, `sanger_deconvolution`, `not_applicable` | Determines whether entries from this source may be fitted. Only amplicon sequencing may. `not_applicable` marks a source that reports no measurement of its own. Gel-based deamination on purified protein and Sanger traces deconvolved by EditR give a window but are not fitted against |
| `status` | `confirmed`, `linker_lengths_unavailable`, `linker_composition_unavailable`, `insertion_residues_unavailable`, `effector_geometry_missing`, `no_structure`, `no_tether_variation`, `outside_the_model`, `no_primary_data` | Whether the entry has been checked against the primary, and where it has, what stopped it being curated. The four unavailable states all mean the same thing in practice: what the model needs is in a figure panel or a supplementary file rather than in the text or a table. `no_structure` means no R-loop structure is assigned for that ortholog, `outside_the_model` means the study varies something a tether model does not represent, and `no_primary_data` marks a review. `analysis/source_reconciliation.py` derives the study counts from this column |
| `notes` | free text | Restrictions that apply to entries drawn from this source |

## architectures.tsv

| Column | Values | Meaning |
|---|---|---|
| `entry_id` | short identifier | Unique per row |
| `source_key` | key from `sources.tsv` | Bootstrap resampling is over this column, not over architectures |
| `editor` | free text | Construct name as reported |
| `ortholog` | `SpCas9`, `SaCas9`, `SpG`, `SpRY`, `Cas12a`, `Nme2Cas9`, `IscB` | Cas protein family |
| `anchor_site` | key from `anchor_sites` in `configs/assigned_inputs.yaml` | Which residue of the Cas protein the linker leaves from. The names are per structure; a site with no entry for the structure the row cites is an error |
| `linker_residues` | integer | Contour length in residues. Zero means the source reports none. See below for where each value comes from |
| `linker_composition` | key from `configs/assigned_inputs.yaml` | Composition class, which sets the persistence length |
| `effector` | key from `configs/assigned_inputs.yaml` | Deaminase or other tethered domain |
| `label` | `tether_varied`, `effector_varied`, `scaffold_perturbed`, `both`, `none` | See below |
| `readout_class` | as in `sources.tsv` | Non-sequencing entries are evaluated but never fitted |
| `tier` | `A`, `B`, `C` | Evidence tier for the transfer hypothesis |
| `spacer_length` | integer | Protospacer length in nucleotides |
| `numbering` | `pam_distal`, `pam_proximal` | Which end position 1 sits at. Cas9 windows are quoted from the PAM-distal end and Cas12a windows from the PAM-proximal end |
| `structure_id` | PDB accession | Structure used for the anchor frame and excluded volume |
| `scaffold_variant` | key from `scaffold_variants`, or blank | Residue ranges the architecture removes from the Cas protein |
| `return_site` | anchor site, or blank | For a domain inserted into the protein rather than fused to a terminus, the residue the chain runs back to |
| `return_residues` | integer | Contour length of that return linker, in residues. Zero for a terminal fusion |
| `split` | `fit`, `held_out` | Terminal fusions in the SpCas9 family fit; everything else is held out |
| `panel` | free text | Figure or table the values were read from |
| `observed_profile` | `index:value;index:value;...` | Per-position editing, in protospacer index for the stated numbering |
| `observed_window` | `first-last`, or blank | The reported editing window as a span of protospacer positions, for sources that quote one instead of releasing a table |
| `observed_width` | integer, or blank | The reported width in nucleotides, where a source states a width without stating where the window sits |

### Linker length is recorded in residues, never by name

The name XTEN is used in the literature for a 16-residue linker in BE3 and for a
32-residue linker in the BE4max family.

Where each value comes from, since not every source states one:

| Source | Basis |
|---|---|
| Komor et al. 2016 | Stated in the text as GGS, (GGS)3, a 16-residue XTEN and (GGS)7 |
| Wang et al. 2019 | Stated as 16, 8 and 3 residues on one side and 32, 20 and 5 on the other |
| Tan et al. 2019 | Stated as the linker sequences themselves, PAP through PAPAPAP |
| Villiger et al. 2021 | The GGS and SGG linkers flanking the insertion are stated; the 32 residues on the terminal fusions are the ABEmax architecture |
| Kissling et al. 2025, Huang et al. 2019 | Not stated. The 32 residues come from the ABEmax and ABE8e architecture, which those papers name rather than describe |
| Chen et al. 2022 | Not stated in the paper, read from the deposited sequence of the authors' own plasmid, Addgene 193640: the deaminase, then SGSETPGTSESATPES, then LbCas12a |

### The three labels

`tether_varied` covers a change of linker length, composition or attachment
terminus with the Cas protein and effector unchanged.

`effector_varied` covers a change of deaminase active site or truncation with
the tether unchanged. The model has no deaminase-identity input; identity
reaches it only through structure selection, active-site offsets and the motif
term.

`scaffold_perturbed` covers a change to the Cas protein itself. Inlays at 1054
and 1246 sit in RuvC and the PAM-interacting domain, replacement of HNH removes
part of the conformational checkpoint, and circular permutants reorganise the
fold. All of these alter DNA binding, R-loop kinetics and residence time, which
enter the model through the global activity scale.

Every architecture in this corpus that moves the effector off a terminus also
carries this label, so no anchor transfer here leaves the Cas protein untouched.

`both` covers entries where tether and effector change together, such as a
linker removal that accompanies a new deaminase.

### Windows reported as spans

Most architecture work does not release a per-position table, reporting where
the window sits or how wide it is against the terminal fusion measured in the
same experiment. `observed_window` and `observed_width` carry those, and an
entry may have either, both or neither.

An entry with neither is still curated when it is the reference its source
compares everything else against, or when the reported result is that the
construct does not edit at all.

### Domains inserted rather than fused

A deaminase put in place of a domain the editor already carried, or inlaid into
a surface loop, is held at both ends. `anchor_site` names the residue the chain
leaves from, `return_site` the residue it runs back to, `linker_residues` and
`return_residues` the two contour lengths. The effector entry for such a row is
measured from its other junction, since the incoming chain arrives at the end
the terminal-fusion geometry departs from.

### Profiles

Values are per-position editing as reported, on whatever scale the source
reports. Comparisons normalise within a profile, so the absolute scale does not
need to be uniform across sources. Positions absent from a source panel are
left out of the string rather than entered as zero.

## Configuration

`configs/params.yaml` holds the search bounds and two conventions.

`link.reference_radius` fixes what the saturation index is measured against. The
index is the link steepness multiplied by the largest capture probability in the
training subset, which makes it comparable between runs where the raw steepness
is not: capture probability depends on how densely the tether and the substrate
were sampled. The index is the argument of the exponential at the peak, and well
below one the link is close to linear.

The peak is taken at the reference radius rather than at whichever radius the
search is visiting.

`link.profile_scale` fixes how the reporting scale of a source is removed before
profiles are compared. The multiplicative constant that minimises the squared
error is solved per entry in closed form over every position, and is never
carried between entries, so it adds nothing to the fitted parameter count.

`configs/assigned_inputs.yaml` holds the inputs that are assigned, not fitted:
persistence lengths, coarse radii, effector geometry, per-structure chain
assignments and the choice of structure per ortholog. Each entry carries its
value, the span of reported values where one is cited, and the source it is read
from.

## Example rows

`architectures.example.tsv` holds generated rows used to exercise the pipeline
and the tests. The profiles in it were not measured and must not appear in any
analysis that carries a claim.
