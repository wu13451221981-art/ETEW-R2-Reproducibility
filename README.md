# ETEW R2 final reproducibility archive

This release aligns the submitted manuscript and reviewer response with the archived R2 computation. The observation year remains 2018. The original computation date in the supplied manifest is 2026-11-26. This consistency revision updates reporting and figure files without rerunning all model training or dispatch simulations. All raw measurements, processed measurements, archived forecast arrays, trained weights, run-level trajectories, and original execution logs are retained unchanged.

## Current submission files

- `ETEW_Revised_Manuscript.docx`: corrected manuscript, with changes highlighted in yellow.
- `ETEW_Response_to_Reviewers.docx`: corresponding response to the four editor comments.
- `Table_SI_R2.xlsx`: supplementary workbook, unchanged from the supplied R2 archive.
- `article_result_map.json`: figure/table-to-file cross-reference.
- `manifest.json` and `SHA256SUMS.txt`: complete release inventory and file integrity checks. The manifest lists every release file except itself and SHA256SUMS.txt; SHA256SUMS.txt also hashes the manifest, excluding only itself.
- `run/submission_consistency_audit.json`: independent consistency checks on the final Word tables, figures, and preserved math objects.

The four input CSV files are in `raw_sources/`; `source_manifest.json` records their source commit and hashes. The source files are retained as supplied; this release verifies their archived hashes rather than claiming a new remote retrieval.

## Check the frozen release

From the extracted `ETEW_R2_Reproducibility` directory, with Python and the packages in requirements.txt installed:

```bash
sha256sum -c SHA256SUMS.txt
python verify_submission.py
python audit_outputs.py
```

The SHA-256 command is available on Linux or WSL; Python or another SHA-256 utility may be used on other platforms. The audit scripts read the archived results and write audit JSON files. Run the integrity check first, and perform any regeneration in a separate working copy to keep the frozen release unchanged.

## Recompute reporting outputs

```bash
python report_metrics.py
python make_figures.py --figure 5
python build_manuscript.py
python verify_submission.py
```

The reporting script calculates the protected MAPE from the 181 archived test origins and computes the paired, two-sided Wilcoxon tests with Holm correction for the two specified contrasts. Both adjusted p-values equal 3.725290298461914e-09. It also aggregates the nine sweep-specific semantic DMPC conditions. The 810 sweep records cover 720 distinct seeded configurations: the two sweeps each contain the same 90 cases at 10% packet loss and 0.08 s latency. Figure 5 uses realized PCC exchange. The other figures retain their R2 plot files; all six PNGs are embedded byte-for-byte in the final Word manuscript.

`build_manuscript.py` applies the targeted consistency corrections to the preserved pre-correction Word documents using the frozen reporting outputs. It is not a general manuscript generator for arbitrary future experimental results. `legacy/` contains superseded materials retained for traceability, not additional current study results.

## Optional full computation

The archived workflow is `prepare_data.py`, `forecast.py`, `dispatch.py`, `report_metrics.py`, `audit_outputs.py`, and `make_figures.py`, orchestrated by `run_all.py`. Execute it in a separate copy with the documented dependencies. A full execution replaces run-level files and figure outputs; measured benchmark timings may differ across systems. The current paper and supplementary workbook refer to the frozen supplied R2 experiment, not an arbitrary subsequent run. A new simulation release would require corresponding regenerated reporting files, workbook, Word documents and a new manifest. The source preparation and simulation logs retain their original provenance; no new full-execution log has been fabricated.
