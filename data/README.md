Place the de-identified incident-level NVDRS analysis CSV here before running the workflow.

The default workflows expect:

- `data/multilabel_8_concat_incident.csv` for the full analysis.
- `data/smoke_multilabel_8_concat_incident.csv` for the optional smoke-test profile.

The CSV is not included because it contains restricted NVDRS narrative data. Required columns include `IncidentID`, `NarrativeConcat`, `SiteID`, date/year fields used by `split_temp_jur.py`, and the eight manuscript label columns ending in `_c`.
