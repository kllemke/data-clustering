# Command-line interface

## Analyze input

```powershell
python -m data_clustering path\to\dataset.csv
```

The module prints a JSON report to standard output.

## Supported paths

The positional path may be:

- one table file;
- one image, audio, or video file; or
- a directory containing media files.

Example directory analysis:

```powershell
python -m data_clustering path\to\media
```

## Output

Table reports use the `tabular` kind and include:

- detected data types;
- row, column, missing-value, and duplicate-row counts;
- per-column detection profiles;
- outlier candidates;
- uncertainty and missingness indicators;
- time-series profiles;
- multimedia references; and
- algorithm recommendations.

Media reports use the `multimedia` kind and include file type counts,
sizes, available metadata, feature dimensions, and recommendations.

## Errors

Invalid, missing, unsupported, unreadable, or unavailable inputs are reported
through argparse and written to standard error. Common cases include:

- an input path that does not exist;
- an unsupported file extension;
- a missing table driver such as PyArrow;
- a directory with no supported media files; and
- a media file that cannot be read.

Use a pipeline such as `Select-Object` or redirect standard output to a file
for shell processing:

```powershell
python -m data_clustering data.csv | Out-File -Encoding utf8 report.json
```
