# MATILDA regression instance space (reference)

Downloaded from the MATILDA "Footprint Analysis / Regression" page
(https://matilda.unimelb.edu.au/matilda/showOurInstanceSpace, 29/10/2026).

| file | content |
|---|---|
| `metadata_matilda.csv` | metadata offered by the page: 7,693 instances, 34 features, 14 algorithms (NMAE, lower is better), `source` |
| `instancespace-data.zip` | not in git (13.6 MB): the page's instance-space data, downloaded in a browser from https://matilda.unimelb.edu.au/matilda/matildadata/regression/instance-space/instancespace-data.zip (the server blocks scripted downloads); sha256 `31eaba2481d396ceb578a3ac758a2ece04659f83201ae1b49ff0c131d01c6a4f`. MATLAB `model.mat` (options in `model.opts`), `workspace.mat` and the CSV outputs; its `metadata.csv` is byte-identical to `metadata_matilda.csv` |
| `coordinates.csv` | the page's coordinates download; identical to the zip's |
| `matilda_results.pdf`, `matilda_results.html` | the page as printed and as saved (the HTML has no data: the tables load through JavaScript) |
| `Feature-distribution*.png` | the page's scatter plots coloured by the 7 features (`Feature-distribution.png` is m5, `-1` is l1_a, `-2` is c5) |
| `footprints_transcribed_from_screen.csv` | footprint table typed from the screen (matches the zip's `footprint_performance.csv`) |
| `parsed/` | written by `scripts/parse_matilda_regression.py`: projection matrix, footprints, SVM table, options as JSON, and `indexes.csv` (one-based rows of `metadata_matilda.csv` kept by the page's `selvars.fileidx`, rebuilt from `model.data.instlabels`; the index file itself is not in the zip) |

The scripts read the zip extracted to `matilda_output/instancespace-data/`
(ignored by git):

    unzip -n instancespace-data.zip -d matilda_output/instancespace-data
