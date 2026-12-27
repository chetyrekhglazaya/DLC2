# DLC Assignment 2: Operation Night Shift

Two detectors: a character-level CNN for phishing URLs and a GRU for anomalous HDFS log sequences.
Labels everywhere: 1 = phishing / anomaly, 0 = legitimate / normal.

## Setup

Python 3.10 or newer.

    pip install -r requirements.txt notebook

## Datasets (not included)

Put them in `data/`; subfolders are searched automatically.

- `PhiUSIIL_Phishing_URL_Dataset.csv` (UCI repository, id 967)
- `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` (Loghub, `HDFS_v1.zip`, folder `preprocessed`)

## Run order

1. `01_urls_baseline.ipynb`: exploration, domain split, TF-IDF baseline, format check
2. `02_char_cnn.ipynb`: CNN training and test results
3. `03_redteam.ipynb`: red-team URLs
4. `04_hdfs_rnn.ipynb`: count baseline, GRU, order test, examples
5. `05_handover.ipynb`: runs `predict.py`, forecast numbers, writes `requirements.txt` with versions

Models and thresholds are saved in `models/`, figures and metrics in `results/`.

## Scoring new data

    python predict.py input.csv output.csv

The input needs a column `url` or a column `events` (for example `E5 E22 E5 E11`).
The output has the same rows plus `score` (0 to 1) and `alert` (0 or 1).
