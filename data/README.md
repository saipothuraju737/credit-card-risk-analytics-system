# data/

Place the dataset here as **`data/UCI_Credit_Card.csv`** (30,000 rows, 25 columns).

- Kaggle: https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset
- UCI: https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients

If you downloaded `UCI_Credit_Card_csv.zip`, unzip it into this folder.

The CSV is git-ignored on purpose: do not commit datasets (size, licensing, privacy hygiene).
Training verifies the file (schema, target column) and records its SHA-256 in `models/metadata.json`.
