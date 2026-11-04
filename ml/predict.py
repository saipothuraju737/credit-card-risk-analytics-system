"""Command-line scoring with the saved pipeline:  python -m ml.predict input.csv output.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from config import Config
from services.prediction_service import ModelUnavailable, PredictionService


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    svc = PredictionService(Config.MODEL_DIR)
    try:
        out = svc.predict_batch(pd.read_csv(sys.argv[1], dtype=str), Config.MAX_BATCH_ROWS)
    except ModelUnavailable as e:
        sys.exit(f"ERROR: {e}")
    if "missing_columns" in out:
        sys.exit(f"ERROR: missing columns {out['missing_columns']}")
    out["results"].to_csv(sys.argv[2], index=False)
    print(f"Wrote {len(out['results'])} predictions; {out['invalid_rows']} rows rejected by validation.")


if __name__ == "__main__":
    main()
