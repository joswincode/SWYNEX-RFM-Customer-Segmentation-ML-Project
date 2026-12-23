import argparse
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline import clean_transactions, engineer_customer_features


def predict_customers(
    input_df: pd.DataFrame,
    bundle_path: str = "artifacts/rfm_model_bundle.joblib",
) -> pd.DataFrame:
    bundle = joblib.load(bundle_path)
    cols = bundle["rfm_cols"]

    if {"Invoice", "StockCode", "Quantity", "Price", "InvoiceDate"}.issubset(input_df.columns):
        cleaned, _ = clean_transactions(input_df)
        rfm_df, _ = engineer_customer_features(cleaned)
    else:
        rfm_df = input_df.copy()

    lower = pd.Series(bundle["clip_lower"])[cols]
    upper = pd.Series(bundle["clip_upper"])[cols]

    X_clip = rfm_df[cols].clip(lower=lower, upper=upper, axis=1)
    X_log = np.log1p(X_clip)
    X_trans = bundle["transformer"].transform(X_log)

    model = bundle["model"]
    clusters = model.predict(X_trans)
    min_dist = model.transform(X_trans).min(axis=1)

    out = rfm_df.copy()
    out["Cluster"] = clusters
    out["Segment"] = out["Cluster"].map(bundle["segment_map"])
    out["Recommended_Action"] = out["Segment"].map(bundle["action_map"])
    out["Centroid_Distance"] = np.round(min_dist, 4)
    return out


def main():
    parser = argparse.ArgumentParser(description="Predict RFM customer segments.")
    parser.add_argument("--input", required=True, help="Path to customer RFM CSV or raw transaction CSV.")
    parser.add_argument("--output", default="artifacts/predictions.csv", help="Output CSV path.")
    parser.add_argument("--bundle", default="artifacts/rfm_model_bundle.joblib", help="Saved model bundle.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    preds = predict_customers(df, bundle_path=args.bundle)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(args.output, index=False)
    print(f"Saved {len(preds):,} customer predictions to {args.output}")


if __name__ == "__main__":
    main()