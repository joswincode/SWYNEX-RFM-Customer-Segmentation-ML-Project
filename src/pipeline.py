from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances_argmin,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer, RobustScaler, StandardScaler

RFM_COLS = ["Recency", "Frequency", "Monetary"]
NUM_COLS = ["Recency", "Frequency", "Monetary", "TotalItems", "UniqueProducts", "AvgOrderValue"]
MAJOR_EU = {"EIRE", "Germany", "France", "Netherlands", "Spain", "Switzerland", "Belgium", "Portugal"}

SEGMENT_MAP = {
    0: "Champions",
    1: "Hibernating",
    2: "At-Risk Loyalists",
    3: "Promising Recent",
}

ACTION_MAP = {
    "Champions": "VIP loyalty perks, early access, retention focus",
    "At-Risk Loyalists": "High-priority personalized win-back offers",
    "Promising Recent": "Cross-sell bundles and repeat-order incentives",
    "Hibernating": "Low-cost automated reactivation; limit paid acquisition",
}


def map_market_tier(country: str) -> str:
    if country == "United Kingdom":
        return "UK"
    if country in MAJOR_EU:
        return "Major_EU"
    return "Other"


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    funnel = {"Raw Data": len(out)}

    out = out.dropna(subset=["Customer ID"])
    funnel["Valid Customer ID"] = len(out)

    out = out.drop_duplicates()
    funnel["Deduplicated"] = len(out)

    out = out[~out["Invoice"].astype(str).str.startswith("C")]
    funnel["No Cancellations"] = len(out)

    out = out[(out["Quantity"] > 0) & (out["Price"] > 0)]
    funnel["Qty & Price > 0"] = len(out)

    valid_sku = out["StockCode"].astype(str).str.match(r"^\d{5}[a-zA-Z]*$")
    out = out[valid_sku].copy()
    funnel["Valid Products"] = len(out)

    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"])
    out["Customer ID"] = out["Customer ID"].astype(int)
    out["TotalPrice"] = out["Quantity"] * out["Price"]
    return out, funnel


def engineer_customer_features(df_clean: pd.DataFrame, snapshot_date=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if snapshot_date is None:
        snapshot_date = df_clean["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        df_clean.groupby("Customer ID")
        .agg(
            Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
            Frequency=("Invoice", "nunique"),
            Monetary=("TotalPrice", "sum"),
            TotalItems=("Quantity", "sum"),
            UniqueProducts=("StockCode", "nunique"),
            Country=("Country", "first"),
        )
        .reset_index()
    )
    rfm["AvgOrderValue"] = rfm["Monetary"] / rfm["Frequency"].clip(lower=1)

    rfm["Market_Tier"] = rfm["Country"].apply(map_market_tier)
    dummies = pd.get_dummies(rfm["Market_Tier"], prefix="Market", dtype=int)
    rfm_clean = pd.concat([rfm.drop(columns=["Country", "Market_Tier"]), dummies], axis=1)

    rfm_log = rfm_clean.copy()
    for col in NUM_COLS:
        rfm_log[col] = np.log1p(rfm_log[col])

    scaler = StandardScaler()
    rfm_scaled = rfm_log.copy()
    rfm_scaled[NUM_COLS] = scaler.fit_transform(rfm_log[NUM_COLS])
    return rfm_clean, rfm_scaled


def score_clustering(X: np.ndarray, labels: np.ndarray) -> dict:
    return {
        "Silhouette": float(silhouette_score(X, labels)),
        "DBI": float(davies_bouldin_score(X, labels)),
        "CHI": float(calinski_harabasz_score(X, labels)),
    }


def benchmark_task2_models(X_base: pd.DataFrame, k: int = 4, random_state: int = 42) -> pd.DataFrame:
    models = {
        "K-Means": KMeans(n_clusters=k, n_init=20, random_state=random_state),
        "Agglomerative (Ward)": AgglomerativeClustering(n_clusters=k, linkage="ward"),
        "GMM": GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=random_state),
    }
    rows = []
    for name, model in models.items():
        labels = model.fit_predict(X_base)
        pcts = pd.Series(labels).value_counts(normalize=True) * 100
        m = score_clustering(X_base, labels)
        rows.append(
            {
                "Model": name,
                "Silhouette": round(m["Silhouette"], 4),
                "DBI": round(m["DBI"], 4),
                "CHI": round(m["CHI"], 2),
                "Min_Cluster_%": round(float(pcts.min()), 1),
                "Max_Cluster_%": round(float(pcts.max()), 1),
            }
        )
    return pd.DataFrame(rows).sort_values(by="Silhouette", ascending=False).reset_index(drop=True)


def run_feature_ablation(rfm_clean: pd.DataFrame, X_base: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    fe = rfm_clean[["Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts"]].copy()
    fe["SpendPerProduct"] = fe["Monetary"] / fe["UniqueProducts"].clip(lower=1)
    fe["OrdersPerProduct"] = fe["Frequency"] / fe["UniqueProducts"].clip(lower=1)

    fe_log = fe.apply(np.log1p)
    fe_clip = fe_log.clip(fe_log.quantile(0.01), fe_log.quantile(0.99), axis=1)

    feature_sets = {
        "Base_RFM_3": X_base,
        "RFM_Plus_AOV_Prod": fe_clip[["Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts"]],
        "RFM_Plus_Ratios": fe_clip,
    }

    rows = []
    for name, X_mat in feature_sets.items():
        Xs = StandardScaler().fit_transform(X_mat)
        lbl = KMeans(n_clusters=4, n_init=30, random_state=random_state).fit_predict(Xs)
        m = score_clustering(Xs, lbl)
        rows.append(
            {
                "Feature_Set": name,
                "N_Features": X_mat.shape[1],
                "Silhouette": round(m["Silhouette"], 4),
                "DBI": round(m["DBI"], 4),
                "CHI": round(m["CHI"], 2),
            }
        )
    return pd.DataFrame(rows)


def run_full_pipeline(
    raw_csv_path: str | None = None,
    clean_csv_path: str = "rfm_customers_clean.csv",
    scaled_csv_path: str = "rfm_customers_scaled.csv",
    artifact_path: str = "artifacts/rfm_model_bundle.joblib",
    random_state: int = 42,
) -> dict:
    if raw_csv_path and Path(raw_csv_path).exists():
        raw_df = pd.read_csv(raw_csv_path)
        df_clean, funnel = clean_transactions(raw_df)
        rfm_clean, rfm_scaled = engineer_customer_features(df_clean)
        rfm_clean.to_csv(clean_csv_path, index=False)
        rfm_scaled.to_csv(scaled_csv_path, index=False)
    else:
        funnel = None
        rfm_clean = pd.read_csv(clean_csv_path)
        rfm_scaled = pd.read_csv(scaled_csv_path)

    low_scaled = rfm_scaled[RFM_COLS].quantile(0.01)
    high_scaled = rfm_scaled[RFM_COLS].quantile(0.99)
    X_base = rfm_scaled[RFM_COLS].clip(lower=low_scaled, upper=high_scaled, axis=1)

    task2_table = benchmark_task2_models(X_base, k=4, random_state=random_state)
    ablation_table = run_feature_ablation(rfm_clean, X_base, random_state=random_state)

    # 70 / 10 / 20 split validation (Task 3)
    X_temp, X_test = train_test_split(X_base.values, test_size=0.20, random_state=random_state)
    X_train, X_val = train_test_split(X_temp, test_size=0.125, random_state=random_state)

    scalers = {
        "Standard": StandardScaler(),
        "Robust": RobustScaler(),
        "YeoJohnson": PowerTransformer(method="yeo-johnson"),
    }

    val_rows = []
    for s_name, scaler in scalers.items():
        X_tr = scaler.fit_transform(X_train)
        X_va = scaler.transform(X_val)
        for k in [3, 4, 5, 6]:
            km = KMeans(n_clusters=k, n_init=50, max_iter=500, random_state=random_state).fit(X_tr)
            val_lbl = pairwise_distances_argmin(X_va, km.cluster_centers_)
            m = score_clustering(X_va, val_lbl)
            val_rows.append(
                {
                    "Scaler": s_name,
                    "K": k,
                    "Val_Silhouette": round(m["Silhouette"], 4),
                    "Val_DBI": round(m["DBI"], 4),
                    "Val_CHI": round(m["CHI"], 2),
                }
            )
    val_df = pd.DataFrame(val_rows).sort_values(by=["Val_Silhouette", "Val_CHI"], ascending=False)

    best_scaler = PowerTransformer(method="yeo-johnson").fit(X_train)
    X_tr = best_scaler.transform(X_train)
    X_va = best_scaler.transform(X_val)
    X_te = best_scaler.transform(X_test)
    km_split = KMeans(n_clusters=4, n_init=50, max_iter=500, random_state=random_state).fit(X_tr)
    val_metrics = score_clustering(X_va, pairwise_distances_argmin(X_va, km_split.cluster_centers_))
    test_metrics = score_clustering(X_te, pairwise_distances_argmin(X_te, km_split.cluster_centers_))

    # Fit end-to-end production bundle on unscaled RFM features for clean inference
    raw_low = rfm_clean[RFM_COLS].quantile(0.01)
    raw_high = rfm_clean[RFM_COLS].quantile(0.99)
    X_raw_log = np.log1p(rfm_clean[RFM_COLS].clip(lower=raw_low, upper=raw_high, axis=1))

    prod_transformer = PowerTransformer(method="yeo-johnson")
    X_prod = prod_transformer.fit_transform(X_raw_log)
    prod_km = KMeans(n_clusters=4, n_init=50, max_iter=500, random_state=random_state).fit(X_prod)
    full_labels = prod_km.labels_
    full_metrics = score_clustering(X_prod, full_labels)

    # Bootstrap ARI stability check (20 runs x 80% subsample)
    rng = np.random.default_rng(random_state)
    ari_scores = []
    n = len(X_prod)
    for _ in range(20):
        idx = rng.choice(n, size=int(0.8 * n), replace=False)
        sub_lbl = KMeans(n_clusters=4, n_init=20, random_state=random_state).fit_predict(X_prod[idx])
        ari_scores.append(adjusted_rand_score(full_labels[idx], sub_lbl))

    bundle = {
        "rfm_cols": RFM_COLS,
        "clip_lower": raw_low.to_dict(),
        "clip_upper": raw_high.to_dict(),
        "transformer": prod_transformer,
        "model": prod_km,
        "segment_map": SEGMENT_MAP,
        "action_map": ACTION_MAP,
        "metrics": {
            "full": full_metrics,
            "validation": val_metrics,
            "test": test_metrics,
            "bootstrap_ari_mean": float(np.mean(ari_scores)),
            "bootstrap_ari_std": float(np.std(ari_scores)),
        },
    }

    out_path = Path(artifact_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)

    return {
        "funnel": funnel,
        "task2_benchmark": task2_table,
        "task3_ablation": ablation_table,
        "task3_validation_top5": val_df.head(5),
        "metrics": bundle["metrics"],
    }


if __name__ == "__main__":
    summary = run_full_pipeline(raw_csv_path="online_retail.csv")
    print("\n=== Task 2 Model Benchmark (K=4) ===")
    print(summary["task2_benchmark"].to_string(index=False))
    print("\n=== Task 3 Feature Ablation ===")
    print(summary["task3_ablation"].to_string(index=False))
    print("\n=== Final Model Metrics ===")
    for k, v in summary["metrics"].items():
        print(f"{k}: {v}")