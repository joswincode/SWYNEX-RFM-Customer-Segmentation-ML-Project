from dataclasses import dataclass, field
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import PowerTransformer

st.set_page_config(
    page_title="SWYNEX RFM Customer Segmentation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@dataclass(frozen=True)
class AppConfig:
    project_title: str = "SWYNEX RFM Customer Segmentation"
    dataset_name: str = "UCI Online Retail II"
    raw_rows: int = 1_067_371
    clean_rows: int = 776_577
    customer_count: int = 5_852

    bundle_path: Path = Path("artifacts/rfm_model_bundle.joblib")
    clean_csv_path: Path = Path("rfm_customers_clean.csv")
    scaled_csv_path: Path = Path("rfm_customers_scaled.csv")
    segments_csv_path: Path = Path("rfm_customer_segments_v3.csv")
    assets_dir: Path = Path("assets")

    rfm_cols: tuple[str, ...] = ("Recency", "Frequency", "Monetary")
    clip_quantiles: tuple[float, float] = (0.01, 0.99)
    scaler_name: str = "YeoJohnson"
    n_clusters: int = 4
    random_state: int = 42

    segment_map: dict[int, str] = field(
        default_factory=lambda: {
            0: "Champions",
            1: "Hibernating",
            2: "At-Risk Loyalists",
            3: "Promising Recent",
        }
    )
    segment_order: tuple[str, ...] = (
        "Champions",
        "At-Risk Loyalists",
        "Promising Recent",
        "Hibernating",
    )
    segment_colors: dict[str, str] = field(
        default_factory=lambda: {
            "Champions": "#10B981",
            "At-Risk Loyalists": "#F59E0B",
            "Promising Recent": "#38BDF8",
            "Hibernating": "#94A3B8",
        }
    )
    action_map: dict[str, str] = field(
        default_factory=lambda: {
            "Champions": "VIP loyalty perks, early access, retention focus",
            "At-Risk Loyalists": "High-priority personalized win-back offers",
            "Promising Recent": "Cross-sell bundles and repeat-order incentives",
            "Hibernating": "Low-cost automated reactivation; limit paid acquisition",
        }
    )
    metrics: dict[str, float] = field(
        default_factory=lambda: {
            "task2_silhouette": 0.3709,
            "task2_dbi": 0.9247,
            "task2_chi": 5336.86,
            "task3_silhouette": 0.3832,
            "task3_dbi": 0.9054,
            "task3_chi": 5644.77,
            "val_silhouette": 0.3950,
            "test_silhouette": 0.3828,
            "bootstrap_ari_mean": 0.9780,
            "bootstrap_ari_std": 0.0176,
        }
    )


CFG = AppConfig()

SEGMENTS_SUMMARY = pd.DataFrame(
    {
        "Segment": ["Champions", "At-Risk Loyalists", "Promising Recent", "Hibernating"],
        "Customers": [1210, 1441, 1237, 1964],
        "Customer_Pct": [20.7, 24.6, 21.1, 33.6],
        "Revenue_Pct": [73.8, 16.6, 5.9, 3.7],
        "Avg_Recency": [27.7, 227.9, 28.6, 394.2],
        "Avg_Orders": [18.9, 5.1, 3.0, 1.4],
        "Avg_Spend_GBP": [10409, 1970, 816, 319],
    }
)


def _fit_fallback_bundle_from_df(df: pd.DataFrame) -> dict:
    cols = list(CFG.rfm_cols)
    q_low, q_high = CFG.clip_quantiles
    low = df[cols].quantile(q_low).to_dict()
    high = df[cols].quantile(q_high).to_dict()

    clipped = df[cols].clip(lower=pd.Series(low), upper=pd.Series(high), axis=1)
    log_vals = np.log1p(clipped)
    transformer = PowerTransformer(method="yeo-johnson")
    transformed = transformer.fit_transform(log_vals)

    model = KMeans(n_clusters=CFG.n_clusters, n_init=20, random_state=CFG.random_state)
    model.fit(transformed)

    return {
        "rfm_cols": cols,
        "clip_lower": low,
        "clip_upper": high,
        "transformer": transformer,
        "model": model,
        "segment_map": CFG.segment_map,
        "action_map": CFG.action_map,
    }


@st.cache_resource
def load_model_bundle() -> tuple[dict, str]:
    if CFG.bundle_path.exists():
        return joblib.load(CFG.bundle_path), f"Loaded bundle: {CFG.bundle_path}"

    for candidate in (CFG.segments_csv_path, CFG.clean_csv_path):
        if candidate.exists():
            cols_present = set(pd.read_csv(candidate, nrows=1).columns)
            if set(CFG.rfm_cols).issubset(cols_present):
                df_src = pd.read_csv(candidate)
                return _fit_fallback_bundle_from_df(df_src), f"Fallback fit from {candidate}"

    anchors = pd.DataFrame(
        {
            "Recency": [27.7, 394.2, 227.9, 28.6, 120.0, 500.0],
            "Frequency": [18.9, 1.4, 5.1, 3.0, 2.0, 1.0],
            "Monetary": [10409.0, 319.0, 1970.0, 816.0, 550.0, 150.0],
        }
    )
    return _fit_fallback_bundle_from_df(anchors), "Fallback anchor fit (no bundle/CSV found)"


def predict_rfm(df_input: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    cols = bundle.get("rfm_cols", list(CFG.rfm_cols))
    low = np.array([bundle["clip_lower"][c] for c in cols], dtype=float)
    high = np.array([bundle["clip_upper"][c] for c in cols], dtype=float)

    raw_vals = df_input[cols].to_numpy(dtype=float)
    clipped = np.clip(raw_vals, low, high)
    log_vals = np.log1p(clipped)
    trans_vals = bundle["transformer"].transform(log_vals)

    model = bundle["model"]
    clusters = model.predict(trans_vals)
    min_dist = model.transform(trans_vals).min(axis=1)

    seg_map = bundle.get("segment_map", CFG.segment_map)
    action_map = bundle.get("action_map", CFG.action_map)

    out = df_input.copy()
    out["Cluster"] = clusters
    out["Segment"] = out["Cluster"].map(seg_map).fillna(out["Cluster"].astype(str))
    out["Centroid_Distance"] = np.round(min_dist, 4)
    out["Recommended_Action"] = out["Segment"].map(action_map).fillna("Review segment profile")
    return out


bundle, bundle_status = load_model_bundle()

with st.sidebar:
    st.title(CFG.project_title)
    st.caption(f"{CFG.dataset_name} · {CFG.scaler_name} + K={CFG.n_clusters}")
    st.info(bundle_status)
    st.markdown(
        f"- **Clean rows:** {CFG.clean_rows:,} / {CFG.raw_rows:,}\n"
        f"- **Customers:** {CFG.customer_count:,}\n"
        f"- **Task 3 Silhouette:** {CFG.metrics['task3_silhouette']:.4f}\n"
        f"- **Bootstrap ARI:** {CFG.metrics['bootstrap_ari_mean']:.4f} ± {CFG.metrics['bootstrap_ari_std']:.4f}"
    )

st.header(CFG.project_title)
st.caption("Live single-customer scoring, batch CSV predictions, segment overview, and saved charts.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Silhouette (Task 3)", f"{CFG.metrics['task3_silhouette']:.4f}", "+0.0123 vs Task 2")
m2.metric("DBI (Lower is Better)", f"{CFG.metrics['task3_dbi']:.4f}", "-0.0193 vs Task 2")
m3.metric("CHI (Higher is Better)", f"{CFG.metrics['task3_chi']:,.2f}", "+307.91 vs Task 2")
m4.metric("Holdout Test Sil.", f"{CFG.metrics['test_silhouette']:.4f}", f"Val {CFG.metrics['val_silhouette']:.4f}")

tab_form, tab_batch, tab_overview, tab_charts = st.tabs(
    ["Live Prediction Form", "Batch CSV Scoring", "Segments Overview", "Pipeline Charts"]
)

with tab_form:
    with st.form("live_rfm_form"):
        c1, c2, c3, c4 = st.columns(4)
        customer_id = c1.number_input("Customer ID", min_value=1, value=12347, step=1)
        recency = c2.number_input("Recency (days)", min_value=0.0, value=28.0, step=1.0)
        frequency = c3.number_input("Frequency (orders)", min_value=1.0, value=18.0, step=1.0)
        monetary = c4.number_input("Monetary (GBP)", min_value=0.0, value=10400.0, step=50.0)
        submitted = st.form_submit_button("Predict Segment")

    form_df = pd.DataFrame(
        [{"Customer ID": int(customer_id), "Recency": recency, "Frequency": frequency, "Monetary": monetary}]
    )
    pred_row = predict_rfm(form_df, bundle).iloc[0]

    if submitted or "live_pred_shown" not in st.session_state:
        st.session_state["live_pred_shown"] = True
    st.success(f"**Predicted Segment:** {pred_row['Segment']} (Cluster {int(pred_row['Cluster'])})")
    st.write(f"**Recommended Action:** {pred_row['Recommended_Action']}")
    st.caption(f"Centroid Distance: {pred_row['Centroid_Distance']}")

with tab_batch:
    uploaded_file = st.file_uploader("Upload CSV with Recency, Frequency, Monetary columns", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
    elif CFG.clean_csv_path.exists():
        batch_df = pd.read_csv(CFG.clean_csv_path).head(25)
        st.caption(f"Previewing first 25 rows from {CFG.clean_csv_path}.")
    else:
        batch_df = pd.DataFrame(
            {
                "Customer ID": [12346, 12347, 12350, 17841],
                "Recency": [325, 2, 310, 15],
                "Frequency": [1, 7, 1, 45],
                "Monetary": [77183.6, 4310.0, 334.4, 40596.0],
            }
        )
        st.caption("Using built-in sample rows.")

    if set(CFG.rfm_cols).issubset(batch_df.columns):
        scored_df = predict_rfm(batch_df, bundle)
        st.dataframe(scored_df, width="stretch", hide_index=True)
        st.download_button(
            "Download predictions.csv",
            data=scored_df.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )
    else:
        st.error(f"Missing required columns: {', '.join(CFG.rfm_cols)}")

with tab_overview:
    fig = go.Figure()
    fig.add_bar(name="Customers %", x=SEGMENTS_SUMMARY["Segment"], y=SEGMENTS_SUMMARY["Customer_Pct"])
    fig.add_bar(name="Revenue %", x=SEGMENTS_SUMMARY["Segment"], y=SEGMENTS_SUMMARY["Revenue_Pct"])
    fig.update_layout(barmode="group", title="Customer Share vs. Revenue Share (Online Retail II)")
    st.plotly_chart(fig, width="stretch")

    fig_spend = px.bar(
        SEGMENTS_SUMMARY,
        x="Segment",
        y="Avg_Spend_GBP",
        color="Segment",
        color_discrete_map=CFG.segment_colors,
        text="Avg_Spend_GBP",
        title="Average Spend per Segment (GBP)",
    )
    st.plotly_chart(fig_spend, width="stretch")
    st.dataframe(SEGMENTS_SUMMARY, width="stretch", hide_index=True)

with tab_charts:
    chart_files = sorted(CFG.assets_dir.glob("*.png")) if CFG.assets_dir.exists() else []
    if chart_files:
        selected = st.selectbox("Select saved chart", [p.name for p in chart_files])
        st.image(str(CFG.assets_dir / selected), width="stretch")
    else:
        st.info("No PNG charts found in assets/.")
