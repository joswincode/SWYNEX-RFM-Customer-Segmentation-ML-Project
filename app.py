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
    page_title="SWYNEX RFM Intelligence Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@dataclass(frozen=True)
class AppConfig:
    project_title: str = "SWYNEX RFM Intelligence Studio"
    subtitle: str = "Unsupervised Customer Segmentation, Live Scoring & Revenue Impact"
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
            "Champions": "VIP loyalty perks, early access, and dedicated retention touchpoints.",
            "At-Risk Loyalists": "High-priority personalized win-back offers before churn becomes permanent.",
            "Promising Recent": "Cross-sell bundles, onboarding nudges, and second-order incentives.",
            "Hibernating": "Low-cost automated reactivation flows; cap paid acquisition spend.",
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
        "Cluster": [0, 2, 3, 1],
        "Customers": [1210, 1441, 1237, 1964],
        "Customer_Pct": [20.7, 24.6, 21.1, 33.6],
        "Revenue_Pct": [73.8, 16.6, 5.9, 3.7],
        "Avg_Recency": [27.7, 227.9, 28.6, 394.2],
        "Avg_Orders": [18.9, 5.1, 3.0, 1.4],
        "Avg_Spend_GBP": [10409, 1970, 816, 319],
        "Z_Recency": [-1.15, 0.55, -1.10, 1.25],
        "Z_Frequency": [1.45, 0.25, -0.35, -0.95],
        "Z_Monetary": [1.55, 0.35, -0.30, -1.05],
    }
)

st.markdown(
    """
    <style>
        .hero-card {
            background: linear-gradient(135deg, rgba(16,185,129,0.14), rgba(56,189,248,0.08));
            border: 1px solid rgba(148,163,184,0.22);
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 14px;
        }
        .seg-pill {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            background: rgba(16,185,129,0.16);
            color: #6EE7B7;
            border: 1px solid rgba(16,185,129,0.35);
            margin-bottom: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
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
        return joblib.load(CFG.bundle_path), f"Bundle: {CFG.bundle_path.name}"

    for candidate in (CFG.segments_csv_path, CFG.clean_csv_path):
        if candidate.exists():
            cols_present = set(pd.read_csv(candidate, nrows=1).columns)
            if set(CFG.rfm_cols).issubset(cols_present):
                df_src = pd.read_csv(candidate)
                return _fit_fallback_bundle_from_df(df_src), f"Fallback fit: {candidate.name}"

    anchors = pd.DataFrame(
        {
            "Recency": [27.7, 394.2, 227.9, 28.6, 120.0, 500.0],
            "Frequency": [18.9, 1.4, 5.1, 3.0, 2.0, 1.0],
            "Monetary": [10409.0, 319.0, 1970.0, 816.0, 550.0, 150.0],
        }
    )
    return _fit_fallback_bundle_from_df(anchors), "Fallback anchor fit"


@st.cache_data
def load_customer_dataset() -> tuple[pd.DataFrame, str]:
    for candidate in (CFG.segments_csv_path, CFG.clean_csv_path):
        if candidate.exists():
            df = pd.read_csv(candidate)
            if "Segment" not in df.columns and "Cluster" in df.columns:
                df["Segment"] = df["Cluster"].map(CFG.segment_map).fillna("Unassigned")
            return df, candidate.name

    rng = np.random.default_rng(CFG.random_state)
    rows = []
    for _, r in SEGMENTS_SUMMARY.iterrows():
        n_sample = max(40, int(r["Customers"] / 12))
        rows.append(
            pd.DataFrame(
                {
                    "Customer ID": rng.integers(12346, 18287, size=n_sample),
                    "Recency": np.clip(rng.normal(r["Avg_Recency"], r["Avg_Recency"] * 0.35, n_sample), 1, 739),
                    "Frequency": np.clip(rng.poisson(max(1.0, r["Avg_Orders"]), n_sample), 1, 120),
                    "Monetary": np.clip(rng.lognormal(np.log(max(50.0, r["Avg_Spend_GBP"])), 0.65, n_sample), 5, 250000),
                    "Segment": r["Segment"],
                }
            )
        )
    return pd.concat(rows, ignore_index=True), "simulated_preview"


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
    dists = model.transform(trans_vals)
    min_dist = dists.min(axis=1)

    seg_map = bundle.get("segment_map", CFG.segment_map)
    action_map = bundle.get("action_map", CFG.action_map)

    out = df_input.copy()
    out["Cluster"] = clusters
    out["Segment"] = out["Cluster"].map(seg_map).fillna(out["Cluster"].astype(str))
    out["Centroid_Distance"] = np.round(min_dist, 4)
    out["Recommended_Action"] = out["Segment"].map(action_map).fillna("Review segment profile")
    return out


bundle, bundle_status = load_model_bundle()
customers_df, data_source_label = load_customer_dataset()

with st.sidebar:
    st.title(CFG.project_title)
    st.caption(f"{CFG.dataset_name} · K-Means ({CFG.scaler_name}, K={CFG.n_clusters})")
    st.success(bundle_status)
    st.caption(f"Dataset source: {data_source_label}")

    selected_segments = st.multiselect(
        "Filter segments",
        options=list(CFG.segment_order),
        default=list(CFG.segment_order),
    )
    max_recency = st.slider(
        "Max Recency (days)",
        min_value=30,
        max_value=740,
        value=740,
        step=10,
    )
    st.divider()
    st.markdown(
        f"**Pipeline Summary**\n"
        f"- Raw → Clean: `{CFG.raw_rows:,}` → `{CFG.clean_rows:,}`\n"
        f"- Profiles: `{CFG.customer_count:,}`\n"
        f"- Bootstrap ARI: `{CFG.metrics['bootstrap_ari_mean']:.4f} ± {CFG.metrics['bootstrap_ari_std']:.4f}`"
    )

active_segments = selected_segments or list(CFG.segment_order)
filtered_summary = SEGMENTS_SUMMARY[SEGMENTS_SUMMARY["Segment"].isin(active_segments)].copy()

st.markdown(
    f"""
    <div class="hero-card">
        <div class="seg-pill">SWYNEX ML Internship · Task 04 Capstone</div>
        <h2 style="margin:0 0 4px 0;">{CFG.project_title}</h2>
        <p style="margin:0;color:#CBD5E1;">{CFG.subtitle}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Silhouette (Task 3)", f"{CFG.metrics['task3_silhouette']:.4f}", "+0.0123")
k2.metric("Davies-Bouldin (↓)", f"{CFG.metrics['task3_dbi']:.4f}", "-0.0193")
k3.metric("Calinski-Harabasz (↑)", f"{CFG.metrics['task3_chi']:,.2f}", "+307.91")
k4.metric("Holdout Test Sil.", f"{CFG.metrics['test_silhouette']:.4f}", f"Val {CFG.metrics['val_silhouette']:.4f}")
k5.metric("Champions Revenue", "73.8%", "20.7% of buyers")

tab_exec, tab_explorer, tab_live, tab_batch, tab_charts = st.tabs(
    [
        "Executive Overview",
        "3D Cluster Explorer",
        "Live Customer Scorer",
        "Batch CSV Scoring",
        "Pipeline Charts",
    ]
)

with tab_exec:
    c_left, c_right = st.columns([1.25, 1])

    with c_left:
        fig_share = go.Figure()
        fig_share.add_bar(
            name="Customer Share (%)",
            x=filtered_summary["Segment"],
            y=filtered_summary["Customer_Pct"],
            marker_color="#38BDF8",
            text=[f"{v:.1f}%" for v in filtered_summary["Customer_Pct"]],
            textposition="outside",
        )
        fig_share.add_bar(
            name="Revenue Share (%)",
            x=filtered_summary["Segment"],
            y=filtered_summary["Revenue_Pct"],
            marker_color="#10B981",
            text=[f"{v:.1f}%" for v in filtered_summary["Revenue_Pct"]],
            textposition="outside",
        )
        fig_share.update_layout(
            barmode="group",
            title="Pareto Concentration: Customer Share vs. Revenue Share",
            yaxis_title="Percentage (%)",
            yaxis_range=[0, 88],
            template="plotly_dark",
            height=390,
        )
        st.plotly_chart(fig_share, use_container_width=True)

    with c_right:
        heatmap_cols = ["Z_Recency", "Z_Frequency", "Z_Monetary"]
        fig_hm = px.imshow(
            filtered_summary.set_index("Segment")[heatmap_cols],
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdYlGn",
            origin="upper",
            title="Segment Behavioral Fingerprint (Scaled Z-Scores)",
        )
        fig_hm.update_layout(template="plotly_dark", height=390)
        st.plotly_chart(fig_hm, use_container_width=True)

    st.subheader("Segment Playbook & Economics")
    st.dataframe(
        filtered_summary[["Segment", "Customers", "Customer_Pct", "Revenue_Pct", "Avg_Recency", "Avg_Orders", "Avg_Spend_GBP"]],
        use_container_width=True,
        hide_index=True,
    )

    play_cols = st.columns(2)
    for idx, row in filtered_summary.iterrows():
        with play_cols[idx % 2]:
            st.markdown(
                f"**{row['Segment']}** — {row['Customers']:,} customers · "
                f"Avg spend **£{row['Avg_Spend_GBP']:,}** · Recency **{row['Avg_Recency']:.1f}d**  \n"
                f"Action: {CFG.action_map.get(row['Segment'], '')}"
            )

with tab_explorer:
    df_plot = customers_df.copy()
    if "Segment" in df_plot.columns:
        df_plot = df_plot[df_plot["Segment"].isin(active_segments)]
    if "Recency" in df_plot.columns:
        df_plot = df_plot[df_plot["Recency"] <= max_recency]
    if len(df_plot) > 2500:
        df_plot = df_plot.sample(2500, random_state=CFG.random_state)

    log_df = df_plot.copy()
    log_df["Log_Recency"] = np.log1p(log_df["Recency"].clip(lower=0))
    log_df["Log_Frequency"] = np.log1p(log_df["Frequency"].clip(lower=0))
    log_df["Log_Monetary"] = np.log1p(log_df["Monetary"].clip(lower=0))

    fig_3d = px.scatter_3d(
        log_df,
        x="Log_Recency",
        y="Log_Frequency",
        z="Log_Monetary",
        color="Segment" if "Segment" in log_df.columns else None,
        color_discrete_map=CFG.segment_colors,
        opacity=0.72,
        title="Interactive 3D RFM Space (log1p-compressed for visual separation)",
        height=560,
    )
    fig_3d.update_traces(marker=dict(size=4))
    fig_3d.update_layout(template="plotly_dark")
    st.plotly_chart(fig_3d, use_container_width=True)

with tab_live:
    st.markdown("Test a customer's RFM profile against the fitted Yeo-Johnson + K-Means bundle.")
    preset = st.selectbox(
        "Quick persona preset",
        [
            "Custom",
            "Champion VIP (Recency 14d, 22 orders, £14,500)",
            "At-Risk Loyalist (Recency 240d, 6 orders, £2,400)",
            "Promising Recent (Recency 25d, 3 orders, £850)",
            "Hibernating (Recency 420d, 1 order, £250)",
        ],
    )
    presets = {
        "Champion VIP (Recency 14d, 22 orders, £14,500)": (14.0, 22.0, 14500.0),
        "At-Risk Loyalist (Recency 240d, 6 orders, £2,400)": (240.0, 6.0, 2400.0),
        "Promising Recent (Recency 25d, 3 orders, £850)": (25.0, 3.0, 850.0),
        "Hibernating (Recency 420d, 1 order, £250)": (420.0, 1.0, 250.0),
    }
    def_r, def_f, def_m = presets.get(preset, (28.0, 18.0, 10400.0))

    with st.form("live_rfm_form"):
        c1, c2, c3, c4 = st.columns(4)
        customer_id = c1.number_input("Customer ID", min_value=1, value=12347, step=1)
        recency = c2.number_input("Recency (days)", min_value=0.0, value=def_r, step=1.0)
        frequency = c3.number_input("Frequency (orders)", min_value=1.0, value=def_f, step=1.0)
        monetary = c4.number_input("Monetary (£)", min_value=0.0, value=def_m, step=50.0)
        submitted = st.form_submit_button("Score Customer")

    form_df = pd.DataFrame(
        [{"Customer ID": int(customer_id), "Recency": recency, "Frequency": frequency, "Monetary": monetary}]
    )
    pred_row = predict_rfm(form_df, bundle).iloc[0]

    if submitted or "live_scored" not in st.session_state:
        st.session_state["live_scored"] = True

    res_l, res_r = st.columns([1.2, 1])
    with res_l:
        st.success(f"**Predicted Segment:** {pred_row['Segment']} (Cluster {int(pred_row['Cluster'])})")
        st.write(f"**Recommended Action:** {pred_row['Recommended_Action']}")
        st.caption(f"Centroid Distance: {pred_row['Centroid_Distance']} · Est. AOV: £{monetary / max(frequency, 1):,.2f}")

    with res_r:
        bench = SEGMENTS_SUMMARY.set_index("Segment").loc[
            pred_row["Segment"] if pred_row["Segment"] in SEGMENTS_SUMMARY["Segment"].values else "Champions"
        ]
        comp_df = pd.DataFrame(
            {
                "Metric": ["Recency (days)", "Orders", "Spend (£)"],
                "Input": [recency, frequency, monetary],
                "Segment Avg": [bench["Avg_Recency"], bench["Avg_Orders"], bench["Avg_Spend_GBP"]],
            }
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

with tab_batch:
    uploaded_file = st.file_uploader("Upload CSV with Recency, Frequency, Monetary columns", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
    elif CFG.clean_csv_path.exists():
        batch_df = pd.read_csv(CFG.clean_csv_path).head(100)
        st.caption(f"Showing first 100 rows from {CFG.clean_csv_path.name}.")
    else:
        batch_df = pd.DataFrame(
            {
                "Customer ID": [12346, 12347, 12350, 17841],
                "Recency": [325, 2, 310, 15],
                "Frequency": [1, 7, 1, 45],
                "Monetary": [77183.6, 4310.0, 334.4, 40596.0],
            }
        )

    if set(CFG.rfm_cols).issubset(batch_df.columns):
        scored_df = predict_rfm(batch_df, bundle)
        seg_counts = scored_df["Segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Count"]
        fig_b = px.bar(
            seg_counts,
            x="Segment",
            y="Count",
            color="Segment",
            color_discrete_map=CFG.segment_colors,
            title="Batch Scoring Segment Distribution",
        )
        fig_b.update_layout(template="plotly_dark", height=320)
        st.plotly_chart(fig_b, use_container_width=True)

        st.dataframe(scored_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download predictions.csv",
            data=scored_df.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )
    else:
        st.error(f"Missing required columns: {', '.join(CFG.rfm_cols)}")

with tab_charts:
    chart_files = sorted(CFG.assets_dir.glob("*.png")) if CFG.assets_dir.exists() else []
    if chart_files:
        selected = st.selectbox("Select saved pipeline chart", [p.name for p in chart_files])
        st.image(str(CFG.assets_dir / selected), use_container_width=True)
    else:
        st.info("No PNG charts found in assets/.")
