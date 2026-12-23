# SWYNEX-RFM-Customer-Segmentation-ML-Project

**SWYNEX Technologies — Machine Learning Internship (Task 04 Capstone)**  
End-to-end unsupervised customer segmentation pipeline, ablation & stability validation, saved model bundle, and interactive Streamlit intelligence studio built on the **UCI Online Retail II** dataset.

## Live Links
- **GitHub Repository:** `https://github.com/joswincode/SWYNEX-RFM-Customer-Segmentation-ML-Project`
- **Streamlit Dashboard:** `https://swynex-rfm-customer-segmentation-ml-project.streamlit.app/`

## What Are We Predicting / Modeling?
This project uses **unsupervised learning** (no ground-truth label `y`) to **segment customers into 4 behavioral RFM tiers** and **assign new or batch customer records to their nearest cluster centroid** with a centroid-distance confidence signal and marketing playbook:

1. **Champions (`Cluster 0`)** — High-value, frequent, recent buyers.
2. **At-Risk Loyalists (`Cluster 2`)** — Historically strong spenders whose recency has lapsed.
3. **Promising Recent (`Cluster 3`)** — Newer/recent buyers with moderate order counts and upsell headroom.
4. **Hibernating (`Cluster 1`)** — Long-inactive, low-frequency, low-spend accounts.

## What the Dashboard Helps With
- **Executive Overview:** Visualizes Pareto revenue concentration (Customer Share vs. Revenue Share), scaled Z-score behavioral heatmaps, and segment-level economics.
- **3D Cluster Explorer:** Interactive 3D `log1p` RFM scatter with sidebar segment and recency filters.
- **Live Customer Scorer:** Scores a single customer (with persona presets) into a segment, centroid distance, benchmark comparison, and recommended action.
- **Batch CSV Scoring:** Uploads/scores customer RFM CSVs, summarizes segment counts, and exports `predictions.csv`.
- **Pipeline Charts:** Displays the 9 saved Task 1–3 PNG diagnostics from `assets/`.

## Repository Structure
```text
SWYNEX-RFM-Customer-Segmentation-ML-Project/
├── .streamlit/
│   └── config.toml                                      # Dark theme & server settings
├── artifacts/
│   ├── rfm_model_bundle.joblib                          # Persisted clip bounds, Yeo-Johnson & K-Means bundle
│   └── predictions.csv                                  # Sample/exported batch predictions (optional)
├── assets/
│   ├── 01_cleaning_funnel.png                           # Transaction retention funnel (1.07M -> 776.6K)
│   ├── 01_optimal_k_selection.png                       # Elbow & Silhouette analysis (K = 2..8)
│   ├── 01_task3_ablated_comparison.png                  # Task 2 baseline vs. Task 3 ablated K-Means
│   ├── 02_model_comparison_metrics.png                  # K-Means vs. Ward vs. GMM (K = 4)
│   ├── 02_monthly_revenue_trend.png                     # Monthly revenue seasonality (Dec 2009 - Dec 2011)
│   ├── 03_pca_model_comparison.png                      # 2D PCA cluster projections across models
│   ├── 03_skewness_transformation.png                   # Raw vs. log1p + scaled feature distributions
│   ├── 04_correlation_and_outliers.png                  # Correlation heatmap & Z-score boxplots
│   └── 04_segment_business_impact.png                   # Pareto revenue share & RFM Z-score heatmap
├── notebooks/
│   ├── 01_Online_Retail_EDA_Preprocessing.ipynb         # Task 1: EDA, cleaning, RFM aggregation, scaling
│   ├── 02_RFM_Model_Training_Evaluation.ipynb           # Task 2: K-Means vs. Ward vs. GMM benchmark
│   └── 03_RFM_Feature_Engineering_Tuning_Validation.ipynb # Task 3: Ablation, 70/10/20 split, ARI & BIC/AIC
├── src/
│   ├── pipeline.py                                      # End-to-end training & artifact export script
│   └── predict.py                                       # Reusable inference helper for CLI/app scoring
├── app.py                                               # Interactive Streamlit dashboard
├── rfm_customers_clean.csv                              # 5,852 customer profiles (raw/unscaled RFM + tiers)
├── rfm_customers_scaled.csv                             # 5,852 customer profiles (log1p + scaled)
├── rfm_customer_segments_v3.csv                         # Final Task 3 cluster assignments
├── requirements.txt                                     # Python dependencies for deployment
└── README.md
