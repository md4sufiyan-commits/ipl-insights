# IPL Insights — Render Deployment Guide

## Files Included
- `app.py` — Interactive Streamlit frontend + live backend code inspector
- `requirements.txt` — Python dependencies
- `src/data_prep.py` — Modules I & II (NumPy, Pandas, normalization)
- `src/eda.py` — Modules III & VIII (stats, correlations, Matplotlib/Seaborn)
- `src/features_viz.py` — Modules IV & IX (feature engineering, melting, PCA, Plotly)
- `src/models.py` — Modules V & VI (Ridge, Logistic Regression, K-Means, CV/evaluation)
- `src/recommender.py` — Modules VII & X (cosine similarity recommender & ethics)
- `src/inspector.py` — Displays live backend function code & viva explanation inside each tab

## Deploy on Render (No Terminal Needed)
1. Extract `ipl-insights.zip` on your laptop.
2. Create a new repository on GitHub (`ipl-insights`), click **Add file -> Upload files**, and upload `app.py`, `requirements.txt`, `README.md`, and the `src` folder.
3. Go to **render.com -> New -> Web Service**, select `ipl-insights`, and set:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
   - **Instance Type:** `Free`
4. Click **Create Web Service**.
