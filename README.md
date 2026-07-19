# ISRO Thermal Watch

Satellite thermal anomaly detection with secure login, ML training, explainable AI, alerts, and a Streamlit UI.

## Live demo (optional)

After you connect this GitHub repo to [Streamlit Community Cloud](https://share.streamlit.io), your public app URL will look like:

`https://share.streamlit.io/<your-username>/<repo-name>/main/app.py`

---

## Host on GitHub + make it accessible from anywhere

GitHub stores the code. **Streamlit Community Cloud** (free) runs the app from your GitHub repo so anyone can open it in a browser.

### A. Push this project to GitHub (Windows)

1. Install [Git for Windows](https://git-scm.com/download/win) and create a free account at [github.com](https://github.com).
2. On GitHub: **New repository** → name it e.g. `ISRO-Thermal-Watch` → **Public** → **do not** add README/license (repo should be empty).
3. Copy the project folder to your Windows laptop (USB, OneDrive, zip, etc.).
4. Open **Git Bash** or **PowerShell** in the project folder and run:

```bash
git init -b main
git add .
git commit -m "Initial commit: ISRO Thermal Watch Streamlit app"
git remote add origin https://github.com/YOUR_USERNAME/ISRO-Thermal-Watch.git
git push -u origin main
```

Replace `YOUR_USERNAME` and the repo name with yours. When prompted, sign in with GitHub (browser or Personal Access Token).

**Already have a `.git` folder from Mac?** On Windows you can skip `git init` and only run:

```bash
git remote add origin https://github.com/YOUR_USERNAME/ISRO-Thermal-Watch.git
git branch -M main
git push -u origin main
```

### B. Deploy so the app is public (Streamlit Cloud)

1. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app**.
3. Select your repo, branch `main`, and main file path: `app.py`.
4. Click **Deploy**.
5. Wait 1–3 minutes → open the public URL Streamlit gives you.

Anyone with the link can use the app from any device.

> Note: On the free cloud tier, uploaded data and trained models are stored on a temporary filesystem and may reset when the app sleeps or redeploys. That is normal for demos/coursework.

---

## Run locally

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501

### Demo accounts

| Username | Password   | Role    |
|----------|------------|---------|
| admin    | admin123   | admin   |
| analyst  | analyst123 | analyst |

---

## Features

- User authentication (login / logout / role-based access)
- Dashboard with live thermal log and prediction statistics
- CSV / Excel upload with schema validation
- Preprocessing: missing values, duplicates, normalization, encoding
- Models: Random Forest, XGBoost, Isolation Forest, One-Class SVM
- Real-time anomaly prediction with confidence scores
- Explainable AI (feature importance + per-record explanations)
- Interactive Plotly visualizations
- Performance metrics (accuracy, precision, recall, F1, ROC, confusion matrix)
- Alerts, PDF/CSV reports, detection history with search/filter/export
- SQLite persistence and application logging

## Suggested workflow

1. **Login** → Dashboard  
2. **Upload Logs** (or download the sample CSV)  
3. **Preprocessing** → clean & normalize  
4. **Model Training** → pick an algorithm and train  
5. **Anomaly Detection** → predict and highlight anomalies  
6. **Explainable AI / Visualization / Reports / History** as needed  

## Project structure

```
ISRO/
├── app.py                 # Streamlit entry point (Cloud + local)
├── config.py
├── requirements.txt
├── data/                  # Sample CSV (DB created at runtime)
├── models/                # Saved models (runtime)
├── reports/
├── logs/
└── src/                   # Auth, DB, ML, UI pages, charts
```

## Sample data schema

Required columns:

- `timestamp`
- `temp_sensor_1` … `temp_sensor_4`
- `battery_temp`, `solar_panel_temp`, `payload_temp`, `ambient_temp`

Optional: `log_id`, `satellite_id`, `sensor_id`, `orbit_mode`, `is_anomaly`
