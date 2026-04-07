# Correlative Impact Analysis (CIA) — Streamlit dashboard

Interactive dashboard for **Correlative Impact Analysis**: fit an OLS trend on pre-intervention months, forecast a counterfactual for the post period, and summarize lift with uncertainty-style intervals. Built with [Streamlit](https://streamlit.io/), [pandas](https://pandas.pydata.org/), and [statsmodels](https://www.statsmodels.org/).

**Note:** “CIA” here means *Correlative Impact Analysis*, not a government agency. All bundled sample data is synthetic.

## Features

- Upload your own customer-level or segment-level CSV, or use the built-in demo generator when no file is uploaded.
- Filter by **region** and **customer size** in the sidebar.
- Pre-period OLS, post-period forecast, normalized trend chart, and impact metrics.

## Requirements

- Python 3.10 or newer (3.11+ recommended)

## Quick start

```bash
cd correlative_impact_analysis
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run cia_streamlit_app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

## Sample data

The repository includes **`data/sample_customer_data.csv`** (300 rows): monthly revenue by region and customer size, with pre months `−12 … 0` and post months `1 … 12`, matching the app’s demo logic.

In the app sidebar, use **Upload customer data (CSV)** and choose that file to reproduce the same series as the file-based workflow. If you skip the upload, the app generates equivalent synthetic data in memory.

### Expected CSV columns

| Column           | Description |
|------------------|-------------|
| `month`          | Relative month index: negative or zero for pre-period, positive for post-period (e.g. −12…0, then 1…12). |
| `revenue`        | Numeric revenue (same units across rows; the app aggregates by month). |
| `customer_size`  | Segment label (e.g. Small, Medium, Large). Aliases: `size`, `customer_size_category`. |
| `region`         | Region label. Aliases: `geo`, `geography`. |

Optional extra columns (e.g. `period`) are ignored after aggregation as long as `month` and `revenue` are present. Column names are normalized to lowercase with spaces replaced by underscores.

## Project layout

```
correlative_impact_analysis/
├── cia_streamlit_app.py    # Streamlit entrypoint
├── requirements.txt
├── README.md
└── data/
    └── sample_customer_data.csv
```

## Publishing to GitHub

```bash
cd correlative_impact_analysis
git init
git add .
git commit -m "Initial commit: CIA Streamlit dashboard and sample data"
```

Create an empty repository on GitHub, then:

```bash
git remote add origin https://github.com/<you>/<repo>.git
git branch -M main
git push -u origin main
```

Do not commit secrets, API keys, or real customer data. The included CSV is synthetic.

## License

No license file is included by default; add one (e.g. MIT) if you plan to open-source the project.
