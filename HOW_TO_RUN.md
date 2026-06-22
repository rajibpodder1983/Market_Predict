# US Stock Market Dashboard — How to Run

## Quick Start

Open Terminal, then run:

```bash
cd ~/Documents/Code/Market_Predict
python3 -m streamlit run app.py
```

Open your browser and go to:

```
http://localhost:8501
```

---

## Step-by-Step (First Time)

**Step 1 — Open Terminal**
On Mac: press `Cmd + Space`, type `Terminal`, press Enter.

**Step 2 — Navigate to the project folder**
```bash
cd ~/Documents/Code/Market_Predict
```

**Step 3 — Start the app**
```bash
python3 -m streamlit run app.py
```

**Step 4 — Open the browser**
Go to `http://localhost:8501`

**Step 5 — Stop the app**
Press `Ctrl + C` in the terminal.

---

## What's Inside

| Tab | What it does |
|-----|-------------|
| **Market Overview** | Live prices, heatmap, top movers for any watchlist |
| **Top Mover Predictions** | News sentiment scoring — predicted gainers & losers today |
| **Day Trade Picks** | Gap, volume spike & momentum scanner with entry/stop/target levels |
| **Stock Analyzer** | Enter any ticker — full short-term (technical) + long-term (fundamental) outlook |

---

## Troubleshooting

**"command not found: streamlit"**
```bash
pip3 install streamlit yfinance plotly pandas
```

**Port already in use**
```bash
python3 -m streamlit run app.py --server.port 8502
```
Then open `http://localhost:8502`

**No data showing**
Click the **Refresh Data** button in the sidebar. Yahoo Finance data is cached for 2 minutes.

---

## Requirements

- Python 3.10+
- Internet connection (fetches live data from Yahoo Finance)
- Packages: `streamlit`, `yfinance`, `pandas`, `plotly`
