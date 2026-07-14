---
title: US Sector Rotation Dashboard
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# US Capital Flow & Sector Rotation Research Framework

An institutional-grade quantitative research framework in Python to analyze capital flows, sector rotation profiles, and macroeconomic cycle dynamics in the US stock market from 2000 to the present.

---

## 📂 Repository Structure

The framework is structured as a modular quantitative codebase, separating configuration, data ingestion, indicator calculations, statistical modeling, machine learning forecasting, plotting, and reporting:

```text
├── config/
│   └── config.yaml                     # Central parameters (tickers, macro variables, crisis dates)
├── data/
│   ├── raw/                            # Ingested raw stock and FRED macro CSVs
│   └── processed/                      # Cleaned, frequency-aligned master dataset
├── notebooks/                          # Empty directory for exploratory Jupyter notebooks
├── src/
│   ├── __init__.py                     # Package initialization
│   ├── downloader.py                   # Data downloader & timezone-naive data cleaner
│   ├── indicators.py                   # Feature engineer (returns, rolling volatilities, Sharpe, beta, alpha)
│   ├── macro.py                        # Regime detection (rate cycles, inflation) & crisis stats
│   ├── analysis.py                     # Advanced models (PCA, KMeans/Hierarchical clustering, HMM, MST Networks)
│   ├── models.py                       # ML Forecasting (Random Forest, XGBoost, LightGBM, PyTorch LSTM) & SHAP
│   ├── charts.py                       # Interactive, dark-themed Plotly chart generator
│   └── utils.py                        # Report generators (Jinja2 HTML, ReportLab PDF, multi-tab Excel)
├── output/
│   ├── charts/                         # Output folder for interactive HTML & static PNG figures
│   └── reports/                        # Output folder for PDF, Excel, and Dashboard reports
├── main.py                             # Main pipeline orchestrator script
├── requirements.txt                    # List of Python dependencies
└── README.md                           # Documentation and code walkthrough
```

---

## 🛠️ Installation & Setup

1. **Prerequisites**: Python 3.10 to 3.12 (highly recommended).
2. **Clone the repository** (or navigate to the workspace directory).
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Execution**:
   To run the complete pipeline (downloading raw data, running all models, plotting, and generating reports):
   ```bash
   python main.py
   ```
   If you have already run the pipeline once and want to re-run modeling/reports using cached data without re-downloading:
   ```bash
   python main.py --skip-downloads
   ```

---

## 🔍 Module & Function Documentation

### ⚙️ `config/config.yaml`
A YAML file acting as the configuration layer. Modifying this file lets researchers change tickers, add macro series, redefine crisis date ranges, or edit model hyperparameters without altering source code.

---

### 📥 `src/downloader.py`
Manages data extraction from remote APIs, frequency alignment, cleaning, and local file storage.
- **`DataDownloader.__init__(config_path)`**: Initializes configuration parameters and establishes directory trees.
- **`DataDownloader.download_equities()`**: Fetches daily stock data (OHLCV) for market benchmarks (`SPY`, `QQQ`, `DIA`, `IWM`) and 11 sector ETFs using `yfinance`. Saves them to `data/raw/{TICKER}.csv`.
- **`DataDownloader.download_fred_macro()`**: Directly downloads macroeconomic series from FRED's public HTTP CSV endpoints (e.g. Fed Funds Rate, CPI, Money Supply, Yields, GDP, Unemployment, Gold, Oil) to bypass API key requirements.
- **`DataDownloader.download_yahoo_macro()`**: Fetches market-based macro indices (VIX, Dollar Index) using `yfinance`.
- **`DataDownloader.clean_and_merge()`**: Merges all raw dataframes onto a unified timezone-naive daily timeline based on `SPY` trading days. It handles frequency mismatches (daily yields, monthly CPI, quarterly GDP) via **forward-filling** (`ffill`) to prevent look-ahead bias, and outputs a clean master dataset saved to `data/processed/master_dataset.csv`.

---

### 📐 `src/indicators.py`
Computes rolling quantitative features and risk metrics.
- **`FeatureEngineer.calculate_indicators(df)`**: Performs feature engineering on the master dataset:
  - **Returns**: Daily (`Return_1D`), Weekly (`Return_5D`), and Monthly (`Return_21D`) percentage changes.
  - **Volatility**: Annualized 21-day, 63-day, and 252-day rolling volatilities.
  - **Moving Averages**: 50-day and 200-day Simple and Exponential Moving Averages.
  - **Relative Strength**: Relative returns compared to `SPY` and a standard 14-day Relative Strength Index (RSI).
  - **Drawdowns**: Current peak-to-trough drawdowns and lifetime/rolling maximum drawdowns.
  - **Sharpe Ratio**: Rolling 252-day annualized Sharpe Ratio using the FRED Fed Funds Rate as the daily risk-free rate.
  - **Alphas & Betas**: Rolling 252-day CAPM Alpha and Beta coefficients against `SPY`.

---

### 🌐 `src/macro.py`
Segments the dataset across macro cycles and compiles statistics for the target crisis periods.
- **`MacroAnalyzer.analyze_crises(df)`**: Computes sector-specific metrics for the defined crises:
  - **Returns**: Total Return, Crash Phase Return (start to SPY trough), and Recovery Return (SPY trough to end).
  - **Drawdowns & Volatility**: Maximum drawdown and annualized volatility.
  - **Recovery Speed**: Time in business days for a sector to recover its pre-crisis peak after hitting its crisis trough.
- **`MacroAnalyzer.answer_research_questions(df)`**: Dynamically segments the dataset based on economic indicators:
  - *Rate Hikes/Cuts*: Segments based on a rolling 6-month change in the Fed Funds Rate.
  - *High Inflation*: Segments based on YoY CPI inflation > 3.0%.
  - *Recessions*: Segments based on the **Sahm Rule** (3-month moving average of Unemployment Rate rising 0.50% above its 12-month minimum).
  - *Recoveries*: Segments based on a 6-month drop in Unemployment.

---

### 🔬 `src/analysis.py`
Implements advanced multivariate quantitative models.
- **`QuantitativeAnalyzer.run_pca(df)`**: Standardizes sector returns and fits Principal Component Analysis (PCA). Returns factor loadings (the components) and explained variance ratios (e.g. PC1 = general equity beta, PC2 = cyclical vs defensive tilt).
- **`QuantitativeAnalyzer.run_clustering(df)`**: Standardizes sector correlation profiles and performs:
  - **KMeans**: Clusters sectors based on correlation distance.
  - **Hierarchical Clustering**: Returns agglomerative groupings and linkage matrices to draw dendrograms.
- **`QuantitativeAnalyzer.detect_market_regimes_hmm(df)`**: Fits a 3-state Gaussian **Hidden Markov Model (HMM)** on SPY returns and rolling volatility. The hidden states are automatically sorted by average volatility: State 0 (Low Volatility / Bull), State 1 (Medium Volatility / Transition), State 2 (High Volatility / Bear). Returns the regime classifications and transition probability matrix.
- **`QuantitativeAnalyzer.analyze_correlation_network(df)`**: Builds a network graph of sectors using `networkx`. Computes the **Minimum Spanning Tree (MST)** using correlation distance, calculates node centrality metrics, and generates a rolling window analysis of network metrics (diameter, average path length) to identify systemic clustering.

---

### 🤖 `src/models.py`
Executes predictive machine learning models to forecast sector returns.
- **`SectorForecaster.prepare_data(df, target_sector)`**: Prepares features (macro indicators, index indicators, sector technicals) and labels (5-day forward return of the target sector). Splits data chronologically to prevent time leakage, and scales features.
- **`SectorForecaster.train_random_forest(data)`**: Trains a Random Forest Regressor and evaluates test MSE, MAE, and $R^2$.
- **`SectorForecaster.train_xgboost(data)`**: Trains an XGBoost Regressor (with safe import fallback).
- **`SectorForecaster.train_lightgbm(data)`**: Trains a LightGBM Regressor (with safe import fallback).
- **`SectorForecaster.train_lstm(data)`**: Creates sequential historical windows (length=10) and trains a PyTorch-based **Long Short-Term Memory (LSTM)** neural network.
- **`SectorForecaster.get_feature_importance(model, feature_names)`**: Computes feature importances for tree models.
- **`SectorForecaster.run_shap_analysis(model, data)`**: Computes SHAP values on the test set using a tree explainer.

---

### 📊 `src/charts.py`
Generates dark-themed interactive visualizations using `Plotly`.
- **`ChartGenerator.plot_cumulative_returns()`**: Compares performance of all sectors and SPY.
- **`ChartGenerator.plot_correlation_matrix()`**: Plots the full-history correlation heatmap.
- **`ChartGenerator.plot_rolling_correlations()`**: Plots the rolling correlation of sectors with SPY over time.
- **`ChartGenerator.plot_drawdowns()`**: Generates an underwater drawdown chart.
- **`ChartGenerator.plot_capital_rotation()`**: Plots a **Relative Rotation Graph (RRG)** (RS-Ratio vs RS-Momentum) showing sector rotation trajectories across quadrants.
- **`ChartGenerator.plot_market_regimes_hmm()`**: Overlays HMM-detected regimes as background shading (Green/Orange/Red) on the SPY price chart.
- **`ChartGenerator.plot_risk_return_scatter()`**: Plots risk vs return scatter with markers sized by Sharpe ratio.
- **`ChartGenerator.plot_monthly_heatmap()`**: Calendar grid showing monthly returns.
- **`ChartGenerator.plot_correlation_network_plotly()`**: Plots the Minimum Spanning Tree network interactively using spring positions.

---

### 📝 `src/utils.py`
Handles formatting, logging, and document exports.
- **`setup_logging()`**: Configures console stream and file logging.
- **`ReportExporter.export_to_excel()`**: Creates a multi-tab workbook (`quantitative_results.xlsx`) containing regime summaries, crisis performance, PCA loadings, ML metrics, and raw data.
- **`ReportExporter.generate_html_dashboard()`**: Generates a single-page HTML page (`index.html`) showing the key research question answers alongside a responsive iframe layout displaying the interactive Plotly figures.
- **`ReportExporter.generate_pdf_report()`**: Uses `reportlab` to construct a multi-page research paper PDF (`research_report.pdf`) with custom page numbering (NumberedCanvas), running headers, cover page, and formatted quantitative tables.

---

## 📈 Research Questions Answered

The framework automatically answers the core research questions in the console, Excel sheet, and PDF report:
1. **Which sector leads after rate hikes?** Analyzed during periods where the Fed Funds Rate increases by more than 25 bps over a rolling 6-month window.
2. **Which sector leads after rate cuts?** Analyzed during periods where the Fed Funds Rate decreases by more than 25 bps over a rolling 6-month window.
3. **Which sector performs best during high inflation?** Evaluated when the YoY CPI change is above 3.0%.
4. **Which sector outperforms during recessions?** Flagged by the Sahm Rule (unemployment rate expansion).
5. **Which sector leads during recoveries?** Defined by a significant 6-month contraction in the unemployment rate.
6. **How does capital rotate?** Modeled using the Relative Rotation Graph (RRG) trajectory and rolling MST path lengths.

---

## 🚀 How to Extend the Framework

This repository is designed to serve as a base for ongoing quantitative research:
1. **Adding New Sector / Asset ETFs**:
   To add more sectors (e.g. healthcare subsectors like `IBB`, or international ETFs like `EEM`), simply append the tickers to the `sector_tickers` list in `config/config.yaml`. The downloader and feature engineer will automatically process them.
2. **Changing Macro Indicators**:
   To add a new macroeconomic indicator from FRED (e.g., Household Debt `HOSTEBTAS`, or Retail Sales `RSXFS`), add the FRED ID and a user-friendly name under `fred_macro_series` in `config/config.yaml`.
3. **Tuning Machine Learning Horizons**:
   The forecasting window is set to 5 trading days by default. To predict monthly returns instead, change `prediction_horizon` under `ml` in `config/config.yaml` to `21`.
4. **Customizing HMM Regimes**:
   You can increase the number of hidden market regimes (e.g., 4 states representing Low, Medium, High-Bull, High-Bear volatility) by changing the HMM `n_components` in the config file.
#   S e c t o r _ r o t a t i o n  
 