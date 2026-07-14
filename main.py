import os
import yaml
import logging
import pandas as pd
import numpy as np
from datetime import datetime

# Core imports
from src.utils import setup_logging, ReportExporter
from src.downloader import DataDownloader
from src.indicators import FeatureEngineer
from src.macro import MacroAnalyzer
from src.analysis import QuantitativeAnalyzer
from src.models import SectorClassifier
from src.charts import ChartGenerator

logger = logging.getLogger(__name__)

def main(run_downloads: bool = False):
    # 1. Initialize Logging
    setup_logging()
    logger.info("==============================================")
    logger.info("STARTING CAPITAL FLOW & SECTOR ROTATION PIPELINE")
    logger.info("==============================================")
    
    config_path = "config/config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    start_date = config.get("start_date", "2000-01-01")
    end_date = config.get("end_date", "2026-07-01")
    logger.info(f"Target Period: {start_date} to {end_date}")

    # 2. Data Downloading & Cleaning
    downloader = DataDownloader(config_path)
    if run_downloads:
        logger.info("--- Phase 2A: Downloading raw data ---")
        downloader.download_equities()
        downloader.download_fred_macro()
        downloader.download_yahoo_macro()
    else:
        logger.info("--- Phase 2A: Skipping downloads, using existing raw data ---")
        
    logger.info("--- Phase 2B: Merging and cleaning dataset ---")
    master_df = downloader.clean_and_merge()

    # 3. Feature Engineering
    logger.info("--- Phase 3: Feature Engineering ---")
    engineer = FeatureEngineer(config_path)
    master_df = engineer.calculate_indicators(master_df)

    # 4. Advanced Quantitative Analysis
    logger.info("--- Phase 4: Advanced Quantitative Analysis ---")
    analyzer = QuantitativeAnalyzer(config_path)
    
    # 4A. Run PCA on sectors
    pca_res = analyzer.run_pca(master_df)
    logger.info(f"PCA completed. PC1 explained variance: {pca_res['explained_variance'].iloc[0]*100:.2f}%")
    
    # 4B. Run Clustering
    cluster_res = analyzer.run_clustering(master_df)
    logger.info("Sector clustering completed.")
    
    # 4C. Detect regimes using HMM
    regime_series, trans_df = analyzer.detect_market_regimes_hmm(master_df)
    master_df["HMM_Regime"] = regime_series
    
    # 4D. Cointegration Tests
    coint_res = analyzer.run_cointegration_tests(master_df)
    logger.info(f"Engle-Granger Cointegration tests completed. Cointegrated pairs: {len(coint_res[coint_res['Cointegrated']])}")
    
    # 4E. Granger Causality Tests
    granger_res = analyzer.run_granger_causality(master_df)
    logger.info("Granger Causality tests completed.")
    
    # 4F. Structural Change-Point Detection
    change_points = analyzer.detect_change_points(master_df)
    
    # 4G. Correlation Network Analysis
    net_res = analyzer.analyze_correlation_network(master_df)
    logger.info("Correlation network analysis completed.")

    # 5. Crisis Analysis & Hypothesis Discovery
    logger.info("--- Phase 5: Crisis Analysis & Hypothesis Discovery ---")
    macro_anal = MacroAnalyzer(config_path)
    crises_stats = macro_anal.analyze_crises(master_df)
    research_answers = macro_anal.answer_research_questions(master_df)
    event_studies = macro_anal.run_event_studies(master_df)
    
    logger.info("\n--- HYPOTHESES VALIDATION RESULTS ---")
    for k, v in research_answers.items():
        if k == "description":
            continue
        if isinstance(v, dict):
            logger.info(f"Hypothesis: {k} -> {v.get('Status')} (P-Val: {v.get('P_Value', 1.0):.5f})")

    # 6. Machine Learning Regime Classification
    logger.info("--- Phase 6: Machine Learning Regime Classification ---")
    classifier = SectorClassifier(config_path)
    ml_data = classifier.prepare_classification_data(master_df)
    
    ml_metrics = {}
    ml_models = {}
    
    for target in ["Bull_Bear", "Expected_Leader", "Macro_Regime"]:
        res_clf = classifier.train_classifiers(ml_data, target)
        ml_metrics[target] = res_clf["metrics"]
        ml_models[target] = res_clf["models"]
        
        # Log performance
        best_model_name = "Random_Forest"
        best_model_acc = res_clf["metrics"]["Random_Forest"]["Accuracy"]
        logger.info(f"Target: {target} | RF Model Accuracy: {best_model_acc:.4f} | F1: {res_clf['metrics']['Random_Forest']['F1_Weighted']:.4f}")

    # 7. Visualization Generation
    logger.info("--- Phase 7: Generating Plotly Visualizations ---")
    charts_gen = ChartGenerator()
    sector_tickers = config.get("sector_tickers", [])
    
    # Standard charts
    charts_gen.plot_cumulative_returns(master_df, sector_tickers + ["SPY"])
    charts_gen.plot_correlation_matrix(cluster_res["corr_matrix"])
    charts_gen.plot_rolling_correlations(master_df, sector_tickers)
    charts_gen.plot_drawdowns(master_df, sector_tickers + ["SPY"])
    charts_gen.plot_capital_rotation(master_df, sector_tickers)
    charts_gen.plot_volatility(master_df, sector_tickers + ["SPY"])
    charts_gen.plot_risk_return_scatter(master_df, sector_tickers + ["SPY"])
    charts_gen.plot_macro_overlay(master_df)
    charts_gen.plot_market_regimes_hmm(master_df)
    charts_gen.plot_monthly_heatmap(master_df, "SPY")
    charts_gen.plot_crisis_comparison(crises_stats)
    
    # Dynamic community network
    charts_gen.plot_correlation_network_plotly(net_res["mst"], net_res.get("communities"))
    
    # Advanced rotation & flow charts
    charts_gen.plot_capital_flow_map(master_df, sector_tickers)
    charts_gen.plot_sector_rotation_wheel(master_df, sector_tickers)
    
    # Event Study charts
    if "us_election_2016" in event_studies:
        charts_gen.plot_event_study(event_studies["us_election_2016"], "US Election 2016", "event_study_us_election_2016")
    if "us_election_2020" in event_studies:
        charts_gen.plot_event_study(event_studies["us_election_2020"], "US Election 2020", "event_study_us_election_2020")
    if "svb_collapse" in event_studies:
        charts_gen.plot_event_study(event_studies["svb_collapse"], "SVB Regional Banking Collapse", "event_study_svb_collapse")

    # 8. Report Exportation
    logger.info("--- Phase 8: Exporting Quantitative Reports ---")
    exporter = ReportExporter(config_path)
    
    # Excel multi-tab spreadsheet
    excel_path = exporter.export_to_excel(
        df=master_df,
        crises_stats=crises_stats,
        research_answers=research_answers,
        pca_loadings=pca_res["loadings"],
        coint_res=coint_res,
        granger_res=granger_res,
        ml_metrics=ml_metrics
    )
    
    # CSV Master dataset (processed features)
    csv_processed_path = "data/processed/master_processed_features.csv"
    master_df.to_csv(csv_processed_path)
    logger.info(f"Saved master processed features CSV to {csv_processed_path}")
    
    # HTML Interactive tabbed dashboard
    dashboard_path = exporter.generate_html_dashboard(research_answers)
    
    # PDF summary report
    pdf_path = exporter.generate_pdf_report(
        crises_stats=crises_stats,
        research_answers=research_answers,
        pca_res=pca_res,
        coint_res=coint_res,
        granger_res=granger_res,
        change_points=change_points,
        ml_metrics=ml_metrics
    )

    logger.info("==============================================")
    logger.info("PIPELINE EXECUTED SUCCESSFULLY AND COMPLETED!")
    logger.info(f"PDF Report saved at: {pdf_path}")
    logger.info(f"Excel Sheet saved at: {excel_path}")
    logger.info(f"Dashboard saved at: {dashboard_path}")
    logger.info("==============================================")

if __name__ == "__main__":
    import sys
    # Allow passing '--download' to rerun the downloader
    download = "--download" in sys.argv
    main(run_downloads=download)
