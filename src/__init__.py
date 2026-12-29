"""
CMP6202 - Artificial Intelligence and Machine Learning (BCU, Level 6)
=====================================================================
Reusable library for the NYC Yellow Taxi coursework project.

The package is deliberately split so that every stage of the ML lifecycle is a
separate, testable unit instead of one monolithic notebook:

    config      -- single source of truth for paths, constants, split dates,
                   cleaning thresholds and feature lists.
    io_utils    -- out-of-core access to the 108 monthly Parquet files with
                   schema harmonisation (the TLC schema drifts across years).
    eda         -- full-population exploratory analysis using streaming
                   aggregation (524M rows never enter RAM at once).
    features    -- leakage-aware feature engineering, including historical
                   zone-pair encodings fitted on TRAINING data only.
    datasets    -- construction of the temporally split modelling tables.
    models      -- model zoo + unified training / scoring harness.
    evaluate    -- metrics, diagnostic plots, SHAP and error analysis.
"""

__version__ = "1.0.0"
