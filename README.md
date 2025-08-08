# Backtester

A custom backtesting engine with an example neural network-based trading strategy for equity prediction and algorithmic trading.

## Overview

This project implements a basic backtesting framework that combines machine learning with quantitative trading strategies. The system uses historical market data to train predictive models and evaluate trading performance.

## Key Features

- **Neural Network Integration**: PyTorch-based models for equity price prediction
- **Multi-Source Data Provider**: Supports Yahoo Finance, Alpha Vantage, and Stooq data sources
- **Performance Analytics**: Comprehensive metrics including Sharpe ratios, drawdowns, and risk-adjusted returns
- **HTML Reporting**: Automated generation of detailed backtest reports with visualizations

## Core Components

- `engine1.py` - Main backtesting engine with strategy execution and performance calculation
- `DataSources.py` - Multi-provider data fetching with fallback mechanisms
- `ModelStratTest.py` - **Coca-Cola Cross-Reference Model Test**
- `HTML Template` - Report generation template

## ModelStratTest.py - Coca-Cola Cross-Reference Model

This file demonstrates a cross-asset prediction strategy:

- **Objective**: Predict Coca-Cola (KO) equity prices using PepsiCo (PEP) price movements
- **Model**: Neural network trained with PyTorch on historical price relationships
- **Performance**: Achieves consistent Sharpe Ratios of 1.2+ through optimized trading signals
- **Strategy**: Implements risk management with position sizing, stop-losses, and volatility-based adjustments


## Quick Start

1. Install dependencies:
   ```bash
   pip install torch pandas numpy yfinance scikit-learn joblib tqdm
   ```

2. Run the Coca-Cola cross-reference model test:
   ```bash
   python ModelStratTest.py
   ```

3. View the generated backtest report in `backtest_report.html`

## Requirements

- Python 3.7+
- PyTorch
- pandas, numpy
- yfinance (or alternative data providers)
- scikit-learn
- joblib

## Configuration

### Environment Variables

Copy `.env.example` to `.env` and configure your API keys:

```bash
cp .env.example .env
# Edit .env with your actual API keys
```

**Required for full functionality:**
- `ALPHAVANTAGE_API_KEY` - For Alpha Vantage data provider (optional)
- `HUGGINGFACE_API_TOKEN` - For AI insights in reports (optional)

### Model Files

Place your trained model files in the `models/` directory:
- `models/PEPKO_model_joblibNewNew.pth` - Trained PyTorch model
- `models/PEPKO_scaler.pkl` - Fitted StandardScaler

## Data Sources

The system supports multiple data providers with automatic fallback:
- Yahoo Finance (primary)
- Stooq
- Alpha Vantage (requires API key)
