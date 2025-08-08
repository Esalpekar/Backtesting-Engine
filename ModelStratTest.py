import torch
import torch.nn as nn
import joblib
import pandas as pd
import numpy as np
import math
from sklearn.preprocessing import StandardScaler
import datetime
import time

# Import your backtesting engine classes.
from engine1 import Engine, Strategy, PerformanceCalculator, VisualizationEngine

# Import data providers from the DataSources folder.
from DataSources import (
    YFinanceDataProvider,
    StooqDataProvider,
    CompositeDataProvider
)

# ===============================
# Hyperparameters, Filepaths, and Risk Parameters
# ===============================
INPUT_SIZE = 50            # Use 50 days of PEP close prices as input
HIDDEN_SIZE = 64           # Must match the architecture used during training

# Model file paths - update these to point to your trained model files
# You can also use environment variables: os.environ.get("MODEL_PATH", "default_path")
MODEL_FILEPATH = "models/PEPKO_model_joblibNewNew.pth"  # Path to your trained PyTorch model
SCALER_FILEPATH = "models/PEPKO_scaler.pkl"             # Path to your fitted StandardScaler

# Risk management and signal parameters
RISK_FRACTION = 0.04           # Risk 1% of portfolio value per trade
PREDICTION_THRESHOLD = 0.001   # Minimum absolute predicted change required to trade
MAX_POSITION_FRACTION = 0.05   # Do not allocate more than 5% of portfolio per trade
MAX_SCALING = 5.0              # Maximum multiplier for scaling the base position size
ORDER_SPLIT_SIZE = 500         # Split orders larger than 500 shares into chunks

# ===============================
# Define the Neural Network Model
# ===============================
class StockPricePredictor(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(StockPricePredictor, self).__init__()
        self.hidden_layer1 = nn.Linear(input_size, hidden_size)
        self.hidden_layer2 = nn.Linear(hidden_size, hidden_size)
        self.hidden_layer3 = nn.Linear(hidden_size, hidden_size)
        self.hidden_layer4 = nn.Linear(hidden_size, hidden_size)
        self.hidden_layer5 = nn.Linear(hidden_size, hidden_size)
        self.output_layer  = nn.Linear(hidden_size, 1)
        # Use the same activation that was used during training
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.hidden_layer1(x))
        x = self.relu(self.hidden_layer2(x))
        x = self.relu(self.hidden_layer3(x))
        x = self.relu(self.hidden_layer4(x))
        x = self.relu(self.hidden_layer5(x))
        x = self.output_layer(x)
        return x

# ====================================
# Load the Trained Neural Network Model
# ====================================
model = StockPricePredictor(INPUT_SIZE, HIDDEN_SIZE)
state_dict = joblib.load(MODEL_FILEPATH)
model.load_state_dict(state_dict)
model.eval()

# ====================================
# Load the Pre-Fitted StandardScaler
# ====================================
scaler = joblib.load(SCALER_FILEPATH)

# ====================================
# Create a Composite Data Provider
# ====================================
# Create a list of providers to use in sequence
providers = [
    YFinanceDataProvider(),
    StooqDataProvider()
]
composite_provider = CompositeDataProvider(providers)

def get_data_with_retry(provider, symbol, start_date, end_date, max_retries=3, delay=60):
    """Get data with retry logic for rate limits."""
    for attempt in range(max_retries):
        try:
            print(f"Attempt {attempt + 1} for {symbol}...")
            data = provider.get_data(symbol, start_date, end_date)
            if data is not None and not data.empty:
                return data
            else:
                print(f"No data returned for {symbol}, attempt {attempt + 1}")
        except Exception as e:
            print(f"Error on attempt {attempt + 1} for {symbol}: {e}")

        if attempt < max_retries - 1:
            print(f"Waiting {delay} seconds before retry...")
            time.sleep(delay)

    return None

# ====================================
# Fetch Historical KO and PEP Data
# ====================================
start_date = datetime.date(2023, 1, 1)
end_date   = datetime.date(2024, 1, 1)

data_pep = get_data_with_retry(composite_provider, "PEP", start_date, end_date)
data_ko  = get_data_with_retry(composite_provider, "KO",  start_date, end_date)

# Ensure we got valid DataFrames
if data_pep is None or data_ko is None:
    raise ValueError("Data retrieval failed for PEP or KO; check your DataSources providers or logs.")

# ===============================
# Convert Multi-Level to Single-Level Using .xs()
# ===============================
# This slices out the second level ("PEP" or "KO") so columns become [Close, High, Low, Open, Volume]
if isinstance(data_pep.columns, pd.MultiIndex):
    data_pep = data_pep.xs("PEP", axis=1, level="Ticker").copy()
if isinstance(data_ko.columns, pd.MultiIndex):
    data_ko  = data_ko.xs("KO",  axis=1, level="Ticker").copy()

# ===============================
# Merge PEP and KO Closing Prices
# ===============================
df = pd.DataFrame({
    "PEP_Close": data_pep["Close"],
    "KO_Close":  data_ko["Close"]
})
df.dropna(inplace=True)

# ====================================================
# Compute Predictions Using 50-Day Windows of PEP Data
# ====================================================
window_size = 50
X_input = []
prediction_dates = []

for i in range(window_size, len(df)):
    window = df["PEP_Close"].iloc[i - window_size : i].values  # last 50 days of PEP prices
    X_input.append(window)
    prediction_dates.append(df.index[i])

X_input = np.array(X_input)
X_input_scaled = scaler.transform(X_input)
X_tensor = torch.tensor(X_input_scaled, dtype=torch.float32)

# Obtain predictions: these represent the percent change expected for KO.
with torch.no_grad():
    predicted_pct = model(X_tensor).numpy().flatten()
predictions_series = pd.Series(predicted_pct, index=prediction_dates)

# ====================================================
# Calculate Average True Range (ATR) for KO Data
# ====================================================
def compute_atr(df, period=14):
    df = df.copy()
    df['previous_close'] = df['Close'].shift(1)
    df['tr1'] = df['High'] - df['Low']
    df['tr2'] = (df['High'] - df['previous_close']).abs()
    df['tr3'] = (df['Low'] - df['previous_close']).abs()
    df['TR']  = df[['tr1', 'tr2', 'tr3']].max(axis=1)
    df['ATR'] = df['TR'].rolling(window=period, min_periods=1).mean()
    return df

# Compute ATR on the full KO dataset. 
# (Now that data_ko is single-level columns [Close, High, Low, Open, Volume], this is fine.)
data_ko = compute_atr(data_ko, period=14)

# Restrict KO data to dates where predictions exist
bt_df = data_ko.loc[predictions_series.index].copy()
bt_df["Predicted_pct"] = predictions_series

# ====================================================
# Define the Model-Driven Strategy
# ====================================================
class KOModelStrategy(Strategy):
    def on_bar(self):
        current_date = self.current_idx
        
        # Read predicted % change for KO
        prediction = self.data.loc[current_date, "Predicted_pct"]
        
        # Read current KO price and ATR
        current_price = self.data.loc[current_date, "Close"]
        current_atr   = self.data.loc[current_date, "ATR"]
        
        # Skip trading for weak signals
        if abs(prediction) < PREDICTION_THRESHOLD:
            self.log(f"Skipping trade on {current_date.date()} due to weak signal (prediction: {prediction:.4f})")
            return
        
        if current_atr <= 0:
            self.log(f"Skipping trade on {current_date.date()} because ATR is non-positive.")
            return
        
        # Calculate portfolio value and risk
        portfolio_value = getattr(self.engine, 'portfolio_value', self.engine.cash)
        risk_dollars = portfolio_value * RISK_FRACTION
        
        # Base position size based on ATR
        base_shares = risk_dollars / current_atr
        
        # Scale trade based on signal strength, capped by MAX_SCALING
        strength_factor = min((abs(prediction) / PREDICTION_THRESHOLD), MAX_SCALING)
        proposed_shares = int(base_shares * strength_factor)
        
        # Limit trade size to not exceed a fraction of the portfolio
        max_shares_allowed = int((portfolio_value * MAX_POSITION_FRACTION) / current_price)
        final_shares = min(proposed_shares, max_shares_allowed)
        
        if final_shares <= 0:
            self.log(f"Skipping trade on {current_date.date()} due to zero calculated share size.")
            return
        
        side = "BUY" if prediction > 0 else "SELL"
        
        # A simple 1-ATR stop-loss
        if side == "BUY":
            stop_loss = current_price - current_atr
        else:
            stop_loss = current_price + current_atr
        
        # Split large orders into smaller chunks
        orders = []
        remaining_shares = final_shares
        while remaining_shares > 0:
            order_qty = ORDER_SPLIT_SIZE if remaining_shares >= ORDER_SPLIT_SIZE else remaining_shares
            orders.append(order_qty)
            remaining_shares -= order_qty
        
        # Place the orders
        for qty in orders:
            if side == "BUY":
                self.buy("KO", qty)
            else:
                self.sell("KO", qty)
            
            self.log(
                f"Trade: {side} {qty} shares on {current_date.date()} at ~${current_price:.2f} "
                f"| Signal: {prediction:.4f} | Stop-Loss: ${stop_loss:.2f}"
            )

    def log(self, message):
        print(message)

# ====================================================
# Run the Backtesting Engine with the Strategy
# ====================================================
engine = Engine(initial_cash=1_000_000)
engine.add_data(bt_df)

strategy = KOModelStrategy()
engine.add_strategy(strategy)
strategy.engine = engine  # Provide engine reference for convenience

# Run the engine and get the basic stats.
basic_stats = engine.run()


# Instantiate the PerformanceCalculator with the engine's portfolio history, the trade list,
# the basic stats, and the risk-free rate (adjust if needed).
perf_calc = PerformanceCalculator(
    portfolio_results=engine.portfolio_history,
    trades=strategy.trades,
    initial_stats=basic_stats,  # basic stats from engine.run()
)

# Get the full, detailed stats including risk, return, drawdown, and trade analysis metrics.
full_stats = perf_calc.get_all_stats()

# Now pass the full_stats dictionary to the VisualizationEngine.
viz_engine = VisualizationEngine(
    portfolio_results=engine.portfolio_history,
    trades=strategy.trades,
    stats=full_stats,  # full, detailed stats now
    predictions=predictions_series,
    template_file="HTML Template"
)
viz_engine.show_report()