# DataSources.py

import os
import datetime
import logging
import pandas as pd
from abc import ABC, abstractmethod

# -------------------------------------
# Global Logging Configuration (Optional)
# -------------------------------------
# Adjust the logging level here (e.g., DEBUG, INFO, WARNING, ERROR)
logging.basicConfig(level=logging.INFO)

# -------------------------------------
# API Key Configuration
# -------------------------------------
# IMPORTANT: Never commit actual API keys to version control!
# Set environment variables or use a secure config file for production.
#
# To use Alpha Vantage, set the environment variable:
# export ALPHAVANTAGE_API_KEY="your_actual_api_key_here"
#
# For other providers, add them following the same pattern:
# export OTHER_API_KEY="your_other_api_key_here"
API_KEYS = {
    "ALPHA_VANTAGE": os.environ.get("ALPHAVANTAGE_API_KEY", "YOUR_ALPHA_VANTAGE_API_KEY_HERE"),
    # Add other API keys following the same pattern:
    # "OTHER_SERVICE": os.environ.get("OTHER_API_KEY", "YOUR_OTHER_API_KEY_HERE"),
}

# -------------------------------------
# Abstract Provider Interface
# -------------------------------------
class DataProvider(ABC):
    """
    Abstract base class for free data providers.
    Each provider must implement get_data(symbol, start, end),
    returning a pd.DataFrame with columns: ['Open', 'High', 'Low', 'Close', 'Volume'].
    """
    @abstractmethod
    def get_data(self, symbol: str, start: datetime.date, end: datetime.date) -> pd.DataFrame:
        pass

# -------------------------------------
# Yahoo Finance Provider
# -------------------------------------
try:
    import yfinance as yf
except ImportError:
    logging.warning("yfinance not installed. YFinanceDataProvider will not work.")

class YFinanceDataProvider(DataProvider):
    """
    Retrieves price data from Yahoo Finance via yfinance.
    """
    def __init__(self):
        self.name = "Yahoo Finance"

    def get_data(self, symbol: str, start: datetime.date, end: datetime.date) -> pd.DataFrame:
        if 'yf' not in globals():
            logging.error(f"{self.name}: yfinance not installed or not imported.")
            return None

        try:
            logging.debug(f"{self.name}: Fetching data for {symbol}, {start} to {end}")
            df = yf.download(symbol, start=start, end=end, progress=False)

            # Typical columns: [Open, High, Low, Close, Adj Close, Volume]
            if df.empty:
                logging.warning(f"{self.name}: No data returned for {symbol} in date range.")
                return None

            # Drop 'Adj Close' if present
            if 'Adj Close' in df.columns:
                df.drop(columns=['Adj Close'], inplace=True)

            # Ensure columns exist
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                if col not in df.columns:
                    logging.warning(f"{self.name}: Missing required column: {col}")
                    return None

            df.sort_index(inplace=True)
            logging.info(f"{self.name}: Successfully retrieved data for {symbol}.")
            return df

        except Exception as e:
            logging.error(f"{self.name}: Error fetching data for {symbol}: {e}")
            return None

# -------------------------------------
# Alpha Vantage Provider
# -------------------------------------
try:
    from alpha_vantage.timeseries import TimeSeries
except ImportError:
    logging.warning("alpha_vantage library not installed. AlphaVantageDataProvider will not work.")

class AlphaVantageDataProvider(DataProvider):
    """
    Retrieves price data from Alpha Vantage. Free tier has daily call limits.
    """
    def __init__(self, api_key: str = None):
        self.name = "Alpha Vantage"
        # Prefer the passed api_key; otherwise fallback to global config
        self.api_key = api_key or API_KEYS.get("ALPHA_VANTAGE")

        if not self.api_key or self.api_key == "YOUR_ALPHA_VANTAGE_API_KEY_HERE":
            logging.error(f"{self.name}: No valid API key. Please set ALPHAVANTAGE_API_KEY environment variable or pass to constructor.")

    def get_data(self, symbol: str, start: datetime.date, end: datetime.date) -> pd.DataFrame:
        if 'TimeSeries' not in globals():
            logging.error(f"{self.name}: alpha_vantage not installed or failed to import.")
            return None

        if not self.api_key or self.api_key == "YOUR_ALPHA_VANTAGE_API_KEY_HERE":
            logging.error(f"{self.name}: Cannot fetch data without a valid API key.")
            return None

        try:
            logging.debug(f"{self.name}: Fetching {symbol} (daily, full) from Alpha Vantage.")
            ts = TimeSeries(key=self.api_key, output_format='pandas')
            data, _ = ts.get_daily(symbol=symbol, outputsize='full')

            # Returned columns: '1. open','2. high','3. low','4. close','5. volume'
            if data.empty:
                logging.warning(f"{self.name}: No data returned for {symbol}. Possibly invalid symbol or date.")
                return None

            # Rename to our standardized columns
            data.rename(columns={
                '1. open':   'Open',
                '2. high':   'High',
                '3. low':    'Low',
                '4. close':  'Close',
                '5. volume': 'Volume'
            }, inplace=True)

            # Convert index to datetime, then filter the requested range
            data.index = pd.to_datetime(data.index)
            mask = (data.index >= pd.to_datetime(start)) & (data.index <= pd.to_datetime(end))
            data = data.loc[mask]

            if data.empty:
                logging.warning(f"{self.name}: No data in requested date range for {symbol}.")
                return None

            # Ensure columns
            for col in ['Open','High','Low','Close','Volume']:
                if col not in data.columns:
                    logging.warning(f"{self.name}: Missing required column: {col}")
                    return None

            data.sort_index(inplace=True)
            logging.info(f"{self.name}: Successfully retrieved data for {symbol}.")
            return data

        except Exception as e:
            logging.error(f"{self.name}: Error fetching data for {symbol}: {e}")
            return None

# -------------------------------------
# Stooq Provider
# -------------------------------------
try:
    import pandas_datareader.data as web
except ImportError:
    logging.warning("pandas_datareader not installed. StooqDataProvider will not work.")

class StooqDataProvider(DataProvider):
    """
    Retrieves price data from Stooq via pandas_datareader.
    """
    def __init__(self):
        self.name = "Stooq"

    def get_data(self, symbol: str, start: datetime.date, end: datetime.date) -> pd.DataFrame:
        if 'web' not in globals():
            logging.error(f"{self.name}: pandas_datareader not installed or not imported.")
            return None

        try:
            logging.debug(f"{self.name}: Fetching data for {symbol}, {start} to {end}.")
            df = web.DataReader(symbol, 'stooq', start, end)
            # Usually returns columns: 'Open','High','Low','Close','Volume'
            if df.empty:
                logging.warning(f"{self.name}: No data returned for {symbol} in date range.")
                return None

            df.sort_index(inplace=True)

            # Ensure columns
            for col in ['Open','High','Low','Close','Volume']:
                if col not in df.columns:
                    logging.warning(f"{self.name}: Missing required column: {col}")
                    return None

            logging.info(f"{self.name}: Successfully retrieved data for {symbol}.")
            return df

        except Exception as e:
            logging.error(f"{self.name}: Error fetching data for {symbol}: {e}")
            return None

# -------------------------------------
# Composite Data Provider
# -------------------------------------
class CompositeDataProvider(DataProvider):
    """
    Attempts to retrieve data from each provider in sequence.
    Returns the first non-empty DataFrame or None if all fail.
    """
    def __init__(self, providers: list[DataProvider]):
        self.providers = providers

    def get_data(self, symbol: str, start: datetime.date, end: datetime.date) -> pd.DataFrame:
        logging.info(f"CompositeDataProvider: Fetching data for {symbol} "
                     f"from {len(self.providers)} providers in sequence.")
        for provider in self.providers:
            df = provider.get_data(symbol, start, end)
            if df is not None and not df.empty:
                logging.info(f"CompositeDataProvider: Data retrieved from {provider.name}.")
                return df
            else:
                logging.debug(f"CompositeDataProvider: {provider.name} had no valid data for {symbol}, trying next.")
        logging.warning(f"CompositeDataProvider: Could not fetch data for {symbol} from any provider.")
        return None

# -------------------------------------
# Factory Function for Default Providers
# -------------------------------------
def get_default_providers() -> list:
    """
    Returns a list of DataProvider instances. This makes it easy to add/remove providers
    in one place. For example, you might only add YFinance by default, or
    conditionally add others if an API key is detected.
    """
    providers = []

    # Always add Yahoo Finance
    providers.append(YFinanceDataProvider())

    # Optionally add Alpha Vantage if there's a valid API key
    av_key = API_KEYS.get("ALPHA_VANTAGE")
    if av_key and av_key != "YOUR_ALPHA_VANTAGE_API_KEY_HERE":
        providers.append(AlphaVantageDataProvider(api_key=av_key))

    # Optionally add Stooq if you want
    providers.append(StooqDataProvider())

    return providers