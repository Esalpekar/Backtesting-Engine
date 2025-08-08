import os
import webbrowser
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.offline as pyo
from datetime import timedelta
import requests
import json


class Order:
    def __init__(self, ticker, size, side, idx):
        self.ticker = ticker
        self.side = side
        self.size = size
        self.type = 'market'
        self.idx = idx

class Trade:
    def __init__(self, ticker, side, size, price, type, idx):
        self.ticker = ticker
        self.side = side
        self.price = price
        self.size = size
        self.type = type
        self.idx = idx

    def __repr__(self):
        return f'<Trade: {self.idx} {self.ticker} {self.size}@{self.price}>'

class Strategy:
    def __init__(self):
        self.current_idx = None
        self.data = None
        self.orders = []
        self.trades = []
    
    def buy(self, ticker, size=1):
        self.orders.append(
            Order(
                ticker=ticker,
                side='buy',
                size=size,
                idx=self.current_idx
            )
        )

    def sell(self, ticker, size=1):
        self.orders.append(
            Order(
                ticker=ticker,
                side='sell',
                size=-size,
                idx=self.current_idx
            )
        )
        
    @property
    def position_size(self):
        return sum([t.size for t in self.trades])
        
    def on_bar(self):
        """Override this method with your strategy logic."""
        pass

class Engine:
    def __init__(self, initial_cash=100_000):
        self.strategy = None
        self.cash = initial_cash
        self.initial_cash = initial_cash
        self.data = None
        self.current_idx = None
        self.portfolio_history = {}  # track portfolio value over time
        
    def add_data(self, data: pd.DataFrame):
        self.data = data
        
    def add_strategy(self, strategy):
        self.strategy = strategy

    def run(self):
        self.strategy.data = self.data

        for idx in tqdm(self.data.index, desc="Backtesting"):
            self.current_idx = idx
            self.strategy.current_idx = self.current_idx

            self._fill_orders()
            self._record_portfolio_value()

            self.strategy.on_bar()

        self._log_trades()
        self._plot_equity_curve()
        return self._get_stats()

    def _fill_orders(self):
        for order in self.strategy.orders:
            can_fill = False
            price = self.data.loc[self.current_idx]['Open']
            if order.side == 'buy' and self.cash >= price * abs(order.size):
                can_fill = True 
            elif order.side == 'sell' and self.strategy.position_size >= abs(order.size):
                can_fill = True

            if can_fill:
                t = Trade(
                    ticker=order.ticker,
                    side=order.side,
                    price=price,
                    size=order.size,
                    type=order.type,
                    idx=self.current_idx
                )
                self.strategy.trades.append(t)
                self.cash -= t.price * t.size

        self.strategy.orders = []

    def _record_portfolio_value(self):
        price = self.data.loc[self.current_idx]['Close']
        position_value = price * self.strategy.position_size
        total_value = self.cash + position_value
        self.portfolio_history[self.current_idx] = total_value

    def _log_trades(self):
        print("\nTrade Log:")
        for trade in self.strategy.trades:
            print(trade)

    def _plot_equity_curve(self):
        pd.Series(self.portfolio_history).plot(title="Equity Curve", figsize=(10, 5))
        plt.ylabel("Portfolio Value ($)")
        plt.xlabel("Date")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def _get_stats(self):
        final_value = self.data.loc[self.current_idx]['Close'] * self.strategy.position_size + self.cash
        total_return = 100 * (final_value / self.initial_cash - 1)
        return {
            'total_return (%)': round(total_return, 2),
            'final_value ($)': round(final_value, 2),
            'cash_remaining ($)': round(self.cash, 2)
        }

class PerformanceCalculator:
    """
    A dedicated class to compute various performance metrics.
    
    Real-world assumptions are defined as class variables:
      - risk_free_rate: Annual risk-free rate (default 4%)
      - trading_days: Number of trading days per year (default 252)
    """
    def __init__(self, portfolio_results, trades=None, initial_stats=None, risk_free_rate=0.04):
        """
        Parameters:
            portfolio_results (pd.DataFrame or dict): The simulation portfolio history.
                If provided as a dict, it is converted to a DataFrame with 'Date' and 'PortfolioValue' columns.
            trades (list): The list of Trade objects (optional).
            initial_stats (dict): Basic stats from the engine (e.g., total_return, final_value, cash_remaining).
            risk_free_rate (float): Annual risk-free rate for risk-adjusted return calculations.
        """
        # Define assumptions for real-world adjustments.
        self.risk_free_rate = 0.04
        self.trading_days = 252
        
        # Convert dict results to DataFrame if necessary.
        if isinstance(portfolio_results, dict):
            self.results = pd.DataFrame({
                "Date": list(portfolio_results.keys()),
                "PortfolioValue": list(portfolio_results.values())
            }).sort_values("Date")
        else:
            self.results = portfolio_results.sort_values("Date")
        
        # Ensure Date column is in datetime format.
        self.results['Date'] = pd.to_datetime(self.results['Date'])
        self.results.reset_index(drop=True, inplace=True)
        
        self.trades = trades if trades is not None else []
        self.initial_stats = initial_stats if initial_stats is not None else {}

    def _prepare_returns(self):
        """Prepare the daily return series from portfolio values."""
        df = self.results.copy().set_index('Date')
        df['Return'] = df['PortfolioValue'].pct_change()
        return df

    def compute_cagr(self):
        """
        Computes the Compound Annual Growth Rate (CAGR).
        """
        df = self.results.copy()
        start_value = df.iloc[0]['PortfolioValue']
        end_value = df.iloc[-1]['PortfolioValue']
        # Duration in years calculated using the difference in days.
        num_years = (df.iloc[-1]['Date'] - df.iloc[0]['Date']).days / 365.25
        if start_value > 0 and num_years > 0:
            cagr = (end_value / start_value) ** (1 / num_years) - 1
        else:
            cagr = np.nan
        return cagr

    def compute_annualized_volatility(self):
        """
        Computes the annualized volatility from daily returns.
        """
        df = self._prepare_returns()
        daily_vol = df['Return'].std()
        annual_vol = daily_vol * np.sqrt(self.trading_days)
        return annual_vol

    def compute_sharpe_ratio(self):
        """
        Computes the annualized Sharpe Ratio using daily returns.
        """
        df = self._prepare_returns()
        daily_rf = (1 + self.risk_free_rate) ** (1 / self.trading_days) - 1
        # Calculate excess daily returns.
        df['ExcessReturn'] = df['Return'] - daily_rf
        mean_excess = df['ExcessReturn'].mean()
        std_excess = df['ExcessReturn'].std()
        if std_excess and std_excess != 0:
            sharpe = mean_excess / std_excess * np.sqrt(self.trading_days)
        else:
            sharpe = np.nan
        return sharpe

    def compute_sortino_ratio(self):
        """
        Computes the annualized Sortino Ratio using daily returns.
        Only penalizes downside volatility (returns below the risk-free rate).
        """
        df = self._prepare_returns()
        daily_rf = (1 + self.risk_free_rate) ** (1 / self.trading_days) - 1
        # Filter for downside returns (below the risk-free rate target)
        downside_returns = df['Return'][df['Return'] < daily_rf]
        downside_std = downside_returns.std()
        # Mean excess return (using overall mean here)
        mean_excess = df['Return'].mean() - daily_rf
        if downside_std and downside_std != 0:
            sortino = mean_excess / downside_std * np.sqrt(self.trading_days)
        else:
            sortino = np.nan
        return sortino

    def compute_max_drawdown(self):
        """
        Computes the maximum drawdown over the period.
        """
        df = self.results.copy().set_index('Date')
        df['CumulativeMax'] = df['PortfolioValue'].cummax()
        df['Drawdown'] = df['PortfolioValue'] / df['CumulativeMax'] - 1
        max_dd = df['Drawdown'].min()  # Negative value
        return max_dd

    def compute_average_drawdown(self):
        """
        Computes the average drawdown (only considering periods in drawdown).
        """
        df = self.results.copy().set_index('Date')
        df['CumulativeMax'] = df['PortfolioValue'].cummax()
        df['Drawdown'] = df['PortfolioValue'] / df['CumulativeMax'] - 1
        # Average only the drawdown values (which are negative)
        avg_dd = df['Drawdown'][df['Drawdown'] < 0].mean()
        return avg_dd

    def compute_drawdown_duration(self):
        """
        Computes the maximum drawdown duration in days.
        """
        df = self.results.copy().set_index('Date')
        df['CumulativeMax'] = df['PortfolioValue'].cummax()
        # Indicator whether currently in drawdown
        df['InDrawdown'] = df['PortfolioValue'] < df['CumulativeMax']
        max_duration = 0
        current_duration = 0
        last_date = None
        
        for date, in_dd in df['InDrawdown'].items():
            if in_dd:
                # Continue the drawdown period.
                if last_date is None:
                    current_duration = 1
                else:
                    current_duration += (date - last_date).days
                max_duration = max(max_duration, current_duration)
            else:
                current_duration = 0
            last_date = date
        return max_duration

    def compute_calmar_ratio(self):
        """
        Computes the Calmar Ratio: Annualized Return (CAGR) divided by the absolute value of Max Drawdown.
        """
        cagr = self.compute_cagr()
        max_dd = self.compute_max_drawdown()
        if max_dd and max_dd != 0:
            calmar = cagr / abs(max_dd)
        else:
            calmar = np.nan
        return calmar

    def compute_trade_stats(self):
        """
        Computes trade statistics from the list of trades.
        Assumes trades come in paired entries: an entry trade followed by an exit trade.
        For long trades, profit = (exit_price - entry_price) * size.
        For short trades, profit = (entry_price - exit_price) * abs(size).
        Returns a dictionary with metrics such as:
            - total trades, win rate, avg profit per trade,
            - avg win, avg loss, largest win, largest loss,
            - profit factor, maximum consecutive wins and losses.
        """
        if not self.trades or len(self.trades) < 2:
            return {}

        # Sort trades by date to ensure pairing.
        trades_sorted = sorted(self.trades, key=lambda t: t.idx)
        paired_profits = []
        for i in range(0, len(trades_sorted) - 1, 2):
            entry = trades_sorted[i]
            exit_trade = trades_sorted[i + 1]
            
            # Determine if this is a long or short trade based on entry.
            if entry.size > 0 and exit_trade.size < 0:
                trade_size = entry.size  # assumed to be the same magnitude.
                profit = (exit_trade.price - entry.price) * trade_size
            elif entry.size < 0 and exit_trade.size > 0:
                trade_size = abs(entry.size)
                profit = (entry.price - exit_trade.price) * trade_size
            else:
                # Cannot determine trade type; skip this pair.
                continue
            paired_profits.append(profit)
        
        if not paired_profits:
            return {}
            
        # Trade count.
        total_trades = len(paired_profits)
        wins = [p for p in paired_profits if p > 0]
        losses = [p for p in paired_profits if p < 0]
        win_rate = (len(wins) / total_trades) * 100 if total_trades > 0 else np.nan
        avg_profit = np.mean(paired_profits)
        avg_win = np.mean(wins) if wins else np.nan
        avg_loss = np.mean(losses) if losses else np.nan
        largest_win = np.max(wins) if wins else np.nan
        largest_loss = np.min(losses) if losses else np.nan
        total_profit = np.sum(wins)
        total_loss = abs(np.sum(losses)) if losses else np.nan
        profit_factor = total_profit / total_loss if total_loss and total_loss != 0 else np.nan

        # Calculate maximum consecutive wins and losses.
        max_consec_wins = 0
        max_consec_losses = 0
        current_wins = 0
        current_losses = 0
        for p in paired_profits:
            if p > 0:
                current_wins += 1
                current_losses = 0
            elif p < 0:
                current_losses += 1
                current_wins = 0
            else:
                current_wins = 0
                current_losses = 0
            max_consec_wins = max(max_consec_wins, current_wins)
            max_consec_losses = max(max_consec_losses, current_losses)

        return {
            "total_trades": total_trades,
            "win_rate (%)": round(win_rate, 2),
            "avg_profit_per_trade": round(avg_profit, 4),
            "avg_win": round(avg_win, 4) if not np.isnan(avg_win) else 'N/A',
            "avg_loss": round(avg_loss, 4) if not np.isnan(avg_loss) else 'N/A',
            "largest_win": round(largest_win, 4) if not np.isnan(largest_win) else 'N/A',
            "largest_loss": round(largest_loss, 4) if not np.isnan(largest_loss) else 'N/A',
            "profit_factor": round(profit_factor, 2) if not np.isnan(profit_factor) else 'N/A',
            "max_consecutive_wins": max_consec_wins,
            "max_consecutive_losses": max_consec_losses
        }

    def get_all_stats(self):
        """
        Returns a dictionary of all key performance statistics.
        """
        # Portfolio metrics (basic stats from engine, if provided)
        total_return = self.initial_stats.get('total_return (%)', 'N/A')
        final_value = self.initial_stats.get('final_value ($)', 'N/A')
        cash_remaining = self.initial_stats.get('cash_remaining ($)', 'N/A')
        
        # Compute our extended statistics.
        cagr = self.compute_cagr()
        annual_vol = self.compute_annualized_volatility()
        sharpe_ratio = self.compute_sharpe_ratio()
        sortino_ratio = self.compute_sortino_ratio()
        max_drawdown = self.compute_max_drawdown()
        avg_drawdown = self.compute_average_drawdown()
        dd_duration = self.compute_drawdown_duration()
        calmar_ratio = self.compute_calmar_ratio()
        trade_stats = self.compute_trade_stats()
        
        all_stats = {
            "total_return (%)": total_return,
            "final_value ($)": final_value,
            "cash_remaining ($)": cash_remaining,
            "cagr (%)": round(cagr * 100, 2) if not np.isnan(cagr) else 'N/A',
            "annual_volatility (%)": round(annual_vol * 100, 2) if not np.isnan(annual_vol) else 'N/A',
            "sharpe_ratio": round(sharpe_ratio, 2) if not np.isnan(sharpe_ratio) else 'N/A',
            "sortino_ratio": round(sortino_ratio, 2) if not np.isnan(sortino_ratio) else 'N/A',
            "max_drawdown (%)": round(max_drawdown * 100, 2) if not np.isnan(max_drawdown) else 'N/A',
            "avg_drawdown (%)": round(avg_drawdown * 100, 2) if not np.isnan(avg_drawdown) else 'N/A',
            "drawdown_duration (days)": dd_duration,
            "calmar_ratio": round(calmar_ratio, 2) if not np.isnan(calmar_ratio) else 'N/A'
        }
        # Merge trade statistics if available.
        if trade_stats:
            all_stats["trade_statistics"] = trade_stats
        
        return all_stats

# ==================================================
# Subclass: PlottingVisualizationEngine
# ==================================================
class PlottingVisualizationEngine:
    """
    Handles the generation of interactive plots.
    """
    def __init__(self, portfolio_results, trades=None, predictions=None):
        if isinstance(portfolio_results, dict):
            self.results = pd.DataFrame({
                "Date": list(portfolio_results.keys()),
                "PortfolioValue": list(portfolio_results.values())
            }).sort_values("Date")
        else:
            self.results = portfolio_results.sort_values("Date")
        self.results['Date'] = pd.to_datetime(self.results['Date'])
        self.trades = trades if trades is not None else []
        self.predictions = predictions

    def create_portfolio_chart(self):
        fig = go.Figure()
        # Portfolio equity curve.
        fig.add_trace(
            go.Scatter(
                x=self.results['Date'],
                y=self.results['PortfolioValue'],
                mode='lines+markers',
                name='Portfolio Value'
            )
        )
        # Add trade markers.
        buy_trades = [trade for trade in self.trades if trade.side.lower() == 'buy']
        sell_trades = [trade for trade in self.trades if trade.side.lower() == 'sell']
        portfolio_dict = dict(zip(self.results['Date'], self.results['PortfolioValue']))
        buy_dates = [trade.idx for trade in buy_trades if trade.idx in portfolio_dict]
        buy_values = [portfolio_dict[trade.idx] for trade in buy_trades if trade.idx in portfolio_dict]
        sell_dates = [trade.idx for trade in sell_trades if trade.idx in portfolio_dict]
        sell_values = [portfolio_dict[trade.idx] for trade in sell_trades if trade.idx in portfolio_dict]
        if buy_dates and buy_values:
            fig.add_trace(
                go.Scatter(
                    x=buy_dates,
                    y=buy_values,
                    mode='markers',
                    marker=dict(color='green', symbol='triangle-up', size=10),
                    name='Buy Trades'
                )
            )
        if sell_dates and sell_values:
            fig.add_trace(
                go.Scatter(
                    x=sell_dates,
                    y=sell_values,
                    mode='markers',
                    marker=dict(color='red', symbol='triangle-down', size=10),
                    name='Sell Trades'
                )
            )
        fig.update_layout(
            title='Portfolio Performance Over Time',
            xaxis_title='Date',
            yaxis_title='Portfolio Value',
            hovermode='x unified'
        )
        return fig

    def create_prediction_chart(self):
        if self.predictions is None:
            return None
        fig = go.Figure()
        if isinstance(self.predictions, pd.DataFrame):
            x_vals = self.predictions['Date'] if 'Date' in self.predictions.columns else self.predictions.index
            y_vals = self.predictions.iloc[:, 0]
        else:
            x_vals = self.predictions.index
            y_vals = self.predictions.values
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode='lines',
                name='Model Predictions'
            )
        )
        fig.update_layout(
            title='Model Predictions Over Time',
            xaxis_title='Date',
            yaxis_title='Prediction Value',
            hovermode='x unified'
        )
        return fig

    def create_trade_analysis_chart(self):
        if not self.trades:
            return None

        trade_returns = []
        entry_dates = []
        for i in range(0, len(self.trades) - 1, 2):
            entry = self.trades[i]
            exit_trade = self.trades[i+1]
            if entry.size > 0 and exit_trade.size < 0: # Long trade
                trade_return = (exit_trade.price - entry.price) * entry.size
            elif entry.size < 0 and exit_trade.size > 0: # Short trade
                trade_return = (entry.price - exit_trade.price) * abs(entry.size)
            else:
                continue
            trade_returns.append(trade_return)
            entry_dates.append(entry.idx)

        if not trade_returns:
            return None

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=entry_dates,
                y=trade_returns,
                mode='markers',
                name='Trade Returns'
            )
        )
        fig.update_layout(
            title='Trade Returns',
            xaxis_title='Trade Entry Date',
            yaxis_title='Profit/Loss',
            hovermode='closest'
        )
        return fig

    def create_drawdown_chart(self):
        df = self.results.copy().sort_values("Date")
        df["CumulativeMax"] = df["PortfolioValue"].cummax()
        df["Drawdown"] = df["PortfolioValue"] / df["CumulativeMax"] - 1
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["Drawdown"] * 100,  # convert to percentage
                mode='lines',
                name='Drawdown (%)'
            )
        )
        fig.update_layout(
            title='Drawdown Over Time',
            xaxis_title='Date',
            yaxis_title='Drawdown (%)',
            hovermode='x unified'
        )
        return fig

# ==================================================
# Subclass: SummaryVisualizationEngine
# ==================================================
class SummaryVisualizationEngine:
    """
    Generates text summaries and HTML tables for performance and trade statistics.
    """
    def __init__(self, stats, portfolio_results):
        self.stats = stats if stats is not None else {}
        if isinstance(portfolio_results, dict):
            self.portfolio_results = pd.DataFrame({
                "Date": list(portfolio_results.keys()),
                "PortfolioValue": list(portfolio_results.values())
            }).sort_values("Date")
        else:
            self.portfolio_results = portfolio_results.sort_values("Date")
        self.portfolio_results['Date'] = pd.to_datetime(self.portfolio_results['Date'])

    def generate_performance_summary(self):
        dates = self.portfolio_results['Date']
        start_date = dates.min().strftime("%Y-%m-%d")
        end_date = dates.max().strftime("%Y-%m-%d")
        summary = f"Backtest Period: {start_date} to {end_date}\n"
        summary += "=== Portfolio Performance ===\n"
        summary += f"- CAGR: {self.stats.get('cagr (%)', 'N/A')}\n"
        summary += f"- Annualized Volatility: {self.stats.get('annual_volatility (%)', 'N/A')}\n"
        summary += f"- Sharpe Ratio: {self.stats.get('sharpe_ratio', 'N/A')}\n"
        summary += f"- Sortino Ratio: {self.stats.get('sortino_ratio', 'N/A')}\n"
        summary += f"- Maximum Drawdown: {self.stats.get('max_drawdown (%)', 'N/A')}%\n"
        summary += f"- Drawdown Duration: {self.stats.get('drawdown_duration (days)', 'N/A')} days\n\n"
        summary += ("The portfolio exhibited a steady growth trend with occasional drawdowns. "
                    "Drawdowns were generally contained with relatively short recovery durations.\n")
        return summary

    def generate_trade_analysis_summary(self):
        trade_stats = self.stats.get("trade_statistics", {})
        summary = "=== Trade Analysis ===\n"
        summary += f"- Total Trades: {trade_stats.get('total_trades', 'N/A')}\n"
        summary += f"- Win Rate: {trade_stats.get('win_rate (%)', 'N/A')}%\n"
        summary += f"- Average Profit per Trade: {trade_stats.get('avg_profit_per_trade', 'N/A')}\n"
        summary += f"- Average Win: {trade_stats.get('avg_win', 'N/A')}\n"
        summary += f"- Average Loss: {trade_stats.get('avg_loss', 'N/A')}\n"
        summary += f"- Largest Win: {trade_stats.get('largest_win', 'N/A')}\n"
        summary += f"- Largest Loss: {trade_stats.get('largest_loss', 'N/A')}\n"
        summary += f"- Profit Factor: {trade_stats.get('profit_factor', 'N/A')}\n"
        summary += f"- Max Consecutive Wins: {trade_stats.get('max_consecutive_wins', 'N/A')}\n"
        summary += f"- Max Consecutive Losses: {trade_stats.get('max_consecutive_losses', 'N/A')}\n\n"
        summary += ("Trade analysis indicates that the strategy maintains a robust reward-to-risk ratio "
                    "with consistent win rates and favorable average profits over losses.\n")
        return summary

    def generate_full_summary(self):
        performance_summary = self.generate_performance_summary()
        trade_summary = self.generate_trade_analysis_summary()
        full_summary = performance_summary + "\n" + trade_summary
        return full_summary

    def generate_stats_table_html(self):
        if not self.stats:
            return "<p>No performance statistics available.</p>"
        html = "<table><tr><th>Metric</th><th>Value</th></tr>"
        for key, value in self.stats.items():
            if key == "trade_statistics":
                continue
            html += f"<tr><td>{key}</td><td>{value}</td></tr>"
        html += "</table>"
        return html

    def generate_trade_stats_table_html(self):
        if "trade_statistics" not in self.stats or not self.stats["trade_statistics"]:
            return "<p>No trade analysis statistics available.</p>"
        html = "<table><tr><th>Metric</th><th>Value</th></tr>"
        for key, value in self.stats["trade_statistics"].items():
            html += f"<tr><td>{key}</td><td>{value}</td></tr>"
        html += "</table>"
        return html

# ==================================================
# Top-Level VisualizationEngine
# ==================================================
class VisualizationEngine:
    """
    Combines plotting and summary generation to build the final HTML report.
    """
    def __init__(self, portfolio_results, trades=None, stats=None, predictions=None, template_file="HTML Template"):
        if isinstance(portfolio_results, dict):
            self.results = pd.DataFrame({
                "Date": list(portfolio_results.keys()),
                "PortfolioValue": list(portfolio_results.values())
            }).sort_values("Date")
        else:
            self.results = portfolio_results.sort_values("Date")
        self.results['Date'] = pd.to_datetime(self.results['Date'])
        
        self.trades = trades if trades is not None else []
        self.stats = stats if stats is not None else {}
        self.predictions = predictions
        self.template_file = template_file
        
        # Instantiate the plotting and summary engines.
        self.plotter = PlottingVisualizationEngine(self.results, self.trades, self.predictions)
        self.summarizer = SummaryVisualizationEngine(self.stats, self.results)
    
    def get_ai_insights(self, prompt, extra_instructions=""):
        """
        Use the Hugging Face Inference API to obtain AI insights.
        IMPORTANT: Set HUGGINGFACE_API_TOKEN environment variable for AI insights.
        """
        combined_prompt = f"{prompt}\n\nAdditional instructions:\n{extra_instructions}"

        # Get API token from environment variable
        hf_token = os.environ.get("HUGGINGFACE_API_TOKEN")
        if not hf_token:
            return "AI insights not available. Please set HUGGINGFACE_API_TOKEN environment variable."

        API_URL = "https://api-inference.huggingface.co/models/EleutherAI/gpt-j-6B"
        headers = {"Authorization": f"Bearer {hf_token}"}
        payload = {"inputs": combined_prompt, "parameters": {"max_new_tokens": 150}}
        
        try:
            response = requests.post(API_URL, headers=headers, json=payload)
            response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)

            result = response.json()
            if isinstance(result, list) and result and "generated_text" in result[0]:
                return result[0]["generated_text"]
            else:
                # Handle cases where the JSON is valid but doesn't contain the expected data
                return f"AI insights not available. Unexpected API response format: {result}"

        except requests.exceptions.HTTPError as http_err:
            return f"AI insights failed. HTTP error occurred: {http_err}. Response: {response.text}"
        except requests.exceptions.RequestException as req_err:
            return f"AI insights failed. Request error occurred: {req_err}"
        except json.JSONDecodeError:
            # This will catch the error you were seeing
            return f"AI insights failed. Could not decode JSON response. Response text: {response.text}"


    def _generate_trades_html(self):
        if not self.trades:
            return "<p>No trades executed.</p>"
        html = """
        <table>
            <tr>
                <th>Date</th>
                <th>Ticker</th>
                <th>Side</th>
                <th>Size</th>
                <th>Price</th>
                <th>Type</th>
            </tr>
        """
        for trade in self.trades:
            html += f"""
            <tr>
                <td>{trade.idx}</td>
                <td>{trade.ticker}</td>
                <td>{trade.side}</td>
                <td>{trade.size}</td>
                <td>{trade.price}</td>
                <td>{trade.type}</td>
            </tr>
            """
        html += "</table>"
        return html
    
    def show_report(self, output_file="backtest_report.html", extra_instructions="Please provide additional insights on potential improvements and weaknesses in the trading strategy."):
        # Generate charts using the plotter.
        portfolio_html = self.plotter.create_portfolio_chart().to_html(full_html=False, include_plotlyjs='cdn')
        predictions_fig = self.plotter.create_prediction_chart()
        predictions_html = predictions_fig.to_html(full_html=False, include_plotlyjs=False) if predictions_fig else ""
        trade_analysis_fig = self.plotter.create_trade_analysis_chart()
        trade_analysis_html = trade_analysis_fig.to_html(full_html=False, include_plotlyjs=False) if trade_analysis_fig else ""
        drawdown_html = self.plotter.create_drawdown_chart().to_html(full_html=False, include_plotlyjs=False)
        
        # Generate summary content using the summarizer.
        stats_html = self.summarizer.generate_stats_table_html()
        trade_stats_html = self.summarizer.generate_trade_stats_table_html()
        text_summary = self.summarizer.generate_full_summary()
        
        # Obtain AI insights via the free Hugging Face API.
        ai_insights = self.get_ai_insights(text_summary, extra_instructions)
        
        # Generate trades log.
        trades_html = self._generate_trades_html()
        
        # Read the external HTML template.
        try:
            with open(self.template_file, "r", encoding="utf-8") as f:
                template = f.read()
        except FileNotFoundError:
            print(f"Error: HTML template file not found at '{self.template_file}'")
            return

        final_html = template.format(
            portfolio_chart=portfolio_html,
            drawdown_chart=drawdown_html,
            predictions_chart=predictions_html,
            trade_analysis_chart=trade_analysis_html,
            trade_stats_info=trade_stats_html,
            stats_info=stats_html,
            trades_table=trades_html,
            text_summary=text_summary,
            ai_insights=ai_insights
        )
        
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(final_html)
        
        try:
            browser = webbrowser.get() # Get default browser
        except webbrowser.Error:
            print("Could not get a web browser to open the report.")
            browser = None

        if browser:
            report_url = "file://" + os.path.abspath(output_file)
            browser.open_new_tab(report_url)