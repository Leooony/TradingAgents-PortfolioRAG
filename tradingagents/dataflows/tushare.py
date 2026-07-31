import os
from datetime import datetime
from typing import Annotated

import pandas as pd
import tushare as ts
from dateutil.relativedelta import relativedelta

from .errors import VendorRateLimitError
from .stockstats_utils import (
    StockstatsUtils,
    _assert_ohlcv_not_stale,
    filter_financials_by_date,
)
from .symbol_utils import NoMarketDataError


def _get_pro_api():
    """Initialize Tushare Pro API with token from environment."""
    token = os.getenv("TUSHARE_TOKEN")
    if not token:
        raise ValueError(
            "TUSHARE_TOKEN environment variable is not set. "
            "Please set it with your Tushare Pro API token."
        )
    return ts.pro_api(token)


def _convert_ts_code(symbol: str) -> str:
    """Convert symbol to Tushare format (e.g., 000001.SZ, 600519.SH).

    Tushare uses format like '000001.SZ' or '600519.SH' for A-shares.
    """
    # If already in Tushare format, return as-is
    if '.' in symbol and symbol.endswith(('.SH', '.SZ', '.BJ')):
        return symbol.upper()

    symbol_upper = symbol.upper().strip()

    # If symbol already has a suffix, normalize it
    if '.' not in symbol_upper:
        if len(symbol_upper) == 6:
            if symbol_upper.startswith('6'):
                return f"{symbol_upper}.SH"
            else:
                return f"{symbol_upper}.SZ"
        # For non-6-digit symbols (like index codes), assume SH
        return f"{symbol_upper}.SH"

    return symbol_upper


def get_Tushare_data_online(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
):
    """Get A-share stock price data (OHLCV) from Tushare.

    Args:
        symbol: A-share ticker symbol (e.g., '000001', '600519' or '000001.SZ', '600519.SH')
        start_date: Start date in yyyy-mm-dd format
        end_date: End date in yyyy-mm-dd format

    Returns:
        str: CSV formatted string with stock price data
    """
    datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    # Convert to Tushare format
    ts_code = _convert_ts_code(symbol)

    # Tushare API format: YYYYMMDD (no dashes)
    start_str = start_date.replace('-', '')
    end_str = end_date.replace('-', '')

    pro = _get_pro_api()

    try:
        # Get daily data
        df = pro.daily(ts_code=ts_code, start_date=start_str, end_date=end_str)
    except Exception as e:
        if "积分" in str(e) or "quota" in str(e).lower():
            raise VendorRateLimitError(
                symbol, ts_code, f"Tushare API rate limit or quota exceeded: {e}"
            )
        raise NoMarketDataError(
            symbol, ts_code, f"Failed to fetch data: {e}"
        )

    if df is None or df.empty:
        raise NoMarketDataError(
            symbol, ts_code, f"no rows between {start_date} and {end_date}"
        )

    # Tushare returns data in reverse order (latest first), reverse it
    df = df.iloc[::-1].reset_index(drop=True)

    # Rename columns to match expected format
    column_mapping = {
        'ts_code': 'Code',
        'trade_date': 'Date',
        'open': 'Open',
        'high': 'High',
        'low': 'Low',
        'close': 'Close',
        'vol': 'Volume',
        'amount': 'Amount',
    }
    df = df.rename(columns=column_mapping)

    # Ensure Date is in proper format
    df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')

    # Reorder columns for CSV output
    csv_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Amount']
    for col in csv_columns:
        if col not in df.columns:
            df[col] = None

    data = df[csv_columns]

    # Round numerical values
    for col in ['Open', 'High', 'Low', 'Close']:
        if col in data.columns:
            data[col] = data[col].round(2)

    # Reject stale data
    _assert_ohlcv_not_stale(data, end_date, symbol, ts_code)

    # Convert to CSV
    csv_string = data.to_csv(index=False)

    label = ts_code if ts_code == symbol.upper() else f"{ts_code} (from {symbol})"
    header = f"# Stock data for {label} from {start_date} to {end_date}\n"
    header += f"# Total records: {len(data)}\n"
    header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

    return header + csv_string


def get_stock_stats_indicators_window(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to get the analysis and report of"],
    curr_date: Annotated[
        str, "The current trading date you are trading on, YYYY-mm-dd"
    ],
    look_back_days: Annotated[int, "how many days to look back"],
) -> str:
    """Get technical indicators from Tushare (uses stockstats for calculation)."""
    best_ind_params = {
        "close_50_sma": (
            "50 SMA: A medium-term trend indicator. "
            "Usage: Identify trend direction and serve as dynamic support/resistance. "
            "Tips: It lags price; combine with faster indicators for timely signals."
        ),
        "close_200_sma": (
            "200 SMA: A long-term trend benchmark. "
            "Usage: Confirm overall market trend and identify golden/death cross setups. "
            "Tips: It reacts slowly; best for strategic trend confirmation rather than frequent trading entries."
        ),
        "close_10_ema": (
            "10 EMA: A responsive short-term average. "
            "Usage: Capture quick shifts in momentum and potential entry points. "
            "Tips: Prone to noise in choppy markets; use alongside longer averages for filtering false signals."
        ),
        "macd": (
            "MACD: Computes momentum via differences of EMAs. "
            "Usage: Look for crossovers and divergence as signals of trend changes. "
            "Tips: Confirm with other indicators in low-volatility or sideways markets."
        ),
        "macds": (
            "MACD Signal: An EMA smoothing of the MACD line. "
            "Usage: Use crossovers with the MACD line to trigger trades. "
            "Tips: Should be part of a broader strategy to avoid false positives."
        ),
        "macdh": (
            "MACD Histogram: Shows the gap between the MACD line and its signal. "
            "Usage: Visualize momentum strength and spot divergence early. "
            "Tips: Can be volatile; complement with additional filters in fast-moving markets."
        ),
        "rsi": (
            "RSI: Measures momentum to flag overbought/oversold conditions. "
            "Usage: Apply 70/30 thresholds and watch for divergence to signal reversals. "
            "Tips: In strong trends, RSI may remain extreme; always cross-check with trend analysis."
        ),
        "boll": (
            "Bollinger Middle: A 20 SMA serving as a basis for Bollinger Bands. "
            "Usage: Acts as a dynamic benchmark for price movement. "
            "Tips: Combine with the upper and lower bands to effectively spot breakouts or reversals."
        ),
        "boll_ub": (
            "Bollinger Upper Band: Typically 2 standard deviations above the middle line. "
            "Usage: Signals potential overbought conditions and breakout zones. "
            "Tips: Confirm signals with other tools; prices may ride the band in strong trends."
        ),
        "boll_lb": (
            "Bollinger Lower Band: Typically 2 standard deviations below the middle line. "
            "Usage: Indicates potential oversold conditions and potential reversal points. "
            "Tips: Use additional analysis to avoid false reversal signals."
        ),
        "atr": (
            "ATR: Averages true range to measure volatility. "
            "Usage: Set stop-loss levels and adjust position sizes based on current market volatility. "
            "Tips: It's a reactive measure, so use it as part of a broader risk management strategy."
        ),
        "vwma": (
            "VWMA: A moving average weighted by volume. "
            "Usage: Confirm trends by integrating price action with volume data. "
            "Tips: Watch for skewed results from volume spikes; use in combination with other volume analyses."
        ),
        "mfi": (
            "MFI: The Money Flow Index is a momentum indicator that uses both price and volume to measure buying and selling pressure. "
            "Usage: Identify overbought (>80) or oversold (<20) conditions and confirm the strength of trends or reversals. "
            "Tips: Use alongside RSI or MACD to confirm signals; divergence between price and MFI can indicate potential reversals."
        ),
    }

    if indicator not in best_ind_params:
        raise ValueError(
            f"Indicator {indicator} is not supported. Please choose from: {list(best_ind_params.keys())}"
        )

    end_date = curr_date
    curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    before = curr_date_dt - relativedelta(days=look_back_days)

    try:
        indicator_data = _get_tushare_stock_stats_bulk(symbol, indicator, curr_date)

        current_dt = curr_date_dt
        date_values = []

        while current_dt >= before:
            date_str = current_dt.strftime('%Y-%m-%d')

            if date_str in indicator_data:
                indicator_value = indicator_data[date_str]
            else:
                indicator_value = "N/A: Not a trading day (weekend or holiday)"

            date_values.append((date_str, indicator_value))
            current_dt = current_dt - relativedelta(days=1)

        ind_string = ""
        for date_str, value in date_values:
            ind_string += f"{date_str}: {value}\n"

    except NoMarketDataError:
        raise
    except Exception as e:
        print(f"Error getting bulk stockstats data: {e}")
        ind_string = ""
        curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
        while curr_date_dt >= before:
            indicator_value = get_stockstats_indicator(
                symbol, indicator, curr_date_dt.strftime("%Y-%m-%d")
            )
            ind_string += f"{curr_date_dt.strftime('%Y-%m-%d')}: {indicator_value}\n"
            curr_date_dt = curr_date_dt - relativedelta(days=1)

    result_str = (
        f"## {indicator} values from {before.strftime('%Y-%m-%d')} to {end_date}:\n\n"
        + ind_string
        + "\n\n"
        + best_ind_params.get(indicator, "No description available.")
    )

    return result_str


def _get_tushare_stock_stats_bulk(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to calculate"],
    curr_date: Annotated[str, "current date for reference"]
) -> dict:
    """Bulk calculation of stock stats indicators using Tushare data."""
    from stockstats import wrap

    data = _load_tushare_ohlcv(symbol, curr_date)
    if data is None or data.empty:
        raise NoMarketDataError(symbol, _convert_ts_code(symbol), "no data available")

    df = wrap(data)
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    df[indicator]

    result_dict = {}
    for _, row in df.iterrows():
        date_str = row["Date"]
        indicator_value = row[indicator]

        if pd.isna(indicator_value):
            result_dict[date_str] = "N/A"
        else:
            result_dict[date_str] = str(indicator_value)

    return result_dict


def _load_tushare_ohlcv(symbol: str, curr_date: str) -> pd.DataFrame:
    """Load OHLCV data from Tushare for stockstats calculation."""
    ts_code = _convert_ts_code(symbol)

    curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    start_date = (curr_date_dt - relativedelta(days=200)).strftime("%Y-%m-%d")

    pro = _get_pro_api()

    start_str = start_date.replace('-', '')
    end_str = curr_date.replace('-', '')

    df = pro.daily(ts_code=ts_code, start_date=start_str, end_date=end_str)

    if df is None or df.empty:
        return pd.DataFrame()

    df = df.iloc[::-1].reset_index(drop=True)

    df = df.rename(columns={
        'trade_date': 'Date',
        'open': 'Open',
        'high': 'High',
        'low': 'Low',
        'close': 'Close',
        'vol': 'Volume',
    })

    df['Date'] = pd.to_datetime(df['Date'])
    df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]

    return df


def get_stockstats_indicator(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to get the analysis and report of"],
    curr_date: Annotated[
        str, "The current trading date you are trading on, YYYY-mm-dd"
    ],
) -> str:
    """Get a single technical indicator value for a specific date."""
    curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    curr_date = curr_date_dt.strftime("%Y-%m-%d")

    try:
        data = _load_tushare_ohlcv(symbol, curr_date)
        if data is None or data.empty:
            raise NoMarketDataError(symbol, _convert_ts_code(symbol), "no data available")

        indicator_value = StockstatsUtils.get_stock_stats_from_df(
            data, indicator, curr_date
        )
    except NoMarketDataError:
        raise
    except Exception as e:
        print(
            f"Error getting stockstats indicator data for indicator {indicator} on {curr_date}: {e}"
        )
        return ""

    return str(indicator_value)


def get_fundamentals(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "current date (not used for tushare)"] = None
):
    """Get company fundamentals overview from Tushare."""
    ts_code = _convert_ts_code(ticker)
    pro = _get_pro_api()

    try:
        df_basic = pro.stock_basic(ts_code=ts_code, fields='ts_code,name,industry,market,list_date')

        if df_basic is None or df_basic.empty:
            raise NoMarketDataError(ticker, ts_code, "no fundamentals returned")

        basic_info = df_basic.iloc[0]

        try:
            df_income = pro.income(ts_code=ts_code, start_date='20230101', fields='total_revenue,net_profit,eps')
            df_balance = pro.balancesheet(ts_code=ts_code, start_date='20230101', fields='totalAssets,totalLiabilities,equity')
            df_cash = pro.cashflow(ts_code=ts_code, start_date='20230101', fields='free_cashflow,operate_cash_flow')
        except Exception as e:
            print(f"Error fetching financial data: {e}")
            df_income = pd.DataFrame()
            df_balance = pd.DataFrame()
            df_cash = pd.DataFrame()

        lines = []

        if pd.notna(basic_info.get('name')):
            lines.append(f"Name: {basic_info['name']}")
        if pd.notna(basic_info.get('industry')):
            lines.append(f"Industry: {basic_info['industry']}")
        if pd.notna(basic_info.get('market')):
            lines.append(f"Market: {basic_info['market']}")
        if pd.notna(basic_info.get('list_date')):
            lines.append(f"List Date: {basic_info['list_date']}")

        if not df_income.empty:
            latest_income = df_income.iloc[0]
            if 'total_revenue' in latest_income.index and pd.notna(latest_income.get('total_revenue')):
                lines.append(f"Total Revenue: {latest_income['total_revenue']}")
            if 'net_profit' in latest_income.index and pd.notna(latest_income.get('net_profit')):
                lines.append(f"Net Profit: {latest_income['net_profit']}")
            if 'eps' in latest_income.index and pd.notna(latest_income.get('eps')):
                lines.append(f"EPS: {latest_income['eps']}")

        if not df_balance.empty:
            latest_balance = df_balance.iloc[0]
            if 'totalAssets' in latest_balance.index and pd.notna(latest_balance.get('totalAssets')):
                lines.append(f"Total Assets: {latest_balance['totalAssets']}")
            if 'totalLiabilities' in latest_balance.index and pd.notna(latest_balance.get('totalLiabilities')):
                lines.append(f"Total Liabilities: {latest_balance['totalLiabilities']}")
            if 'equity' in latest_balance.index and pd.notna(latest_balance.get('equity')):
                lines.append(f"Equity: {latest_balance['equity']}")

        if not df_cash.empty:
            latest_cash = df_cash.iloc[0]
            if 'free_cashflow' in latest_cash.index and pd.notna(latest_cash.get('free_cashflow')):
                lines.append(f"Free Cash Flow: {latest_cash['free_cashflow']}")
            if 'operate_cash_flow' in latest_cash.index and pd.notna(latest_cash.get('operate_cash_flow')):
                lines.append(f"Operating Cash Flow: {latest_cash['operate_cash_flow']}")

        if not lines:
            raise NoMarketDataError(ticker, ts_code, "no fundamental fields returned")

        header = f"# Company Fundamentals for {ts_code}\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        return header + "\n".join(lines)

    except NoMarketDataError:
        raise
    except Exception as e:
        return f"Error retrieving fundamentals for {ticker}: {str(e)}"


def get_balance_sheet(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date in YYYY-MM-DD format"] = None
):
    """Get balance sheet data from Tushare."""
    ts_code = _convert_ts_code(ticker)
    pro = _get_pro_api()

    try:
        if freq.lower() == "quarterly":
            end_date_str = curr_date.replace('-', '') if curr_date else None
            data = pro.balancesheet(ts_code=ts_code, start_date='20230101', end_date=end_date_str)
        else:
            data = pro.balancesheet(ts_code=ts_code, start_date='20190101')

        data = filter_financials_by_date(data, curr_date)

        if data is None or data.empty:
            raise NoMarketDataError(ticker, ts_code, "no balance sheet data")

        header = f"# Balance Sheet data for {ts_code} ({freq})\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        return header + data.to_csv(index=False)

    except NoMarketDataError:
        raise
    except Exception as e:
        return f"Error retrieving balance sheet for {ticker}: {str(e)}"


def get_cashflow(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date in YYYY-MM-DD format"] = None
):
    """Get cash flow data from Tushare."""
    ts_code = _convert_ts_code(ticker)
    pro = _get_pro_api()

    try:
        if freq.lower() == "quarterly":
            end_date_str = curr_date.replace('-', '') if curr_date else None
            data = pro.cashflow(ts_code=ts_code, start_date='20230101', end_date=end_date_str)
        else:
            data = pro.cashflow(ts_code=ts_code, start_date='20190101')

        data = filter_financials_by_date(data, curr_date)

        if data is None or data.empty:
            raise NoMarketDataError(ticker, ts_code, "no cash flow data")

        header = f"# Cash Flow data for {ts_code} ({freq})\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        return header + data.to_csv(index=False)

    except NoMarketDataError:
        raise
    except Exception as e:
        return f"Error retrieving cash flow for {ticker}: {str(e)}"


def get_income_statement(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "current date in YYYY-MM-DD format"] = None
):
    """Get income statement data from Tushare."""
    ts_code = _convert_ts_code(ticker)
    pro = _get_pro_api()

    try:
        if freq.lower() == "quarterly":
            end_date_str = curr_date.replace('-', '') if curr_date else None
            data = pro.income(ts_code=ts_code, start_date='20230101', end_date=end_date_str)
        else:
            data = pro.income(ts_code=ts_code, start_date='20190101')

        data = filter_financials_by_date(data, curr_date)

        if data is None or data.empty:
            raise NoMarketDataError(ticker, ts_code, "no income statement data")

        header = f"# Income Statement data for {ts_code} ({freq})\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        return header + data.to_csv(index=False)

    except NoMarketDataError:
        raise
    except Exception as e:
        return f"Error retrieving income statement for {ticker}: {str(e)}"


def get_insider_transactions(
    ticker: Annotated[str, "ticker symbol of the company"]
):
    """Get insider transactions data from Tushare.

    Note: A-share market has different disclosure rules for insider trading
    compared to US markets. Tushare provides shareholder data but not
    typical 'insider transactions' in the US sense.
    """
    ts_code = _convert_ts_code(ticker)
    pro = _get_pro_api()

    try:
        data = pro.top10_float_holders(ts_code=ts_code, end_date='20240630')

        if data is None or data.empty:
            return f"No insider/Top 10 shareholders data available for '{ts_code}'"

        header = f"# Top 10 Float Holders data for {ts_code}\n"
        header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        return header + data.to_csv(index=False)

    except Exception as e:
        return f"Error retrieving insider transactions for {ticker}: {str(e)}"


def get_news_tushare(
    symbol: Annotated[str, "ticker symbol"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Get news data for a specific stock from Tushare.

    Note: Tushare's news coverage is limited. For A-share news analysis,
    consider using akshare or other Chinese financial news sources.
    """
    pro = _get_pro_api()

    try:
        return (
            f"News data from Tushare for '{symbol}' is limited. "
            f"Tushare primarily provides market data rather than financial news. "
            f"Consider using other news sources for comprehensive news analysis."
        )
    except Exception as e:
        return f"Error retrieving news for {symbol}: {str(e)}"


def get_global_news_tushare(
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Get global news from Tushare (limited coverage)."""
    return (
        f"Tushare does not provide comprehensive global news coverage. "
        f"For global/macro news analysis, consider using Alpha Vantage news "
        f"or dedicated news APIs."
    )
