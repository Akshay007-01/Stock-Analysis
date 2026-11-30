import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import date, timedelta


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="StockScope | Stock Analysis",
    page_icon="📈",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main-title {
        font-size: 36px;
        font-weight: 700;
        margin-bottom: 0;
    }

    .subtitle {
        font-size: 16px;
        color: #808080;
        margin-bottom: 25px;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 16px;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.2);
    }

    .section-title {
        font-size: 23px;
        font-weight: 600;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<p class="main-title">StockScope</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Interactive Stock Price Analysis and Trend Dashboard</p>',
    unsafe_allow_html=True
)

st.caption(
    "Analyze historical stock prices, returns, trading volume, "
    "moving averages, and volatility."
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Analysis Settings")

stock_options = {
    "Tata Consultancy Services (TCS)": "TCS.NS",
    "Reliance Industries": "RELIANCE.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ITC Limited": "ITC.NS"
}

selected_company = st.sidebar.selectbox(
    "Choose a stock",
    list(stock_options.keys())
)

stock_symbol = stock_options[selected_company]

today = date.today()
default_start = today - timedelta(days=365)

start_date = st.sidebar.date_input(
    "Start date",
    value=default_start,
    max_value=today
)

end_date = st.sidebar.date_input(
    "End date",
    value=today,
    max_value=today
)

st.sidebar.info(
    "Stock data is retrieved from Yahoo Finance. "
    "Data availability and delays may vary."
)


# --------------------------------------------------
# DATA DOWNLOAD
# --------------------------------------------------

@st.cache_data(ttl=900)
def download_stock_data(symbol, start, end):
    data = yf.download(
        symbol,
        start=str(start),
        end=str(end + timedelta(days=1)),
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        return pd.DataFrame()

    # Handle MultiIndex columns returned by yfinance
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.loc[:, ~data.columns.duplicated()]
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="first")]

    required_columns = [
        "Open", "High", "Low", "Close", "Volume"
    ]

    if not all(col in data.columns for col in required_columns):
        return pd.DataFrame()

    data = data[required_columns].copy()

    for col in required_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=required_columns)

    # Remove invalid or unavailable price records.
    data = data[
        (data["Close"] > 0) &
        (data["Volume"] > 0)
    ].copy()

    if data.empty:
        return pd.DataFrame()

    # Calculate technical indicators.
    data["Daily Return (%)"] = (
        data["Close"].pct_change() * 100
    )

    data["MA 20"] = data["Close"].rolling(
        window=20
    ).mean()

    data["MA 50"] = data["Close"].rolling(
        window=50
    ).mean()

    data["Daily Range"] = data["High"] - data["Low"]

    return data


# --------------------------------------------------
# VALIDATE DATES
# --------------------------------------------------

if start_date >= end_date:
    st.error("Please select a start date earlier than the end date.")
    st.stop()


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

with st.spinner("Fetching stock market data..."):
    try:
        stock_data = download_stock_data(
            stock_symbol,
            start_date,
            end_date
        )
    except Exception as error:
        st.error(
            "Unable to retrieve stock data. "
            "Please check your internet connection and try again."
        )
        st.caption(f"Technical details: {error}")
        st.stop()


if stock_data.empty:
    st.warning(
        "No stock data was returned for this selection. "
        "Try another stock or date range."
    )
    st.stop()


# --------------------------------------------------
# CALCULATE KEY METRICS
# --------------------------------------------------

first_close = stock_data["Close"].iloc[0]
latest_close = stock_data["Close"].iloc[-1]

highest_close = stock_data["Close"].max()
lowest_close = stock_data["Close"].min()

price_change = latest_close - first_close

percentage_change = (
    (latest_close / first_close) - 1
) * 100

daily_returns = stock_data["Daily Return (%)"].dropna()

average_daily_return = (
    daily_returns.mean() if not daily_returns.empty else 0
)

daily_volatility = (
    daily_returns.std() if len(daily_returns) > 1 else 0
)

annualized_volatility = daily_volatility * np.sqrt(252)

positive_days = int((daily_returns > 0).sum())
negative_days = int((daily_returns < 0).sum())

average_volume = stock_data["Volume"].mean()

latest_volume = stock_data["Volume"].iloc[-1]


# --------------------------------------------------
# KEY PERFORMANCE INDICATORS
# --------------------------------------------------

st.markdown("### Stock Overview")

st.caption(
    f"{selected_company} ({stock_symbol}) | "
    f"{stock_data.index.min().date()} to "
    f"{stock_data.index.max().date()}"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Latest Closing Price",
    f"₹{latest_close:,.2f}",
    f"{price_change:+,.2f} INR"
)

col2.metric(
    "Period Price Change",
    f"{percentage_change:+.2f}%"
)

col3.metric(
    "Highest Closing Price",
    f"₹{highest_close:,.2f}"
)

col4.metric(
    "Lowest Closing Price",
    f"₹{lowest_close:,.2f}"
)


# --------------------------------------------------
# STOCK PRICE CHART
# --------------------------------------------------

st.markdown(
    '<p class="section-title">Historical Price Analysis</p>',
    unsafe_allow_html=True
)

show_ma20 = st.checkbox(
    "Show 20-day moving average",
    value=True
)

show_ma50 = st.checkbox(
    "Show 50-day moving average",
    value=True
)

fig_price = go.Figure()

fig_price.add_trace(
    go.Scatter(
        x=stock_data.index,
        y=stock_data["Close"],
        mode="lines",
        name="Closing Price",
        line=dict(width=2)
    )
)

if show_ma20:
    fig_price.add_trace(
        go.Scatter(
            x=stock_data.index,
            y=stock_data["MA 20"],
            mode="lines",
            name="20-Day Moving Average",
            line=dict(width=1.5, dash="dot")
        )
    )

if show_ma50:
    fig_price.add_trace(
        go.Scatter(
            x=stock_data.index,
            y=stock_data["MA 50"],
            mode="lines",
            name="50-Day Moving Average",
            line=dict(width=1.5, dash="dash")
        )
    )

fig_price.update_layout(
    title="Stock Closing Price and Moving Averages",
    xaxis_title="Date",
    yaxis_title="Price (INR)",
    hovermode="x unified",
    template="plotly_white",
    height=500,
    legend=dict(orientation="h", yanchor="bottom", y=1.02)
)

st.plotly_chart(fig_price, use_container_width=True)


# --------------------------------------------------
# DAILY RETURNS
# --------------------------------------------------

st.markdown(
    '<p class="section-title">Daily Return Analysis</p>',
    unsafe_allow_html=True
)

return_col1, return_col2, return_col3 = st.columns(3)

return_col1.metric(
    "Average Daily Return",
    f"{average_daily_return:.3f}%"
)

return_col2.metric(
    "Positive-Return Days",
    f"{positive_days}"
)

return_col3.metric(
    "Negative-Return Days",
    f"{negative_days}"
)

fig_returns = go.Figure()

fig_returns.add_trace(
    go.Scatter(
        x=daily_returns.index,
        y=daily_returns,
        mode="lines",
        name="Daily Return",
        line=dict(width=1)
    )
)

fig_returns.add_hline(
    y=0,
    line_dash="dash",
    annotation_text="Zero Return"
)

fig_returns.update_layout(
    title="Daily Percentage Returns",
    xaxis_title="Date",
    yaxis_title="Return (%)",
    template="plotly_white",
    height=400
)

st.plotly_chart(fig_returns, use_container_width=True)


# --------------------------------------------------
# RETURN DISTRIBUTION
# --------------------------------------------------

fig_histogram = go.Figure()

fig_histogram.add_trace(
    go.Histogram(
        x=daily_returns,
        nbinsx=30,
        name="Daily Returns"
    )
)

fig_histogram.update_layout(
    title="Distribution of Daily Returns",
    xaxis_title="Daily Return (%)",
    yaxis_title="Number of Trading Days",
    template="plotly_white",
    height=400
)

st.plotly_chart(
    fig_histogram,
    use_container_width=True
)


# --------------------------------------------------
# TRADING VOLUME
# --------------------------------------------------

st.markdown(
    '<p class="section-title">Trading Volume Analysis</p>',
    unsafe_allow_html=True
)

volume_col1, volume_col2 = st.columns(2)

volume_col1.metric(
    "Average Daily Volume",
    f"{average_volume:,.0f}"
)

volume_col2.metric(
    "Latest Available Volume",
    f"{latest_volume:,.0f}"
)

fig_volume = go.Figure()

fig_volume.add_trace(
    go.Bar(
        x=stock_data.index,
        y=stock_data["Volume"],
        name="Trading Volume"
    )
)

fig_volume.update_layout(
    title="Daily Trading Volume",
    xaxis_title="Date",
    yaxis_title="Shares Traded",
    template="plotly_white",
    height=400
)

st.plotly_chart(
    fig_volume,
    use_container_width=True
)


# --------------------------------------------------
# RISK ANALYSIS
# --------------------------------------------------

st.markdown(
    '<p class="section-title">Risk and Return Summary</p>',
    unsafe_allow_html=True
)

risk_col1, risk_col2, risk_col3 = st.columns(3)

risk_col1.metric(
    "Daily Volatility",
    f"{daily_volatility:.2f}%"
)

risk_col2.metric(
    "Annualized Volatility",
    f"{annualized_volatility:.2f}%"
)

risk_col3.metric(
    "Average Daily Return",
    f"{average_daily_return:.3f}%"
)

st.caption(
    "Annualized volatility is estimated by multiplying the standard "
    "deviation of daily returns by the square root of 252 trading days."
)


# --------------------------------------------------
# BEST AND WORST DAYS
# --------------------------------------------------

st.markdown(
    '<p class="section-title">Best and Worst Trading Days</p>',
    unsafe_allow_html=True
)

if not daily_returns.empty:
    best_date = daily_returns.idxmax()
    worst_date = daily_returns.idxmin()

    best_return = daily_returns.max()
    worst_return = daily_returns.min()

    best_col, worst_col = st.columns(2)

    with best_col:
        st.success(
            f"Best day: {best_date.date()}\n\n"
            f"Daily return: {best_return:+.2f}%"
        )

    with worst_col:
        st.error(
            f"Worst day: {worst_date.date()}\n\n"
            f"Daily return: {worst_return:+.2f}%"
        )


# --------------------------------------------------
# MONTHLY AVERAGE CLOSING PRICE
# --------------------------------------------------

st.markdown(
    '<p class="section-title">Monthly Average Closing Price</p>',
    unsafe_allow_html=True
)

monthly_data = stock_data["Close"].resample("ME").mean().dropna()

fig_monthly = go.Figure()

fig_monthly.add_trace(
    go.Bar(
        x=monthly_data.index,
        y=monthly_data.values,
        name="Monthly Average"
    )
)

fig_monthly.update_layout(
    title="Monthly Average Closing Price",
    xaxis_title="Month",
    yaxis_title="Average Price (INR)",
    template="plotly_white",
    height=400
)

st.plotly_chart(
    fig_monthly,
    use_container_width=True
)


# --------------------------------------------------
# DATA TABLE
# --------------------------------------------------

st.markdown(
    '<p class="section-title">Historical Stock Data</p>',
    unsafe_allow_html=True
)

with st.expander("View stock data"):
    st.dataframe(
        stock_data.sort_index(ascending=False),
        use_container_width=True
    )


# --------------------------------------------------
# DOWNLOAD DATA
# --------------------------------------------------

csv_data = stock_data.to_csv().encode("utf-8")

st.download_button(
    label="Download Analysis Data as CSV",
    data=csv_data,
    file_name=f"{stock_symbol.replace('.', '_')}_analysis.csv",
    mime="text/csv"
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "StockScope | Built with Python, Streamlit, Pandas, "
    "NumPy, yfinance, and Plotly."
)

st.caption(
    "Educational project only. Historical results do not predict "
    "future performance and are not financial advice."
)
