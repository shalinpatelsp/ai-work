"""Streamlit application for fetching daily OHLCV stock data via yfinance."""

from datetime import date, timedelta
import io
import re
import zipfile

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf


APP_BRAND = "SP Trading Special"

st.set_page_config(
    page_title=f"{APP_BRAND} — Daily Stock Data Explorer",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_daily_data(symbol: str, from_date: date, to_date: date) -> pd.DataFrame:
    """Fetch daily OHLCV data for a symbol over an inclusive date range."""
    # yfinance treats `end` as exclusive, so add 1 day to include `to_date`.
    end_exclusive = to_date + timedelta(days=1)
    df = yf.download(
        tickers=symbol,
        start=from_date.strftime("%Y-%m-%d"),
        end=end_exclusive.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if df is None or df.empty:
        return pd.DataFrame()

    # Newer yfinance versions may return MultiIndex columns even for a single ticker.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns.name = None

    df = df.reset_index()
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        df = df.sort_values("Date", ascending=False).reset_index(drop=True)

    return df


def build_price_chart(df: pd.DataFrame, symbol: str) -> go.Figure:
    """Create a candlestick and volume chart sorted chronologically."""
    chart_df = df.sort_values("Date", ascending=True)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
    )

    fig.add_trace(
        go.Candlestick(
            x=chart_df["Date"],
            open=chart_df["Open"],
            high=chart_df["High"],
            low=chart_df["Low"],
            close=chart_df["Close"],
            name="OHLC",
        ),
        row=1,
        col=1,
    )

    if "Volume" in chart_df.columns:
        fig.add_trace(
            go.Bar(
                x=chart_df["Date"],
                y=chart_df["Volume"],
                name="Volume",
                marker_color="rgba(100, 149, 237, 0.55)",
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        title=f"{symbol} — Daily Timeframe",
        xaxis_rangeslider_visible=False,
        height=520,
        margin=dict(l=20, r=20, t=48, b=20),
        showlegend=False,
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return fig


def render_summary_metrics(df: pd.DataFrame) -> None:
    """Display key summary metrics for the fetched daily data."""
    chronological = df.sort_values("Date", ascending=True)
    first_close = float(chronological["Close"].iloc[0])
    latest_close = float(chronological["Close"].iloc[-1])
    period_high = float(chronological["High"].max())
    period_low = float(chronological["Low"].min())
    pct_change = ((latest_close - first_close) / first_close * 100.0) if first_close else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Latest Close", f"{latest_close:,.2f}", f"{pct_change:+.2f}%")
    col2.metric("Period High", f"{period_high:,.2f}")
    col3.metric("Period Low", f"{period_low:,.2f}")
    col4.metric("Trading Days", f"{len(chronological):,}")


def format_display_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Format date and numeric columns for clean table display and CSV export."""
    display_df = df.copy()
    if "Date" in display_df.columns:
        display_df["Date"] = pd.to_datetime(display_df["Date"]).dt.strftime("%Y-%m-%d")

    price_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close"] if c in display_df.columns]
    for col in price_cols:
        display_df[col] = display_df[col].round(2)

    if "Volume" in display_df.columns:
        display_df["Volume"] = display_df["Volume"].fillna(0).astype("int64")

    ordered_cols = [c for c in ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in display_df.columns]
    return display_df[ordered_cols]


def build_csv_bytes(display_df: pd.DataFrame) -> bytes:
    """Serialize formatted data to CSV bytes with the SP Trading header row."""
    csv_body = display_df.to_csv(index=False, lineterminator="\n")
    return f"{APP_BRAND}\n{csv_body}".encode("utf-8")


def extract_symbols_from_csv(uploaded_file) -> list[str]:
    """Read unique non-empty symbols from a CSV column named 'Symbol'."""
    raw_df = pd.read_csv(uploaded_file)
    col_lookup = {str(col).strip().lower(): col for col in raw_df.columns}
    if "symbol" not in col_lookup:
        raise ValueError("Uploaded CSV must contain a column named 'Symbol'.")

    symbol_col = col_lookup["symbol"]
    cleaned = [
        str(val).strip().upper()
        for val in raw_df[symbol_col].dropna().tolist()
        if str(val).strip()
    ]
    return list(dict.fromkeys(cleaned))


def normalize_ticker(symbol: str, append_ns: bool) -> str:
    """Optionally append '.NS' to a symbol without duplicating an existing suffix."""
    if append_ns and not symbol.upper().endswith(".NS"):
        return f"{symbol}.NS"
    return symbol


def make_csv_filename(raw_symbol: str, used_names: set[str]) -> str:
    """Generate a clean, collision-free lowercase CSV filename for a symbol."""
    base = raw_symbol.strip().lower()
    if base.endswith(".ns"):
        base = base[:-3]
    sanitized = re.sub(r"[^a-z0-9._-]+", "_", base).strip("._-") or "symbol"
    candidate = f"{sanitized}.csv"
    counter = 2
    while candidate in used_names:
        candidate = f"{sanitized}_{counter}.csv"
        counter += 1
    used_names.add(candidate)
    return candidate


def build_bulk_zip(
    symbols: list[str],
    append_ns: bool,
    from_date: date,
    to_date: date,
    progress_callback=None,
) -> tuple[bytes, list[dict[str, object]]]:
    """Fetch daily data for multiple symbols and package individual CSVs into a ZIP."""
    zip_buffer = io.BytesIO()
    used_names: set[str] = set()
    summary_rows: list[dict[str, object]] = []
    total = len(symbols)

    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, raw_symbol in enumerate(symbols, start=1):
            ticker = normalize_ticker(raw_symbol, append_ns)
            if progress_callback is not None:
                progress_callback(idx, total, ticker)

            try:
                df = fetch_daily_data(ticker, from_date, to_date)
                if df.empty:
                    summary_rows.append(
                        {
                            "Input Symbol": raw_symbol,
                            "Ticker Used": ticker,
                            "Rows": 0,
                            "CSV File": "-",
                            "Status": "No data found",
                        }
                    )
                    continue

                display_df = format_display_dataframe(df)
                csv_filename = make_csv_filename(raw_symbol, used_names)
                zf.writestr(csv_filename, build_csv_bytes(display_df))
                summary_rows.append(
                    {
                        "Input Symbol": raw_symbol,
                        "Ticker Used": ticker,
                        "Rows": len(display_df),
                        "CSV File": csv_filename,
                        "Status": "Downloaded",
                    }
                )
            except Exception as exc:
                summary_rows.append(
                    {
                        "Input Symbol": raw_symbol,
                        "Ticker Used": ticker,
                        "Rows": 0,
                        "CSV File": "-",
                        "Status": f"Error: {exc}",
                    }
                )

    zip_buffer.seek(0)
    return zip_buffer.getvalue(), summary_rows


def render_bulk_csv_tab(today: date, default_from: date) -> None:
    """Render the bulk CSV upload and ZIP download workflow."""
    st.subheader("Bulk Historical Data (CSV Upload)")
    st.write(
        "Upload a `.csv` file containing a `Symbol` column to download each symbol's "
        "daily historical data as separate CSV files in one `.zip` archive."
    )

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"], key="bulk_csv_uploader")
    append_ns = st.checkbox("Add `.NS` to the end of symbols (NSE)", value=False, key="append_ns_checkbox")

    col_from, col_to = st.columns(2)
    from_date = col_from.date_input("From Date", value=default_from, max_value=today, key="bulk_from_date")
    to_date = col_to.date_input("To Date", value=today, max_value=today, key="bulk_to_date")

    if uploaded_file is not None:
        try:
            preview_symbols = extract_symbols_from_csv(uploaded_file)
            uploaded_file.seek(0)
        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")
            return

        if not preview_symbols:
            st.warning("The `Symbol` column has no valid symbols.")
            return

        resolved = [normalize_ticker(sym, append_ns) for sym in preview_symbols]
        st.info(
            f"Found **{len(preview_symbols)}** symbol(s): "
            + ", ".join(f"`{sym}`" for sym in resolved[:10])
            + (" ..." if len(resolved) > 10 else "")
        )

        if from_date > to_date:
            st.error("`From Date` cannot be later than `To Date`.")
            return

        if st.button("Fetch Bulk Daily Data", type="primary", width="stretch", key="bulk_fetch_btn"):
            progress_bar = st.progress(0.0)
            status_text = st.empty()

            def on_progress(idx: int, total: int, ticker: str) -> None:
                progress_bar.progress(idx / total)
                status_text.text(f"Fetching {ticker} ({idx}/{total})...")

            zip_bytes, summary_rows = build_bulk_zip(
                symbols=preview_symbols,
                append_ns=append_ns,
                from_date=from_date,
                to_date=to_date,
                progress_callback=on_progress,
            )
            status_text.empty()
            progress_bar.empty()

            st.session_state["bulk_result"] = {
                "zip_bytes": zip_bytes,
                "zip_filename": f"sp_trading_daily_data_{from_date}_{to_date}.zip",
                "summary_rows": summary_rows,
            }

    bulk_result = st.session_state.get("bulk_result")
    if bulk_result:
        summary_df = pd.DataFrame(bulk_result["summary_rows"])
        downloaded_count = int((summary_df["Status"] == "Downloaded").sum()) if not summary_df.empty else 0

        st.dataframe(summary_df, width="stretch", hide_index=True)

        if downloaded_count > 0:
            st.download_button(
                label=f"Download ZIP ({downloaded_count} CSV file{'s' if downloaded_count != 1 else ''})",
                data=bulk_result["zip_bytes"],
                file_name=bulk_result["zip_filename"],
                mime="application/zip",
                type="primary",
                width="stretch",
                key="bulk_zip_download",
            )
        else:
            st.warning("No symbol data was fetched, so no ZIP archive is available to download.")


def render_single_symbol_tab(today: date, default_from: date) -> None:
    """Render the single-symbol daily data lookup, table, and chart."""
    with st.form("daily_data_form"):
        col_sym, col_from, col_to = st.columns([2, 1, 1])
        symbol_input = col_sym.text_input(
            "Scrip Symbol",
            value="RELIANCE.NS",
            placeholder="e.g. RELIANCE.NS or AAPL",
        )
        from_date = col_from.date_input("From Date", value=default_from, max_value=today, key="single_from_date")
        to_date = col_to.date_input("To Date", value=today, max_value=today, key="single_to_date")
        submitted = st.form_submit_button("Get Daily Data", type="primary", width="stretch")

    symbol = symbol_input.strip().upper()
    if not symbol:
        st.warning("Please enter a valid Scrip Symbol.")
        return

    if from_date > to_date:
        st.error("`From Date` cannot be later than `To Date`.")
        return

    if submitted or "loaded_once" not in st.session_state:
        st.session_state["loaded_once"] = True

    with st.spinner(f"Fetching daily data for {symbol}..."):
        try:
            df = fetch_daily_data(symbol, from_date, to_date)
        except Exception as exc:
            st.error(f"Failed to fetch data for `{symbol}`: {exc}")
            return

    if df.empty:
        st.warning(
            f"No daily data found for `{symbol}` between `{from_date}` and `{to_date}`. "
            "Check the ticker symbol (e.g. add `.NS` for NSE or `.BO` for BSE) or try a wider date range."
        )
        return

    render_summary_metrics(df)

    display_df = format_display_dataframe(df)
    csv_bytes = build_csv_bytes(display_df)

    st.subheader(f"Daily Timeframe Data — {symbol}")
    st.download_button(
        label="Download CSV",
        data=csv_bytes,
        file_name=f"{symbol}_daily_{from_date}_{to_date}.csv",
        mime="text/csv",
    )
    st.dataframe(display_df, width="stretch", hide_index=True)

    st.subheader("Price & Volume Chart")
    fig = build_price_chart(df, symbol)
    st.plotly_chart(fig, width="stretch")


def main() -> None:
    st.title(f"📈 {APP_BRAND}")
    st.caption(
        "Daily Timeframe Stock Data Explorer powered by `yfinance`. "
        "Examples: `RELIANCE.NS`, `HDFCBANK.NS`, `TCS.NS`, `AAPL`, `MSFT`, `^NSEI`."
    )

    today = date.today()
    default_from = today - timedelta(days=90)

    bulk_tab, single_tab = st.tabs(["📂 Bulk CSV Upload", "🔍 Single Symbol"])
    with bulk_tab:
        render_bulk_csv_tab(today, default_from)
    with single_tab:
        render_single_symbol_tab(today, default_from)


if __name__ == "__main__":
    main()
