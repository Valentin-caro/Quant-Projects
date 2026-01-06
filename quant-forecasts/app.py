

import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


st.set_page_config(page_title="Stock Forecast: GBM vs LSTM", layout="wide")

WINDOW  = 30
HORIZON = 10
N_PATHS = 200
ALPHA   = 0.05


#using Yahoo Finance to fetch some data

def get_adj_close(ticker: str, period: str = "2y") -> pd.Series:

    try:
        df = yf.download(
            ticker, period=period, auto_adjust=False,
            progress=False, group_by="ticker"
        )

        if "Adj Close" in df.columns:
            s = df["Adj Close"].dropna()
            if len(s) > 0:
                return s

        if isinstance(df.columns, pd.MultiIndex):
            key = (ticker, "Adj Close")
            if key in df.columns:
                s = df[key].dropna()
                if len(s) > 0:
                    return s
    except Exception:
        pass


    df2 = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if "Close" in df2.columns:
        return df2["Close"].dropna()

    return pd.Series(dtype=float)

# Black Scholes GBM using Monte Carlo
def gbm_rolling(series: pd.Series,
                window: int = WINDOW,
                horizon: int = HORIZON,
                n_paths: int = N_PATHS,
                alpha: float = ALPHA) -> pd.DataFrame | None:
    rows = []
    if len(series) < window + horizon + 3:
        return None

    for end in range(window, len(series) - horizon):
        hist = series.iloc[end - window:end].dropna()
        if len(hist) < window:
            continue

        S0 = hist.iloc[-1]
        logret = np.log(hist / hist.shift(1)).dropna()
        if len(logret) < 2:
            continue

        mu    = float(logret.mean())
        sigma = float(logret.std())
        if not np.isfinite(mu) or not np.isfinite(sigma) or sigma <= 0:
            continue

        # Monte Carlo
        Z = np.random.normal(mu, sigma, size=(horizon, n_paths))
        steps_cum = Z.cumsum(axis=0)
        terminal  = S0 * np.exp(steps_cum[-1])

        rows.append({
            "target": series.index[end + horizon],
            "gbm_low":   np.quantile(terminal, alpha),
            "gbm_med":   np.quantile(terminal, 0.5),
            "gbm_high":  np.quantile(terminal, 1 - alpha),
        })

    if not rows:
        return None
    return pd.DataFrame(rows).set_index("target")


# LSTM method (small and fast)
def lstm_forecast(series: pd.Series,
                  window: int = WINDOW,
                  horizon: int = HORIZON) -> pd.DataFrame | None:

    s = series.astype(float)
    if len(s) < window + horizon + 40:
        return None


    logp = np.log(s.values.reshape(-1, 1))
    X, y, S_t, dates = [], [], [], []
    for i in range(window, len(s) - horizon):
        X.append(logp[i - window:i, :])
        y.append(np.log(s.iloc[i + horizon] / s.iloc[i]))
        S_t.append(s.iloc[i])
        dates.append(s.index[i + horizon])

    X = np.array(X)
    y = np.array(y).reshape(-1, 1)
    S_t = np.array(S_t).reshape(-1, 1)
    dates = pd.Index(dates)


    n = len(dates)
    n_val = int(0.15 * n)
    n_test = int(0.15 * n)
    n_tr = n - n_val - n_test
    if n_tr < 50:
        return None

    Xtr, Xva, Xte = X[:n_tr], X[n_tr:n_tr + n_val], X[n_tr + n_val:]
    ytr, yva, yte = y[:n_tr], y[n_tr:n_tr + n_val], y[n_tr + n_val:]
    S_te = S_t[n_tr + n_val:]
    d_te = dates[n_tr + n_val:]


    xs = StandardScaler()
    ys = StandardScaler()

    Xtr2 = xs.fit_transform(Xtr.reshape(-1, 1)).reshape(Xtr.shape)
    Xva2 = xs.transform(Xva.reshape(-1, 1)).reshape(Xva.shape)
    Xte2 = xs.transform(Xte.reshape(-1, 1)).reshape(Xte.shape)
    ytr2 = ys.fit_transform(ytr)
    yva2 = ys.transform(yva)


    model = Sequential([
        LSTM(32, return_sequences=True, input_shape=(window, 1)),
        LSTM(16),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=0)
    model.fit(Xtr2, ytr2, validation_data=(Xva2, yva2),
              epochs=12, batch_size=64, verbose=0, callbacks=[es])


    yhat_s = model.predict(Xte2, verbose=0).reshape(-1, 1)
    yhat = ys.inverse_transform(yhat_s).reshape(-1)
    S_pred = (np.exp(yhat) * S_te.reshape(-1))

    return pd.DataFrame({"lstm": S_pred}, index=d_te)



def rmse(a, b) -> float:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    return float(np.sqrt(mean_squared_error(a, b)))


st.title("📈 Stock Forecasts — GBM vs LSTM (fast)")
st.caption("Prices in USD. Data from Yahoo Finance (adjusted).")


qs = st.query_params
raw_q = qs.get("tickers", qs.get("t", ""))
autorun = qs.get("autorun", "0") in ("1", "true", "True")

def parse_tickers(s: str):
    if not s: return []
    s = s.replace("|", ",").replace(";", ",").upper()
    parts = [p.strip() for p in s.split(",")]

    clean = []
    for p in parts:
        if p and p.isalnum() and 1 <= len(p) <= 10:
            if p not in clean:
                clean.append(p)
        if len(clean) == 5: break
    return clean

prefill = ",".join(parse_tickers(raw_q))

tickers_input = st.text_input(
    "Enter up to 5 tickers (comma-separated):",
    value=(prefill if prefill else "AAPL, MSFT, NVDA, GOOGL, AMZN")
)


should_run = st.button("Run forecasts") or (autorun and prefill)


if should_run:
    tickers = parse_tickers(tickers_input)
    results = []

    for ticker in tickers:
        st.subheader(f"📊 {ticker}")


        series = get_adj_close(ticker, period="2y")
        if series.empty:
            st.warning(f"Could not download data for {ticker}.")
            continue


        gbm_df  = gbm_rolling(series)
        lstm_df = lstm_forecast(series)

        if gbm_df is None:
            st.warning(f"Not enough data to compute GBM for {ticker}.")
            continue
        if lstm_df is None:
            st.warning(f"Not enough data to train LSTM for {ticker}.")
            continue


        combo = pd.concat([gbm_df["gbm_med"], lstm_df["lstm"], series], axis=1, join="inner")
        combo.columns = ["GBM", "LSTM", "Real"]
        combo.dropna(inplace=True)
        if combo.empty:
            st.warning(f"No overlapping forecast region for {ticker}.")
            continue

        rmse_gbm  = rmse(combo["Real"], combo["GBM"])
        rmse_lstm = rmse(combo["Real"], combo["LSTM"])
        results.append([ticker, rmse_gbm, rmse_lstm, "LSTM" if rmse_lstm < rmse_gbm else "GBM"])

       #Plot
        fig, ax = plt.subplots(figsize=(8,4))
        ax.plot(combo.index, combo["Real"], label="Real", linewidth=1.2)
        ax.plot(combo.index, combo["GBM"],  label="GBM median", linewidth=1.0)
        ax.plot(combo.index, combo["LSTM"], label="LSTM", linewidth=1.0)
        ax.set_title(f"{ticker} — {HORIZON}-day ahead forecasts")
        ax.set_ylabel("Price (USD)")
        ax.grid(alpha=0.3); ax.legend()
        st.pyplot(fig)

        st.write(f"**GBM RMSE**: {rmse_gbm:.3f}   |   **LSTM RMSE**: {rmse_lstm:.3f}")

    if results:
        # Tableau RMSE standard
        st.subheader("RMSE comparison (absolute, in USD)")
        out = pd.DataFrame(results, columns=["Ticker", "GBM_RMSE", "LSTM_RMSE", "Better"]).set_index("Ticker")
        st.dataframe(out.round(3))

        # Tableau RMSE normalisé
        st.subheader("Normalized RMSE comparison")

        normalized = []
        for ticker, rmse_gbm, rmse_lstm, better in results:
            series = get_adj_close(ticker, period="2y").dropna()

            mean_price = series.mean()
            if mean_price > 0:
                norm_gbm  = rmse_gbm  / mean_price
                norm_lstm = rmse_lstm / mean_price
            else:
                norm_gbm = np.nan
                norm_lstm = np.nan

            better_norm = "LSTM" if norm_lstm < norm_gbm else "GBM"
            normalized.append([ticker, norm_gbm, norm_lstm, better_norm])

    out_norm = pd.DataFrame(normalized, columns=["Ticker", "GBM_NRMSE", "LSTM_NRMSE", "Better"]).set_index("Ticker")
    st.dataframe(out_norm.round(4))
