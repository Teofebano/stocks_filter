# Save as hl_backtest.py and run in a Python environment (pip install yfinance pandas numpy matplotlib)
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

TICKERS = ["BBCA.JK","BBRI.JK","BMRI.JK","TLKM.JK","ASII.JK"]
START = "2018-01-01"
END = "2025-12-08"

# Strategy parameters (tweakable)
SMA_LEN = 20
STRUCTURE_LOOKBACK = 20
PULLBACK_FIB = 0.5
STOP_ATR_MULT = 1.5
MAX_HOLD = 40  # days
RISK_PER_TRADE = 0.01  # fraction of equity

def download(ticker):
    df = yf.download(ticker, start=START, end=END, progress=False)
    df.dropna(inplace=True)
    return df

def compute_atr(df, n=14):
    df['H-L'] = df['High'] - df['Low']
    df['H-PC'] = (df['High'] - df['Close'].shift(1)).abs()
    df['L-PC'] = (df['Low'] - df['Close'].shift(1)).abs()
    tr = df[['H-L','H-PC','L-PC']].max(axis=1)
    atr = tr.rolling(n).mean()
    df.drop(['H-L','H-PC','L-PC'], axis=1, inplace=True)
    return atr

def backtest_df(df):
    df = df.copy()
    df['SMA'] = df['Close'].rolling(SMA_LEN).mean()
    df['ATR'] = compute_atr(df)
    df['prev_high'] = df['High'].rolling(STRUCTURE_LOOKBACK).max().shift(1)
    df['prev_low'] = df['Low'].rolling(STRUCTURE_LOOKBACK).min().shift(1)

    positions = []
    equity = 100000.0
    eq_curve = []
    in_pos = False
    for i in range(len(df)):
        row = df.iloc[i]
        date = row.name
        eq_curve.append({'Date': date, 'Equity': equity})
        if i < STRUCTURE_LOOKBACK+SMA_LEN:
            continue

        if not in_pos:
            # condition 1: prior downtrend (price below SMA)
            if row['Close'] < row['SMA']:
                # condition 2: BOS - price closes above prev_high
                # find if a recent candle closed above prev_high
                if row['Close'] > row['prev_high']:
                    # mark impulse high and low of the impulse (we approximate)
                    impulse_high = row['Close']
                    # compute fib support level
                    impulse_low = df['Low'].loc[:date].iloc[-STRUCTURE_LOOKBACK:].min()
                    fib_zone = impulse_high - (impulse_high - impulse_low) * PULLBACK_FIB
                    # wait for pullback (look ahead)
                    # we will find the next local low within next 10 days that stays above fib_zone
                    lookahead = df.iloc[i+1 : min(i+30, len(df))]
                    for j_idx, jrow in lookahead.iterrows():
                        # pullback low check
                        if jrow['Low'] > fib_zone:
                            # require that after that low, price breaks above the local pullback high
                            # local pullback high = max price between BOS and jrow
                            idx_low = df.index.get_loc(j_idx)
                            pullback_high = df.iloc[i+1:idx_low+1]['High'].max()
                            # find break above pullback_high afterward
                            lookahead2 = df.iloc[idx_low+1 : min(idx_low+1+30, len(df))]
                            broke = False
                            for k_idx, krow in lookahead2.iterrows():
                                if krow['Close'] > pullback_high:
                                    # enter at next open
                                    entry_idx = df.index.get_loc(k_idx) + 1
                                    if entry_idx >= len(df): break
                                    entry_price = df.iloc[entry_idx]['Open']
                                    # stop loss at pullback low - ATR buffer
                                    stop_price = jrow['Low'] - STOP_ATR_MULT * row['ATR']
                                    # position size by risk per trade
                                    risk = equity * RISK_PER_TRADE
                                    if entry_price - stop_price <= 0:
                                        break
                                    qty = risk / (entry_price - stop_price)
                                    # store position
                                    positions.append({
                                        'entry_date': df.index[entry_idx],
                                        'entry_price': entry_price,
                                        'stop_price': stop_price,
                                        'qty': qty,
                                        'max_hold': MAX_HOLD,
                                        'entry_idx': entry_idx
                                    })
                                    in_pos = True
                                    break
                                # else continue
                            if in_pos: break
        else:
            # manage last open position (single position logic here for simplicity)
            pos = positions[-1]
            cur_idx = i
            # check stop
            if row['Low'] <= pos['stop_price']:
                exit_price = pos['stop_price']
                pnl = (exit_price - pos['entry_price']) * pos['qty']
                equity += pnl
                positions[-1].update({'exit_date': date, 'exit_price': exit_price, 'pnl': pnl})
                in_pos = False
            else:
                # check max_hold
                hold_days = cur_idx - pos['entry_idx']
                if hold_days >= pos['max_hold']:
                    exit_price = row['Close']
                    pnl = (exit_price - pos['entry_price']) * pos['qty']
                    equity += pnl
                    positions[-1].update({'exit_date': date, 'exit_price': exit_price, 'pnl': pnl})
                    in_pos = False
    eq_df = pd.DataFrame(eq_curve).set_index('Date')
    trades_df = pd.DataFrame(positions)
    return eq_df, trades_df

# run for each ticker
all_results = {}
for t in TICKERS:
    print("Downloading", t)
    df = download(t)
    eq, trades = backtest_df(df)
    all_results[t] = {'equity_curve': eq, 'trades': trades}
    print(t, "trades:", len(trades))

# Example plot for BBCA
bbca_eq = all_results["BBCA.JK"]['equity_curve']
bbca_eq['Equity'].plot(title='Equity Curve BBCA')
plt.show()