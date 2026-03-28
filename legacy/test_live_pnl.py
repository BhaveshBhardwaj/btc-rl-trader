import pandas as pd
import numpy as np
import pandas_ta as ta
import yfinance as yf
import json
import os
from datetime import datetime, timedelta
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym
from gymnasium import spaces

# ==========================================
# 1. CONFIGURATION
# ==========================================
MODEL_PATH = "btc_vol_aware_model.zip"
STATS_PATH = "vec_normalize.pkl"
LOG_FILE = "simulation_portfolio_log.json"
TICKER = "BTC-USD"

# --- SIMULATION SETTINGS ---
INITIAL_CAPITAL = 10_000
TOTAL_HISTORY_DAYS = 7 * 365  # 5 years in days
MEMORY_DAYS = 100
TEST_DAYS = 5*365

# --- COSTS ---
TRADING_FEE = 0.0004      # 0.04% Fee
SLIPPAGE = 0.0001         # 0.01% Slippage

# --- QUANT SETTINGS ---
TARGET_VOL_BULL = 0.80
TARGET_VOL_BEAR = 0.20
EMA_SMOOTH_SPAN = 3
MAX_POS = 1.0
TRADE_COUNT_THRESHOLD = 0.01

# ==========================================
# 2. DATA PROCESSING
# ==========================================
def get_data(days):
    print(f"Fetching {days} days of history for {TICKER}...")
    df = yf.download(TICKER, period=f"{days + 60}d", interval="1d", progress=False)
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]

    # Indicators
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    df['realized_vol'] = df['log_ret'].rolling(20).std()
    df['ann_vol'] = df['realized_vol'] * np.sqrt(365)
    
    df['rsi'] = ta.rsi(df['close'], length=14) / 100.0
    df['macd_hist'] = ta.macd(df['close']).iloc[:, 1] / df['close']
    bb = ta.bbands(df['close'], length=20)
    df['bb_width'] = (bb[bb.columns[2]] - bb[bb.columns[0]]) / df['close']
    df['obv_change'] = ta.obv(df['close'], df['volume']).pct_change().fillna(0)
    df['sma_50'] = ta.sma(df['close'], length=50)

    df.dropna(inplace=True)
    
    features = ['log_ret', 'realized_vol', 'rsi', 'macd_hist', 'bb_width', 'obv_change']
    df[features] = df[features].clip(lower=-5, upper=5).replace([np.inf, -np.inf], 0)
    
    df = df.iloc[-days:].reset_index(drop=True)
    return df, features

# ==========================================
# 3. MOCK ENV
# ==========================================
class LiveMockEnv(gym.Env):
    def __init__(self, n_features):
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(n_features + 1,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
    def reset(self, seed=None): return np.zeros(self.observation_space.shape), {}
    def step(self, action): return np.zeros(self.observation_space.shape), 0, False, False, {}

# ==========================================
# 4. LOGGING UTILS
# ==========================================
def log_result(record):
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, 'r') as f:
                logs = json.load(f)
        except json.JSONDecodeError:
            logs = []
    else:
        logs = []
    logs.append(record)
    with open(LOG_FILE, 'w') as f:
        json.dump(logs, f, indent=4)

# ==========================================
# 5. MAIN SIMULATION LOOP
# ==========================================
def main():
    # A. Setup
    df_full, features = get_data(TOTAL_HISTORY_DAYS)
    
    if len(df_full) < MEMORY_DAYS + TEST_DAYS:
        print("❌ Not enough data. Increase TOTAL_HISTORY_DAYS.")
        return

    dummy_env = DummyVecEnv([lambda: LiveMockEnv(len(features))])
    norm_env = VecNormalize.load(STATS_PATH, dummy_env)
    norm_env.training = False
    norm_env.norm_reward = False
    model = RecurrentPPO.load(MODEL_PATH)

    # B. Portfolio Initialization
    cash = INITIAL_CAPITAL
    btc_shares = 0.0
    current_pos_pct = 0.0 
    
    print(f"\n🚀 STARTING PORTFOLIO TEST (Last {TEST_DAYS} Days)")
    print(f"💰 Initial Cash: ${cash:,.2f}")
    print("=" * 105)
    # Header
    print(f"{'DATE':<12} | {'PRICE':<8} | {'POS %':<6} | {'ACTION':<6} | {'CASH ($)':<12} | {'BTC VAL ($)':<12} | {'TOTAL ($)':<12}")
    print("-" * 105)

    # C. Loop
    start_index = len(df_full) - TEST_DAYS
    
    for i in range(start_index, len(df_full)):
        warmup_df = df_full.iloc[i - MEMORY_DAYS : i]
        today_row = df_full.iloc[i]
        price_today = float(today_row['close'])
        
        # 1. Mark-to-Market (Calculate current total value before trading)
        # Value = Cash + (BTC Shares * Current Price)
        btc_value = btc_shares * price_today
        total_portfolio_value = cash + btc_value
        
        # 2. LSTM Prediction
        lstm_states = None
        episode_starts = np.ones((1,), dtype=bool)
        sim_pos_warmup = 0.0
        
        for w in range(len(warmup_df)):
            obs = np.append(warmup_df[features].iloc[w].values, [sim_pos_warmup]).astype(np.float32)
            obs_norm = norm_env.normalize_obs(obs)
            action, lstm_states = model.predict(obs_norm, state=lstm_states, episode_start=episode_starts, deterministic=True)
            sim_pos_warmup = float(action[0])
            episode_starts = np.array([False])
            
        # 3. Generate Signal
        obs_today = np.append(today_row[features].values, [sim_pos_warmup]).astype(np.float32)
        obs_today_norm = norm_env.normalize_obs(obs_today)
        action, _ = model.predict(obs_today_norm, state=lstm_states, episode_start=episode_starts, deterministic=True)
        
        # 4. Quant Logic
        raw_action = float(action[0])
        is_bull = today_row['close'] > today_row['sma_50']
        target_vol = TARGET_VOL_BULL if is_bull else TARGET_VOL_BEAR
        vol_scalar = target_vol / (today_row['ann_vol'] + 1e-6)
        
        if is_bull and raw_action < 0: raw_action *= 0.5
        if not is_bull and raw_action > 0: raw_action *= 0.5
        
        ideal_pos = np.clip(raw_action * vol_scalar, -1.0, 1.0)
        
        # 5. Smoothing
        alpha = 2 / (EMA_SMOOTH_SPAN + 1)
        final_pos_pct = (ideal_pos * alpha) + (current_pos_pct * (1 - alpha))
        final_pos_pct = np.clip(final_pos_pct, -MAX_POS, MAX_POS)
        
        # 6. Execute Trade (Rebalance)
        # Target Value = Total Portfolio * Target %
        target_btc_value = total_portfolio_value * final_pos_pct
        current_btc_value = btc_shares * price_today
        
        trade_value_usd = target_btc_value - current_btc_value
        action_str = "HOLD"
        
        # Only trade if change is significant (> 1% of portfolio)
        if abs(trade_value_usd / total_portfolio_value) > TRADE_COUNT_THRESHOLD:
            
            # Fee Calculation
            fee_cost = abs(trade_value_usd) * (TRADING_FEE + SLIPPAGE)
            
            if trade_value_usd > 0:
                action_str = "BUY"
                cost = trade_value_usd
                cash -= (cost + fee_cost)
                btc_bought = cost / price_today
                btc_shares += btc_bought
                
            else:
                action_str = "SELL"
                revenue = abs(trade_value_usd)
                cash += (revenue - fee_cost)
                btc_sold = revenue / price_today
                btc_shares -= btc_sold
        
        # Recalculate finals for display
        final_btc_val = btc_shares * price_today
        final_total = cash + final_btc_val
        
        # 7. Print & Log
        date_str = str(today_row['date'].date())
        
        print(f"{date_str:<12} | {price_today:<8.0f} | {final_pos_pct*100:>5.1f}% | {action_str:<6} | ${cash:>10,.2f} | ${final_btc_val:>10,.2f} | ${final_total:>10,.2f}")
        
        record = {
            "date": date_str,
            "price": price_today,
            "target_pct": final_pos_pct,
            "cash": cash,
            "btc_value": final_btc_val,
            "total_value": final_total
        }
        log_result(record)
        
        current_pos_pct = final_pos_pct

    # D. Final Report
    net_profit = final_total - INITIAL_CAPITAL
    ret_pct = (net_profit / INITIAL_CAPITAL) * 100
    
    print("=" * 105)
    print(f"📊 FINAL PORTFOLIO STATUS")
    print(f"Cash Balance:  ${cash:,.2f}")
    print(f"BTC Value:     ${final_btc_val:,.2f} ({btc_shares:.4f} BTC)")
    print(f"Total Value:   ${final_total:,.2f}")
    print(f"Net Profit:    ${net_profit:,.2f}")
    print(f"Return:        {ret_pct:+.2f}%")
    print("=" * 105)

if __name__ == "__main__":
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)
    main()