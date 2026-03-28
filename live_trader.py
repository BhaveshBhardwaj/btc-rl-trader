import pandas as pd
import numpy as np
import pandas_ta as ta
import yfinance as yf
import json
import os
from datetime import datetime
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym
from gymnasium import spaces

# ==========================================
# 1. CONFIGURATION
# ==========================================
MODEL_PATH = "btc_vol_aware_model.zip"
STATS_PATH = "vec_normalize.pkl"
STATE_FILE = "trading_state.json"
TICKER = "BTC-USD"

# --- QUANT SETTINGS ---
TARGET_VOL_BULL = 0.80
TARGET_VOL_BEAR = 0.20
EMA_SMOOTH_SPAN = 3
MAX_POS = 1.0

# --- TRACKING SETTINGS ---
# Only count a "Trade" if position changes by > 1%
TRADE_COUNT_THRESHOLD = 0.01 

# ==========================================
# 2. DATA PROCESSING
# ==========================================
def get_live_data():
    print(f"Fetching live data for {TICKER}...")
    df = yf.download(TICKER, period="100d", interval="1d", progress=False)
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]

    # Indicators
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    df['realized_vol'] = df['log_ret'].rolling(20).std()
    df['ann_vol'] = df['realized_vol'] * np.sqrt(365)
    
    # Features
    df['rsi'] = ta.rsi(df['close'], length=14) / 100.0
    df['macd_hist'] = ta.macd(df['close']).iloc[:, 1] / df['close']
    bb = ta.bbands(df['close'], length=20)
    df['bb_width'] = (bb[bb.columns[2]] - bb[bb.columns[0]]) / df['close']
    df['obv_change'] = ta.obv(df['close'], df['volume']).pct_change().fillna(0)
    df['sma_50'] = ta.sma(df['close'], length=50)

    df.dropna(inplace=True)
    
    features = ['log_ret', 'realized_vol', 'rsi', 'macd_hist', 'bb_width', 'obv_change']
    df[features] = df[features].clip(lower=-5, upper=5).replace([np.inf, -np.inf], 0)
    
    return df, features

# ==========================================
# 3. STATE MANAGEMENT (UPDATED)
# ==========================================
def load_state():
    # Load existing state or initialize defaults
    default_state = {
        'last_position': 0.0, 
        'trade_count': 0, 
        'last_update': None
    }
    
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, 'r') as f:
                state = json.load(f)
                # Ensure new keys exist if loading old file
                for key in default_state:
                    if key not in state:
                        state[key] = default_state[key]
                return state
        except:
            return default_state
            
    return default_state

def save_state(position, trade_count):
    state = {
        'last_position': float(position),
        'trade_count': int(trade_count),
        'last_update': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f)
    print(f"💾 State saved. Trade Count: {trade_count}")

# ==========================================
# 4. MOCK ENV
# ==========================================
class LiveMockEnv(gym.Env):
    def __init__(self, n_features):
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(n_features + 1,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
    def reset(self, seed=None): return np.zeros(self.observation_space.shape), {}
    def step(self, action): return np.zeros(self.observation_space.shape), 0, False, False, {}

# ==========================================
# 5. EXECUTION ENGINE
# ==========================================
def main():
    # A. Load
    df, features = get_live_data()
    last_row = df.iloc[-1]
    state = load_state()
    prev_pos = state['last_position']
    trade_count = state['trade_count']
    
    print("-" * 50)
    print(f"📊 MARKET STATUS ({last_row['date'].date()})")
    print(f"Price:      ${last_row['close']:.2f}")
    print(f"Ann. Vol:   {last_row['ann_vol']*100:.1f}%")
    
    # B. Regime
    is_bull = last_row['close'] > last_row['sma_50']
    target_vol = TARGET_VOL_BULL if is_bull else TARGET_VOL_BEAR
    regime_str = "🟢 BULL (Aggressive)" if is_bull else "🔴 BEAR (Defensive)"
    print(f"Regime:     {regime_str}")

    # C. Model Prediction
    dummy_env = DummyVecEnv([lambda: LiveMockEnv(len(features))])
    norm_env = VecNormalize.load(STATS_PATH, dummy_env)
    norm_env.training = False
    norm_env.norm_reward = False
    model = RecurrentPPO.load(MODEL_PATH)

    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)
    sim_pos = 0.0 
    
    # Warmup
    for i in range(len(df)):
        obs = np.append(df[features].iloc[i].values, [sim_pos]).astype(np.float32)
        obs_norm = norm_env.normalize_obs(obs)
        action, lstm_states = model.predict(obs_norm, state=lstm_states, episode_start=episode_starts, deterministic=True)
        sim_pos = float(action[0]) 
        episode_starts = np.array([False])

    # D. Logic Calculation
    raw_action = float(action[0])
    current_vol = last_row['ann_vol']
    
    # Vol Scaling
    vol_scalar = target_vol / (current_vol + 1e-6)
    
    # Directional Bias
    if is_bull and raw_action < 0: raw_action *= 0.5
    if not is_bull and raw_action > 0: raw_action *= 0.5
    
    # Ideal & Smoothed Position
    ideal_pos = np.clip(raw_action * vol_scalar, -1.0, 1.0)
    alpha = 2 / (EMA_SMOOTH_SPAN + 1)
    final_pos = (ideal_pos * alpha) + (prev_pos * (1 - alpha))
    final_pos = np.clip(final_pos, -MAX_POS, MAX_POS)

    # E. Trade Counting Logic
    # We calculate the delta. If it's big enough, we call it a "Trade".
    position_delta = abs(final_pos - prev_pos)
    if position_delta > TRADE_COUNT_THRESHOLD:
        trade_count += 1
        trade_action = "YES"
    else:
        trade_action = "NO (Noise)"

    # F. Output
    print("-" * 50)
    print(f"🔮 SIGNAL GENERATION")
    print("-" * 50)
    print(f"Raw Model:          {raw_action:.4f}")
    print(f"Vol Adjustment:     {vol_scalar:.2f}x")
    print(f"Ideal Position:     {ideal_pos:.4f}")
    print(f"Smoothed Position:  {final_pos:.4f} (Prev: {prev_pos:.4f})")
    print(f"Change Magnitude:   {position_delta*100:.2f}%")
    print(f"Trade Counted?:     {trade_action}")
    print("-" * 50)
    
    direction = "LONG" if final_pos > 0 else "SHORT"
    print(f"👉 FINAL TARGET:    {direction} {abs(final_pos)*100:.1f}%")
    print(f"🔢 TOTAL TRADES:    {trade_count}")
    print("-" * 50)
    
    save_state(final_pos, trade_count)

if __name__ == "__main__":
    main()