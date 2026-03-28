import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pandas_ta as ta
import yfinance as yf
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================
MODEL_PATH = "btc_vol_aware_model.zip"
STATS_PATH = "vec_normalize.pkl"
INITIAL_CAPITAL = 10_000
TEST_PERIOD_DAYS = 200 # 2 Years
TRADING_FEE = 0.0004
SLIPPAGE = 0.0001

# --- QUANT SETTINGS ---
# Annualized Volatility Targets (Crypto is volatile, so these are high)
TARGET_VOL_BULL = 0.80  # Target 80% Ann. Vol in Bull Mode (Aggressive)
TARGET_VOL_BEAR = 0.20  # Target 20% Ann. Vol in Bear Mode (Conservative)

# Signal Smoothing (The Churn Killer)
# We use an EMA on the *position* to prevent barcode flipping
EMA_SMOOTH_SPAN = 3     # 3-Day EMA smoothing on execution

# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================
def process_data(days):
    print(f"Fetching data for last {days} days (+ buffer)...")
    df = yf.download("BTC-USD", period=f"{days + 300}d", interval="1d", progress=False)
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]

    # Indicators
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    
    # 20-Day Rolling Volatility (Annualized)
    # Vol * sqrt(365) to get annualized standard deviation
    df['realized_vol'] = df['log_ret'].rolling(20).std()
    df['ann_vol'] = df['realized_vol'] * np.sqrt(365)
    
    # RL Features (Must Match Training)
    df['rsi'] = ta.rsi(df['close'], length=14) / 100.0
    df['macd_hist'] = ta.macd(df['close']).iloc[:, 1] / df['close']
    bb = ta.bbands(df['close'], length=20)
    df['bb_width'] = (bb[bb.columns[2]] - bb[bb.columns[0]]) / df['close']
    df['obv_change'] = ta.obv(df['close'], df['volume']).pct_change().fillna(0)

    # Regime Filter (SMA 50)
    df['sma_50'] = ta.sma(df['close'], length=50)

    df.dropna(inplace=True)
    
    features = ['log_ret', 'realized_vol', 'rsi', 'macd_hist', 'bb_width', 'obv_change']
    df[features] = df[features].clip(lower=-5, upper=5).replace([np.inf, -np.inf], 0)
    
    df = df.iloc[-days:].reset_index(drop=True)
    return df, features

# ==========================================
# 3. VOLATILITY TARGETING ENV
# ==========================================
class VolTargetingEnv(gym.Env):
    def __init__(self, df, feature_cols):
        super().__init__()
        self.df = df
        self.features = df[feature_cols].values.astype(np.float32)
        self.prices = df['close'].values.astype(np.float32)
        self.ann_vol = df['ann_vol'].values.astype(np.float32)
        self.sma_50 = df['sma_50'].values.astype(np.float32)
        self.n_steps = len(df)
        
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(len(feature_cols) + 1,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        
        self.history = {'date': [], 'net_worth': [], 'price': [], 'position': [], 'target_vol': [], 'regime': []}
        self.reset()

    def reset(self, seed=None, options=None):
        self.current_step = 0
        self.net_worth = INITIAL_CAPITAL
        self.position = 0.0 # Actual smoothed position
        self.raw_position = 0.0 # Internal target
        return self._next_obs(), {}

    def _next_obs(self):
        obs = self.features[self.current_step]
        # We pass the *smoothed* position to the agent so it knows its real exposure
        return np.append(obs, [self.position]).astype(np.float32)

    def step(self, action):
        curr_price = self.prices[self.current_step]
        current_ann_vol = self.ann_vol[self.current_step]
        sma = self.sma_50[self.current_step]
        
        # --- 1. DETERMINE REGIME & TARGET VOL ---
        # Price > SMA 50 = Bull Regime
        is_bull = curr_price > sma
        
        if is_bull:
            target_vol = TARGET_VOL_BULL # 0.80
            regime = 1
        else:
            target_vol = TARGET_VOL_BEAR # 0.20
            regime = -1
            
        # --- 2. VOLATILITY SCALING (The Math Fix) ---
        # Position = (Target Vol / Current Vol)
        # If Current Vol is low (0.40) and Target is high (0.80), we leverage up to 2.0 (clipped to 1.0)
        # If Current Vol is high (1.0) and Target is low (0.20), we size down to 0.2
        vol_scalar = target_vol / (current_ann_vol + 1e-6)
        
        # --- 3. DIRECTIONAL BIAS ---
        raw_action = float(action[0])
        
        # Don't fight the trend: 
        # If Bull Regime, cut Short signals by half.
        # If Bear Regime, cut Long signals by half.
        if is_bull and raw_action < 0:
            raw_action *= 0.5
        elif not is_bull and raw_action > 0:
            raw_action *= 0.5

        # Calculate Ideal Position
        ideal_pos = raw_action * vol_scalar
        ideal_pos = np.clip(ideal_pos, -1.0, 1.0)
        
        # --- 4. EXECUTION SMOOTHING (The Churn Fix) ---
        # Instead of jumping to ideal_pos, we drift there using EMA.
        # Alpha for 3-day span approx 0.5
        alpha = 2 / (EMA_SMOOTH_SPAN + 1)
        self.position = (ideal_pos * alpha) + (self.position * (1 - alpha))
        
        # Hard clip final just in case
        self.position = np.clip(self.position, -1.0, 1.0)

        # --- EXECUTION ---
        next_price = self.prices[self.current_step + 1] if self.current_step < self.n_steps - 1 else curr_price
        date = self.df['date'].iloc[self.current_step]
        
        price_ret = (next_price - curr_price) / curr_price
        trade_size = abs(self.position - self.raw_position) # cost based on change
        cost = trade_size * (TRADING_FEE + SLIPPAGE)
        
        step_ret = (self.position * price_ret) - cost
        self.net_worth *= (1 + step_ret)
        
        # Update raw_position for next step cost calc
        self.raw_position = self.position
        
        self.history['date'].append(date)
        self.history['net_worth'].append(self.net_worth)
        self.history['price'].append(curr_price)
        self.history['position'].append(self.position)
        self.history['target_vol'].append(target_vol)
        self.history['regime'].append(regime)

        self.current_step += 1
        done = self.current_step >= self.n_steps - 1
        return self._next_obs(), 0, done, False, {}

# ==========================================
# 4. RUN SIMULATION
# ==========================================
if __name__ == "__main__":
    df, cols = process_data(TEST_PERIOD_DAYS)
    env = DummyVecEnv([lambda: VolTargetingEnv(df, cols)])
    
    try:
        env = VecNormalize.load(STATS_PATH, env)
        env.training = False 
        env.norm_reward = False
    except FileNotFoundError:
        print("Stats file missing.")

    model = RecurrentPPO.load(MODEL_PATH)
    
    print(f"Running Vol-Targeted Optimization on last {TEST_PERIOD_DAYS} days...")
    obs = env.reset()
    lstm_states = None
    starts = np.ones((1,), dtype=bool)
    
    while True:
        action, lstm_states = model.predict(obs, state=lstm_states, episode_start=starts, deterministic=True)
        obs, _, done, _ = env.step(action)
        starts = done
        if done: break
            
    history = env.envs[0].history
    res_df = pd.DataFrame(history)
    
    total_ret = (res_df['net_worth'].iloc[-1] / INITIAL_CAPITAL) - 1
    buy_hold_ret = (res_df['price'].iloc[-1] / res_df['price'].iloc[0]) - 1
    
    print("\n" + "="*40)
    print(f"💎 OPTIMIZED QUANT RESULTS")
    print("="*40)
    print(f"Final Balance:     ${res_df['net_worth'].iloc[-1]:,.2f}")
    print(f"Return (Model):    {total_ret*100:+.2f}%")
    print(f"Return (Bitcoin):  {buy_hold_ret*100:+.2f}%")
    print("-" * 40)

    # ==========================================
    # 5. VISUALIZATION
    # ==========================================
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={'height_ratios': [2, 1]}, sharex=True)
    
    # Top: Equity
    ax1.plot(res_df['date'], res_df['net_worth'], color='#00ff00', lw=2, label='Vol-Target Strategy')
    benchmark = (res_df['price'] / res_df['price'].iloc[0]) * INITIAL_CAPITAL
    ax1.plot(res_df['date'], benchmark, color='gray', linestyle='--', alpha=0.5, label='Buy & Hold')
    ax1.set_title("Equity: Confidence-Weighted Volatility Targeting", fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.2)
    
    # Bottom: Position + Regime
    dates = res_df['date'].values
    pos = res_df['position'].values
    regime = np.array(res_df['regime'])
    
    # Background for Regime
    ax2.fill_between(dates, -1.0, 1.0, where=regime==1, color='green', alpha=0.1, label="Bull Regime (Target 80% Vol)")
    ax2.fill_between(dates, -1.0, 1.0, where=regime==-1, color='red', alpha=0.1, label="Bear Regime (Target 20% Vol)")
    
    # Smoothed Position
    ax2.plot(dates, pos, color='cyan', lw=1.5, label="Execution Position (Smoothed)")
    ax2.fill_between(dates, pos, 0, color='cyan', alpha=0.1)
    
    ax2.set_ylabel("Exposure")
    ax2.set_ylim(-1.1, 1.1)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.show()