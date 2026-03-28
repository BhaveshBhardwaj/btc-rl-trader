import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pandas_ta as ta
import yfinance as yf
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION (MUST MATCH TRAINING)
# ==========================================
INITIAL_BALANCE = 10_000
REAL_TRADING_FEE = 0.0005     # 0.05%
SLIPPAGE = 0.0001
MAX_POSITION_SIZE = 0.95
TRADE_THRESHOLD = 0.15        # The "Anti-Churn" Lock

# ==========================================
# 2. DATA & ENV SETUP (MUST MATCH TRAINING)
# ==========================================
def process_data(period="300d"): 
    print(f"Gathering Hourly Data for Testing ({period})...")
    df = yf.download("BTC-USD", period=period, interval="1h", progress=False)
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]

    # --- Feature Engineering (Identical to Training) ---
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    df['realized_vol'] = df['log_ret'].rolling(24).std()
    df['rsi'] = ta.rsi(df['close'], length=14) / 100.0
    macd = ta.macd(df['close'])
    df['macd_hist'] = macd.iloc[:, 1] / df['close'] 
    
    # The Critical "Trend" Feature
    sma200 = ta.sma(df['close'], length=200)
    df['dist_sma200'] = (df['close'] - sma200) / sma200

    bb = ta.bbands(df['close'], length=20)
    df['bb_width'] = (bb[bb.columns[2]] - bb[bb.columns[0]]) / df['close']

    # Time Encoding
    if 'date' in df.columns: times = pd.to_datetime(df['date'])
    elif 'datetime' in df.columns: times = pd.to_datetime(df['datetime'])
    else: times = pd.to_datetime(df['index'])

    df['sin_hour'] = np.sin(2 * np.pi * times.dt.hour / 24)
    df['cos_hour'] = np.cos(2 * np.pi * times.dt.hour / 24)

    df.dropna(inplace=True)
    
    feature_cols = [
        'log_ret', 'realized_vol', 'rsi', 'macd_hist', 
        'dist_sma200', 'bb_width', 'sin_hour', 'cos_hour'
    ]
    
    df[feature_cols] = df[feature_cols].clip(lower=-5, upper=5).replace([np.inf, -np.inf], 0)
    return df.reset_index(drop=True), feature_cols

class TrendAlphaEnv(gym.Env):
    def __init__(self, df, feature_cols):
        super(TrendAlphaEnv, self).__init__()
        self.df = df
        self.features = df[feature_cols].values.astype(np.float32)
        self.prices = df['close'].values.astype(np.float32)
        self.n_steps = len(df)
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(len(feature_cols) + 1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.net_worth = INITIAL_BALANCE
        self.position = 0.0 
        self.max_net_worth = INITIAL_BALANCE 
        return self._next_observation(), {}

    def _next_observation(self):
        obs = self.features[self.current_step]
        return np.append(obs, [self.position]).astype(np.float32)

    def step(self, action):
        # Replicating the logic to ensure testing matches reality
        raw_target = float(action[0]) * MAX_POSITION_SIZE
        if abs(raw_target - self.position) < TRADE_THRESHOLD:
            target_pos = self.position
        else:
            target_pos = raw_target
            
        current_price = self.prices[self.current_step]
        next_price = self.prices[self.current_step + 1] if self.current_step < self.n_steps - 1 else current_price
        
        price_return = (next_price - current_price) / current_price
        trade_size = abs(target_pos - self.position)
        cost = trade_size * (REAL_TRADING_FEE + SLIPPAGE)
        
        step_return_pct = (target_pos * price_return) - cost
        
        self.net_worth *= (1 + step_return_pct)
        self.position = target_pos
        
        self.current_step += 1
        done = self.current_step >= self.n_steps - 1
        
        info = {'net_worth': self.net_worth, 'position': self.position, 'price': current_price}
        return self._next_observation(), 0.0, done, False, info

# ==========================================
# 3. BACKTEST EXECUTION
# ==========================================
if __name__ == "__main__":
    # --- A. Setup Test Data ---
    # Fetch last 90 days for a realistic recent test
    df_test, features = process_data(period="90d")
    
    # --- B. Load Model ---
    print("Loading Trend-Bot Model...")
    
    # 1. Create Dummy Env
    env = DummyVecEnv([lambda: TrendAlphaEnv(df_test, features)])
    
    # 2. Load Stats (Crucial for Normalization)
    try:
        env = VecNormalize.load("v2/trend_vec_normalize.pkl", env)
        env.training = False     # Do not update stats during test
        env.norm_reward = False  # Return raw dollars
    except FileNotFoundError:
        print("WARNING: 'v2/trend_vec_normalize.pkl' not found. Results will be garbage.")

    # 3. Load Agent
    try:
        model = RecurrentPPO.load("v2/btc_trend_bot")
    except FileNotFoundError:
        print("ERROR: Model 'btc_trend_bot.zip' not found.")
        exit()

    # --- C. Run Simulation ---
    print("Running Backtest...")
    obs = env.reset()
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)
    
    history = {'net_worth': [], 'price': [], 'position': []}
    
    for _ in range(len(df_test)):
        action, lstm_states = model.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=True)
        obs, _, done, info = env.step(action)
        
        history['net_worth'].append(info[0]['net_worth'])
        history['price'].append(info[0]['price'])
        history['position'].append(info[0]['position'])
        
        episode_starts = done
        if done: break

    # --- D. Performance Report ---
    final_bal = history['net_worth'][-1]
    profit_pct = ((final_bal - INITIAL_BALANCE) / INITIAL_BALANCE) * 100
    buy_hold_pct = ((history['price'][-1] - history['price'][0]) / history['price'][0]) * 100
    
    # Max Drawdown Calc
    equity = pd.Series(history['net_worth'])
    drawdown = (equity - equity.cummax()) / equity.cummax()
    max_dd = drawdown.min() * 100

    print("\n" + "="*40)
    print(f" TREND-BOT PERFORMANCE (90 Days)")
    print("="*40)
    print(f"Final Balance:     ${final_bal:,.2f}")
    print(f"Total Return:      {profit_pct:.2f}%")
    print(f"Buy & Hold:        {buy_hold_pct:.2f}%")
    print(f"Max Drawdown:      {max_dd:.2f}%")
    print("="*40)

    # --- E. Visualization ---
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    
    # Equity
    ax1.plot(history['net_worth'], color='#00ff00', lw=2, label='Trend Bot')
    bh = [INITIAL_BALANCE * (p / history['price'][0]) for p in history['price']]
    ax1.plot(bh, color='white', linestyle='--', alpha=0.4, label='Buy & Hold')
    ax1.set_title(f"Net Worth (Log Scale) | Return: {profit_pct:.1f}%")
    ax1.set_yscale('log') 
    ax1.legend()
    ax1.grid(True, alpha=0.15)
    
    # Position (Look for SOLID BLOCKS, not Barcode)
    ax2.plot(history['position'], color='cyan', lw=1.5, label='Position')
    ax2.fill_between(range(len(history['position'])), history['position'], 0, alpha=0.2, color='cyan')
    ax2.set_ylabel("Exposure (-1 to 1)")
    ax2.set_title("Trading Activity (Check for 'Blocks')")
    ax2.legend()
    ax2.grid(True, alpha=0.15)
    
    plt.tight_layout()
    plt.show()