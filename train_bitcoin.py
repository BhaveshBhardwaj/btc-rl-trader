import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pandas_ta as ta
import yfinance as yf
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION (STRICTER RULES)
# ==========================================
INITIAL_BALANCE = 10_000
REAL_TRADING_FEE = 0.0005     # 0.05% (Real world fee)
TRAINING_FEE_PENALTY = 0.0025 # 0.25% (5x Fake fee to scare the bot during training)
SLIPPAGE = 0.0001
MAX_POSITION_SIZE = 0.95
TRADE_THRESHOLD = 0.15        # CRITICAL: Ignore position changes smaller than 15%

# ==========================================
# 2. FEATURE ENGINEERING (TREND AWARE)
# ==========================================
def process_data():
    print("Gathering Data with Trend Filters...")
    # Fetch 2 Years of data
    df = yf.download("BTC-USD", period="730d", interval="1h", progress=False)
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]

    # --- Feature Engineering ---
    # 1. Core Price Action
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    df['realized_vol'] = df['log_ret'].rolling(24).std()
    
    # 2. Momentum
    df['rsi'] = ta.rsi(df['close'], length=14) / 100.0
    
    # 3. MACD (Trend Direction)
    macd = ta.macd(df['close'])
    df['macd_hist'] = macd.iloc[:, 1] / df['close'] 

    # 4. MACRO TREND (New!)
    # Distance from 200-Hour SMA. 
    # Positive = Bull Trend, Negative = Bear Trend.
    # This helps the bot know "Don't Buy" if we are deep under the SMA.
    sma200 = ta.sma(df['close'], length=200)
    df['dist_sma200'] = (df['close'] - sma200) / sma200

    # 5. Volatility Squeeze (Bollinger)
    bb = ta.bbands(df['close'], length=20)
    df['bb_width'] = (bb[bb.columns[2]] - bb[bb.columns[0]]) / df['close']

    # 6. Time Encoding (Context)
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
    
    # Clip outliers
    df[feature_cols] = df[feature_cols].clip(lower=-5, upper=5).replace([np.inf, -np.inf], 0)
    
    return df.reset_index(drop=True), feature_cols

# ==========================================
# 3. ENVIRONMENT (ANTI-CHURN LOGIC)
# ==========================================
class TrendAlphaEnv(gym.Env):
    def __init__(self, df, feature_cols):
        super(TrendAlphaEnv, self).__init__()
        self.df = df
        self.features = df[feature_cols].values.astype(np.float32)
        self.prices = df['close'].values.astype(np.float32)
        self.n_steps = len(df)
        
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, 
                                            shape=(len(feature_cols) + 1,), dtype=np.float32)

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
        # --- 1. The "Deadband" Filter ---
        # The AI outputs a desired position (-1 to +1)
        raw_target = float(action[0]) * MAX_POSITION_SIZE
        
        # LOGIC: If the change is too small (noise), keep the OLD position.
        # This forces the bot to commit to a move or stay put.
        if abs(raw_target - self.position) < TRADE_THRESHOLD:
            target_pos = self.position # Stay put
        else:
            target_pos = raw_target # Execute trade
            
        # --- 2. PnL Calculation ---
        current_price = self.prices[self.current_step]
        next_price = self.prices[self.current_step + 1] if self.current_step < self.n_steps - 1 else current_price
        
        price_return = (next_price - current_price) / current_price
        
        # COST: We use the REAL fee for Net Worth, but FAKE fee for Reward
        trade_size = abs(target_pos - self.position)
        real_cost = trade_size * (REAL_TRADING_FEE + SLIPPAGE)
        training_cost = trade_size * (TRAINING_FEE_PENALTY + SLIPPAGE)
        
        step_return_pct = (target_pos * price_return) - real_cost
        
        # Update Balance
        self.net_worth *= (1 + step_return_pct)
        self.max_net_worth = max(self.max_net_worth, self.net_worth)
        self.position = target_pos

        # --- 3. Reward Function (Trend Focused) ---
        # We use the INFLATED cost to calculate reward. 
        # This makes the bot "feel" like trading is expensive.
        reward_return = (target_pos * price_return) - training_cost
        
        # Log Reward for Compounding
        safe_return = max(reward_return, -0.99)
        reward = np.log(1 + safe_return) * 100.0
        
        # Stability Bonus: Give a tiny reward just for HOLDING a position.
        # This encourages the "hold" part of "buy and hold".
        if abs(self.position) > 0.5 and trade_size < 0.01:
            reward += 0.01

        # Penalties
        rolling_dd = (self.max_net_worth - self.net_worth) / self.max_net_worth
        if rolling_dd > 0.25: # Relaxed DD penalty slightly
            reward -= (rolling_dd * 10.0)

        self.current_step += 1
        done = self.current_step >= self.n_steps - 1
        
        info = {
            'net_worth': self.net_worth,
            'position': self.position,
            'price': current_price
        }

        return self._next_observation(), float(reward), done, False, info

# ==========================================
# 4. TRAINING EXECUTION
# ==========================================
if __name__ == "__main__":
    df, features = process_data()
    
    # 85/15 Split
    split = int(len(df) * 0.85)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]
    
    print(f"Training on {len(train_df)} hours. Anti-Churn Active.")

    # Parallel Environments
    # Using 8 CPU cores
    train_env = SubprocVecEnv([lambda: TrendAlphaEnv(train_df, features) for _ in range(8)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10., gamma=0.99)

    # Model Settings
    model = RecurrentPPO(
        "MlpLstmPolicy", 
        train_env, 
        verbose=1,
        learning_rate=3e-4, 
        n_steps=2048, 
        batch_size=256,
        gamma=0.995, # Higher gamma = cares more about long-term future (Trend)
        policy_kwargs={
            "lstm_hidden_size": 256, 
            "enable_critic_lstm": True,
            "net_arch": dict(pi=[64, 64], vf=[64, 64])
        }
    )
    
    print("Starting Trend-Focused Training...")
    # Train for 1M steps
    model.learn(total_timesteps=4_00_000)
    
    model.save("v2/btc_trend_bot")
    train_env.save("v2/trend_vec_normalize.pkl")
    print("Done! Use the Testing Script to verify.")