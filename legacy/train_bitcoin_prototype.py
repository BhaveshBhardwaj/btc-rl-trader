import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pandas_ta as ta
import yfinance as yf
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, DummyVecEnv
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
INITIAL_BALANCE = 10_000
TRADING_FEE = 0.0004 
SLIPPAGE = 0.0001
MAX_POSITION_SIZE = 0.5  # Hard Cap (50% max exposure)
VOLATILITY_SCALING_FACTOR = 5.0  # Higher = More conservative in choppy markets

# ==========================================
# 2. ALPHA FEATURE ENGINEERING
# ==========================================
def process_data():
    print("Gathering Multi-Indicator Alpha Signals...")
    # Fetch data (5 years to ensure diverse regimes)
    df = yf.download("BTC-USD", period="5y", interval="1d", progress=False)
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]

    # --- Feature Engineering ---
    # 1. Volatility (The most important feature for risk control)
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    df['realized_vol'] = df['log_ret'].rolling(20).std()
    
    # 2. Momentum & Trend
    df['rsi'] = ta.rsi(df['close'], length=14) / 100.0
    df['macd_hist'] = ta.macd(df['close']).iloc[:, 1] / df['close'] 
    
    # 3. Market Width (Bollinger)
    bb = ta.bbands(df['close'], length=20)
    df['bb_width'] = (bb[bb.columns[2]] - bb[bb.columns[0]]) / df['close']

    # 4. Volume Flow
    df['obv_change'] = ta.obv(df['close'], df['volume']).pct_change().fillna(0)

    # Clean & Clip
    df.dropna(inplace=True)
    features = ['log_ret', 'realized_vol', 'rsi', 'macd_hist', 'bb_width', 'obv_change']
    df[features] = df[features].clip(lower=-5, upper=5).replace([np.inf, -np.inf], 0)
    
    return df.reset_index(drop=True), features

# ==========================================
# 3. TRADING ENVIRONMENT (OPTIMIZED)
# ==========================================
class HyperAlphaEnv(gym.Env):
    def __init__(self, df, feature_cols):
        super(HyperAlphaEnv, self).__init__()
        self.df = df
        self.features = df[feature_cols].values.astype(np.float32)
        self.prices = df['close'].values.astype(np.float32)
        self.volatility = df['realized_vol'].values.astype(np.float32)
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
        # --- 1. Dynamic Position Sizing (THE CRITICAL FIX) ---
        # Get current market volatility
        current_vol = self.volatility[self.current_step]
        
        # Scale down position if volatility is high
        # Formula: Target = Action / (1 + Factor * Volatility)
        # If Vol is 1% (0.01) -> Denom is 1.05 (Minor reduction)
        # If Vol is 5% (0.05) -> Denom is 1.25 (20% size reduction)
        vol_damper = 1.0 + (VOLATILITY_SCALING_FACTOR * current_vol)
        
        # Apply damper and Hard Cap
        raw_action = float(action[0])
        target_pos = (raw_action / vol_damper) * MAX_POSITION_SIZE
        
        # --- 2. Calculate PnL ---
        current_price = self.prices[self.current_step]
        next_price = self.prices[self.current_step + 1] if self.current_step < self.n_steps - 1 else current_price
        
        price_return = (next_price - current_price) / current_price
        trade_size = abs(target_pos - self.position)
        cost_pct = trade_size * (TRADING_FEE + SLIPPAGE)
        
        step_return_pct = (target_pos * price_return) - cost_pct
        
        self.net_worth *= (1 + step_return_pct)
        self.max_net_worth = max(self.max_net_worth, self.net_worth)
        self.position = target_pos

        # --- 3. Robust Reward Function ---
        rolling_dd = (self.max_net_worth - self.net_worth) / self.max_net_worth
        
        # A. Risk-Adjusted Return (Sortino Style)
        reward = step_return_pct / (current_vol + 1e-4)
        
        # B. Exponential Drawdown Penalty (Punish crashes hard)
        reward -= (rolling_dd ** 2) * 25.0
        
        # C. Volatility Penalty (Discourage large positions in chaos)
        # If vol is high AND position is large, subtract reward
        reward -= (current_vol * abs(target_pos)) * 2.0
        
        # D. Terminal Penalty (Anti-Gamble)
        if self.current_step >= self.n_steps - 5:
             reward -= abs(self.position) * 5.0

        self.current_step += 1
        done = self.current_step >= self.n_steps - 1
        
        info = {
            'net_worth': self.net_worth,
            'position': self.position,
            'drawdown': rolling_dd,
            'price': current_price,
            'volatility': current_vol
        }

        return self._next_observation(), float(reward), done, False, info

# ==========================================
# 4. MAIN EXECUTION LOOP
# ==========================================
if __name__ == "__main__":
    # Setup Data
    df, features = process_data()
    split = int(len(df) * 0.85)
    train_df, test_df = df.iloc[:split], df.iloc[split:]
    
    print(f"Training on {len(train_df)} candles, Testing on {len(test_df)}")

    # Parallel Environments
    train_env = SubprocVecEnv([lambda: HyperAlphaEnv(train_df, features) for _ in range(8)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.)

    # Model: Recurrent PPO with Critic LSTM
    model = RecurrentPPO(
        "MlpLstmPolicy", 
        train_env, 
        verbose=1,
        learning_rate=3e-4, 
        n_steps=2048, 
        batch_size=128,
        gamma=0.99,
        gae_lambda=0.95,
        policy_kwargs={
            "lstm_hidden_size": 256, 
            "enable_critic_lstm": True, # Critical for value estimation
            "ortho_init": True,
        }
    )
    
    print("Starting Volatility-Aware Training...")
    model.learn(total_timesteps=300_000)
    
    model.save("btc_vol_aware_model")
    train_env.save("vec_normalize.pkl")
    
    # ==========================================
    # 5. BACKTEST VISUALIZATION
    # ==========================================
    print("Running Backtest...")
    test_env = DummyVecEnv([lambda: HyperAlphaEnv(test_df, features)])
    test_env = VecNormalize.load("vec_normalize.pkl", test_env)
    test_env.training = False 
    test_env.norm_reward = False 

    obs = test_env.reset()
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)
    
    history = {'net_worth': [], 'price': [], 'position': [], 'vol': []}
    
    while True:
        action, lstm_states = model.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=True)
        obs, _, done, info = test_env.step(action)
        
        history['net_worth'].append(info[0]['net_worth'])
        history['price'].append(info[0]['price'])
        history['position'].append(info[0]['position'])
        history['vol'].append(info[0]['volatility'])
        
        episode_starts = done
        if done: break

    # Plotting
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    # Equity
    ax1.plot(history['net_worth'], color='#00ff00', label='RL Strategy')
    buy_hold = [INITIAL_BALANCE * (p / history['price'][0]) for p in history['price']]
    ax1.plot(buy_hold, color='gray', linestyle='--', alpha=0.5, label='Buy & Hold')
    ax1.set_title("Equity Curve (Volatility Damped)")
    ax1.legend()
    ax1.grid(True, alpha=0.1)
    
    # Position vs Volatility
    ax2.plot(history['position'], label='Position Size', color='cyan', lw=1)
    ax2.fill_between(range(len(history['position'])), history['position'], 0, alpha=0.2, color='cyan')
    
    # Plot Volatility on secondary axis to show correlation
    ax2_vol = ax2.twinx()
    ax2_vol.plot(history['vol'], color='orange', linestyle=':', label='Market Volatility', alpha=0.6)
    ax2_vol.set_ylabel("Volatility", color='orange')
    
    ax2.set_ylabel("Position Exposure")
    ax2.set_title("Position Sizing vs Market Volatility")
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.1)
    
    plt.style.use('dark_background')
    plt.tight_layout()
    plt.show()