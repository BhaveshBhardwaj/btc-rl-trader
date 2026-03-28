import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import pandas_ta as ta
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION: THE "SNIPER" RULES
# ==========================================
DATA_FILE = 'BTC_USDT_1h_2017_2026.csv'
INITIAL_BALANCE = 10000
TRADING_FEE = 0.001       
TAX_RATE = 0.30           
TDS_RATE = 0.01           

# --- LAYER 1: MECHANICAL CONSTRAINTS ---
# "Once you commit, you must sit with it."
MIN_HOLD_HOURS = 72       # Must hold a position for at least 3 days
MIN_FLAT_HOURS = 48       # Must wait 2 days after selling before re-entry

# --- LAYER 4: STRUCTURAL THROTTLES ---
# "Snap to grid" - no floating point sizing
EXPOSURE_BUCKETS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

# ==========================================
# 2. AGENT A: RISK ALLOCATOR (The Ceiling)
# ==========================================
class RiskAllocator:
    """
    Defines the MAXIMUM allowed exposure based on macro regime.
    """
    def __init__(self):
        self.regime = "NEUTRAL"
    
    def get_permission(self, row):
        price = row['close']
        ema_200 = row['ema_200']
        ema_50 = row['ema_50']
        
        # Distance metric: % away from 200 EMA
        dist = (price - ema_200) / (price + 1e-8)
        
        # 1. HARD BEAR (Price > 2% below trend)
        if dist < -0.02: return 0.0
        # 2. CHOP (Noise zone)
        elif dist < 0.02: return 0.25
        # 3. BULL
        else:
            if ema_50 > ema_200: return 1.0
            else: return 0.5

# ==========================================
# 3. AGENT C: REALIZATION CONTROLLER
# ==========================================
class RealizationController:
    """
    Manages the "Sell Budget". Selling is a scarce resource.
    """
    def __init__(self):
        self.sells_this_month = 0
        self.last_sell_step = -999
        self.current_month = -1
        self.max_sells = 3 # Max 3 tax events per month
    
    def check_new_month(self, current_date):
        if current_date.month != self.current_month:
            self.sells_this_month = 0
            self.current_month = current_date.month

    def request_sell_permission(self, current_step, unrealized_pnl_pct):
        # 1. Check Scarcity
        if self.sells_this_month >= self.max_sells: return False
        # 2. Check Profit Threshold (Is it worth the tax?)
        if unrealized_pnl_pct < 0.08: return False 
        return True

    def record_sell(self, current_step):
        self.sells_this_month += 1
        self.last_sell_step = current_step

# ==========================================
# 4. ENVIRONMENT: THE SNIPER
# ==========================================
class SniperEnv(gym.Env):
    def __init__(self, df):
        super(SniperEnv, self).__init__()
        self.df = df
        self.max_steps = len(df) - 1
        self.agent_a = RiskAllocator()
        self.agent_c = RealizationController()
        
        # Action space is continuous [-1, 1], but we will snap it to buckets inside step()
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6, 48), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 48
        self.balance = INITIAL_BALANCE
        self.btc_held = 0.0
        self.net_worth = INITIAL_BALANCE
        self.prev_net_worth = INITIAL_BALANCE
        self.avg_buy_price = 0.0
        
        # --- TIMERS (Layer 1) ---
        self.last_entry_step = -999
        self.last_exit_step = -999
        
        # --- HISTORY FOR JITTER CALC (Layer 3) ---
        self.exposure_history = []
        
        self.history = {'net_worth': [], 'exposure': []}
        return self._next_observation(), {}

    def _next_observation(self):
        frame = self.df.iloc[self.current_step - 48 : self.current_step]
        current_exposure = (self.btc_held * frame['close'].iloc[-1]) / (self.net_worth + 1e-8)
        
        obs = np.array([
            frame['log_ret'].values,
            frame['rsi'].values,
            frame['taker_buy_ratio'].values,
            frame['volatility'].values,
            frame['dist_ema_200'].values,
            np.full(48, current_exposure)
        ], dtype=np.float32)
        return np.nan_to_num(obs)

    def step(self, action):
        current_row = self.df.iloc[self.current_step]
        current_price = current_row['close']
        current_date = current_row.name
        
        # 1. SUPERVISOR LIMITS (Agent A)
        max_allowed = self.agent_a.get_permission(current_row)
        
        # 2. AGENT REQUEST (Sigmoid Squashing)
        # Convert PPO's unbounded output to smooth [0, 1]
        raw_action = float(action[0])
        raw_exposure = 1 / (1 + np.exp(-3 * raw_action))
        
        # 3. BUCKETING (Layer 4)
        # Snap request to nearest bucket: [0.0, 0.25, 0.5, 0.75, 1.0]
        # First, clamp to max_allowed
        effective_request = min(raw_exposure, max_allowed)
        # Find nearest bucket
        idx = (np.abs(EXPOSURE_BUCKETS - effective_request)).argmin()
        target_exposure = EXPOSURE_BUCKETS[idx]
        
        # 4. MECHANICAL FRICTION (Layer 1 - Timers)
        total_val = self.balance + (self.btc_held * current_price)
        current_exposure = (self.btc_held * current_price) / (total_val + 1e-8)
        
        diff = target_exposure - current_exposure
        
        # Timer Logic: Block Re-entry (Buying)
        if diff > 0.01: 
            if (self.current_step - self.last_exit_step) < MIN_FLAT_HOURS:
                target_exposure = current_exposure # BLOCK: Forced patience
                diff = 0

        # Timer Logic: Block Exit (Selling)
        if diff < -0.01: 
            # Allow emergency stop loss if down 10%
            is_stop_loss = (current_price < self.avg_buy_price * 0.90)
            if not is_stop_loss and (self.current_step - self.last_entry_step) < MIN_HOLD_HOURS:
                target_exposure = current_exposure # BLOCK: Commitment forced
                diff = 0
        
        # 5. EXECUTION
        # Recalculate diff after blocks
        diff = target_exposure - current_exposure
        trade_occurred = False
        self.agent_c.check_new_month(current_date)
        
        # BUY LOGIC
        if diff > 0.01:
            trade_val = diff * total_val
            cost = trade_val * (1 - TRADING_FEE)
            btc_bought = cost / current_price
            
            total_btc = self.btc_held + btc_bought
            self.avg_buy_price = ((self.btc_held * self.avg_buy_price) + (btc_bought * current_price)) / total_btc
            self.btc_held = total_btc
            self.balance -= trade_val
            
            self.last_entry_step = self.current_step # Start "Hold" Timer
            trade_occurred = True

        # SELL LOGIC
        elif diff < -0.01:
            # Check Agent C (Tax Gatekeeper)
            # Exception: If Agent A says 0.0 (Bear Market), we force sell
            forced_liquidation = (max_allowed == 0.0)
            
            unrealized_pnl = 0
            if self.avg_buy_price > 0:
                unrealized_pnl = (current_price - self.avg_buy_price) / self.avg_buy_price
            
            can_sell = forced_liquidation or self.agent_c.request_sell_permission(self.current_step, unrealized_pnl)
            
            if can_sell:
                trade_val = abs(diff) * total_val
                btc_sold = trade_val / current_price
                if btc_sold > self.btc_held: btc_sold = self.btc_held
                
                # Tax Math
                gross_val = btc_sold * current_price
                fee = gross_val * TRADING_FEE
                tds = gross_val * TDS_RATE
                cost_basis = btc_sold * self.avg_buy_price
                profit = gross_val - cost_basis - fee
                tax = max(0, profit * TAX_RATE)
                
                self.balance += (gross_val - fee - tds - tax)
                self.btc_held -= btc_sold
                if self.btc_held < 1e-8: self.avg_buy_price = 0
                
                self.last_exit_step = self.current_step # Start "Flat" Timer
                if not forced_liquidation: self.agent_c.record_sell(self.current_step)
                trade_occurred = True
            else:
                # Blocked by Tax Logic -> Revert to current exposure
                target_exposure = current_exposure

        # 6. UPDATE STATE
        self.current_step += 1
        self.net_worth = self.balance + (self.btc_held * current_price)
        
        # 7. REWARD ENGINEERING (Layer 2 & 3)
        reward = np.log(self.net_worth / (self.prev_net_worth + 1e-8))
        
        # A) Penalize Jitter (Cognitive Friction)
        # We punish high variance in exposure decisions over the last 24 steps
        self.exposure_history.append(target_exposure)
        if len(self.exposure_history) > 24: self.exposure_history.pop(0)
        
        if len(self.exposure_history) > 5:
            jitter = np.std(self.exposure_history)
            reward -= 0.005 * jitter # "Smoothness is good"
        
        # B) Reward Boring Holding (Cognitive Friction)
        # If we are holding a profitable position, give a small continuous drip of dopamine
        if self.btc_held > 0 and self.avg_buy_price > 0:
            unrealized = (current_price - self.avg_buy_price) / self.avg_buy_price
            if unrealized > 0.02: # If >2% profit
                reward += 0.0005 # "Sitting is profitable"

        # C) Cost of Change (Economic Friction)
        if trade_occurred:
            reward -= 0.001 # Transaction cost penalty
            reward -= 0.01 * abs(diff) # "Changing your mind is expensive"

        self.prev_net_worth = self.net_worth
        self.history['net_worth'].append(self.net_worth)
        self.history['exposure'].append(target_exposure)
        
        done = self.current_step >= self.max_steps
        if self.net_worth < 100: done = True
        return self._next_observation(), reward, done, False, {}

# ==========================================
# 5. EXECUTION: RUNNING THE SNIPER
# ==========================================
def run_sniper_system():
    try:
        df = pd.read_csv(DATA_FILE)
    except:
        print("CSV not found.")
        return
        
    df.rename(columns={
        'Open time': 'date', 'Open': 'open', 'High': 'high', 
        'Low': 'low', 'Close': 'close', 'Volume': 'volume',
        'Taker buy base asset volume': 'taker_buy_vol'
    }, inplace=True)
    
    try:
        df['date'] = pd.to_datetime(df['date'], format='mixed')
    except:
        df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    df.sort_index(inplace=True)
    
    # Features
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    df['taker_buy_ratio'] = df['taker_buy_vol'] / (df['volume'] + 1e-8)
    df['rsi'] = ta.rsi(df['close'], length=14) / 100.0
    df['volatility'] = ta.atr(df['high'], df['low'], df['close'], length=14) / df['close']
    df['ema_200'] = ta.ema(df['close'], length=200)
    df['ema_50'] = ta.ema(df['close'], length=50)
    df['dist_ema_200'] = (df['close'] - df['ema_200']) / df['close']
    df.dropna(inplace=True)

    split = int(len(df) * 0.8)
    train_env = DummyVecEnv([lambda: SniperEnv(df.iloc[:split])])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.)
    
    test_env = DummyVecEnv([lambda: SniperEnv(df.iloc[split:])])
    test_env = VecNormalize(test_env, norm_obs=True, norm_reward=False, training=False)

    print("Training V5 Sniper Agent...")
    # Large batch size helps with sparse, discrete actions
    model = PPO("MlpPolicy", train_env, verbose=1, learning_rate=3e-4, batch_size=4096)
    model.learn(total_timesteps=300000)

    print("Backtesting...")
    raw_env = SniperEnv(df.iloc[split:])
    obs, _ = raw_env.reset()
    test_env.obs_rms = train_env.obs_rms
    
    while True:
        norm_obs = test_env.normalize_obs(obs)
        action, _ = model.predict(norm_obs, deterministic=True)
        obs, _, done, _, _ = raw_env.step(action)
        if done: break
    
    # Visualization
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Plot Net Worth
    ax1.plot(raw_env.history['net_worth'], color='green', label='Net Worth')
    ax1.set_title("V5 Sniper: Stairs, Not Noise")
    ax1.legend()
    
    # Plot Exposure (Buckets)
    ax2.plot(raw_env.history['exposure'], color='blue', label='Exposure (Bucketed)')
    ax2.set_title("Commitment: Buckets + Timers")
    ax2.set_ylim(-0.1, 1.1)
    ax2.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.grid(True, which='major', axis='y', linestyle='--')
    
    plt.show()

if __name__ == "__main__":
    run_sniper_system()