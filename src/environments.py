"""
Custom Gymnasium environments for Bitcoin trading with RL agents.
Includes multiple reward schemes and risk management approaches.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class TrendAlphaEnv(gym.Env):
    """
    Trend-following environment with anti-churn deadband logic.
    Penalizes small position changes to encourage staying put.
    """
    
    INITIAL_BALANCE = 10_000
    REAL_TRADING_FEE = 0.0005
    TRAINING_FEE_PENALTY = 0.0025  # Inflated to scare bot during training
    SLIPPAGE = 0.0001
    MAX_POSITION_SIZE = 0.95
    TRADE_THRESHOLD = 0.15  # Ignore changes smaller than 15%
    
    def __init__(self, df, feature_cols):
        super().__init__()
        self.df = df
        self.features = df[feature_cols].values.astype(np.float32)
        self.prices = df['close'].values.astype(np.float32)
        self.n_steps = len(df)
        
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(len(feature_cols) + 1,), dtype=np.float32
        )
        
        self.current_step = 0
        self.net_worth = self.INITIAL_BALANCE
        self.position = 0.0
        self.max_net_worth = self.INITIAL_BALANCE
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.net_worth = self.INITIAL_BALANCE
        self.position = 0.0
        self.max_net_worth = self.INITIAL_BALANCE
        return self._next_observation(), {}
    
    def _next_observation(self):
        obs = self.features[self.current_step].copy()
        return np.append(obs, [self.position]).astype(np.float32)
    
    def step(self, action):
        # --- Deadband Filter: Ignore small moves ---
        raw_target = float(action[0]) * self.MAX_POSITION_SIZE
        
        if abs(raw_target - self.position) < self.TRADE_THRESHOLD:
            target_pos = self.position  # Stay put
        else:
            target_pos = raw_target  # Execute trade
        
        # --- PnL Calculation ---
        current_price = self.prices[self.current_step]
        next_price = (self.prices[self.current_step + 1] 
                      if self.current_step < self.n_steps - 1 
                      else current_price)
        
        price_return = (next_price - current_price) / current_price
        
        # Cost: Real fee for net worth, inflated fee for reward
        trade_size = abs(target_pos - self.position)
        real_cost = trade_size * (self.REAL_TRADING_FEE + self.SLIPPAGE)
        training_cost = trade_size * (self.TRAINING_FEE_PENALTY + self.SLIPPAGE)
        
        step_return_pct = (target_pos * price_return) - real_cost
        
        # Update wallet
        self.net_worth *= (1 + step_return_pct)
        self.max_net_worth = max(self.max_net_worth, self.net_worth)
        self.position = target_pos
        
        # --- Reward Function ---
        reward_return = (target_pos * price_return) - training_cost
        safe_return = max(reward_return, -0.99)
        reward = np.log(1 + safe_return) * 100.0
        
        # Stability bonus for holding
        if abs(self.position) > 0.5 and trade_size < 0.01:
            reward += 0.01
        
        # Drawdown penalty
        rolling_dd = (self.max_net_worth - self.net_worth) / self.max_net_worth
        if rolling_dd > 0.25:
            reward -= rolling_dd * 50
        
        # Episode termination
        done = (self.current_step >= self.n_steps - 1) or (self.net_worth <= 0)
        truncated = done
        self.current_step += 1
        
        return self._next_observation(), reward, done, truncated, {}


class VolTargetingEnv(gym.Env):
    """
    Volatility-targeting environment.
    Scales position based on current vs target volatility.
    Regimes: Bull (aggressive) vs Bear (conservative).
    """
    
    INITIAL_CAPITAL = 10_000
    TRADING_FEE = 0.0004
    SLIPPAGE = 0.0001
    TARGET_VOL_BULL = 0.80    # 80% annualized volatility in bull
    TARGET_VOL_BEAR = 0.20    # 20% annualized volatility in bear
    EMA_SMOOTH_SPAN = 3       # Position smoothing window
    
    def __init__(self, df, feature_cols):
        super().__init__()
        self.df = df
        self.features = df[feature_cols].values.astype(np.float32)
        self.prices = df['close'].values.astype(np.float32)
        self.ann_vol = df['ann_vol'].values.astype(np.float32)
        self.sma_50 = df['sma_50'].values.astype(np.float32)
        self.n_steps = len(df)
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(len(feature_cols) + 1,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        
        self.current_step = 0
        self.net_worth = self.INITIAL_CAPITAL
        self.position = 0.0
        self.raw_position = 0.0
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.net_worth = self.INITIAL_CAPITAL
        self.position = 0.0
        self.raw_position = 0.0
        return self._next_obs(), {}
    
    def _next_obs(self):
        obs = self.features[self.current_step].copy()
        return np.append(obs, [self.position]).astype(np.float32)
    
    def step(self, action):
        curr_price = self.prices[self.current_step]
        current_ann_vol = self.ann_vol[self.current_step]
        sma = self.sma_50[self.current_step]
        
        # --- Regime & Target Vol ---
        is_bull = curr_price > sma
        target_vol = self.TARGET_VOL_BULL if is_bull else self.TARGET_VOL_BEAR
        
        # --- Volatility Scaling ---
        vol_scalar = target_vol / (current_ann_vol + 1e-6)
        
        # --- Directional Bias ---
        raw_action = float(action[0])
        
        # penalize trades against the trend
        if is_bull and raw_action < 0:
            raw_action *= 0.5
        elif not is_bull and raw_action > 0:
            raw_action *= 0.5
        
        ideal_pos = raw_action * vol_scalar
        ideal_pos = np.clip(ideal_pos, -1.0, 1.0)
        
        # --- Execution Smoothing (EMA) ---
        alpha = 2 / (self.EMA_SMOOTH_SPAN + 1)
        self.position = (ideal_pos * alpha) + (self.position * (1 - alpha))
        self.position = np.clip(self.position, -1.0, 1.0)
        
        # --- Execution ---
        next_price = (self.prices[self.current_step + 1]
                      if self.current_step < self.n_steps - 1 
                      else curr_price)
        
        price_ret = (next_price - curr_price) / curr_price
        trade_size = abs(self.position - self.raw_position)
        cost = trade_size * (self.TRADING_FEE + self.SLIPPAGE)
        
        pnl_pct = (self.position * price_ret) - cost
        self.net_worth *= (1 + pnl_pct)
        self.raw_position = self.position
        
        # --- Reward ---
        safe_pnl = max(pnl_pct, -0.99)
        reward = np.log(1 + safe_pnl) * 100.0 if safe_pnl > -0.99 else -10.0
        
        done = (self.current_step >= self.n_steps - 1) or (self.net_worth <= 0)
        truncated = done
        self.current_step += 1
        
        return self._next_obs(), reward, done, truncated, {}


class RiskAllocatorEnv(gym.Env):
    """
    Mechanical constraint-based environment.
    Enforces min hold periods and min flat periods between trades.
    """
    
    INITIAL_BALANCE = 10_000
    TRADING_FEE = 0.001
    MIN_HOLD_HOURS = 72
    MIN_FLAT_HOURS = 48
    EXPOSURE_BUCKETS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    
    def __init__(self, df, feature_cols):
        super().__init__()
        self.df = df
        self.features = df[feature_cols].values.astype(np.float32)
        self.prices = df['close'].values.astype(np.float32)
        self.n_steps = len(df)
        
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(len(feature_cols) + 1,), dtype=np.float32
        )
        
        self.current_step = 0
        self.net_worth = self.INITIAL_BALANCE
        self.position = 0.0
        self.hold_timer = 0
        self.flat_timer = 0
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.net_worth = self.INITIAL_BALANCE
        self.position = 0.0
        self.hold_timer = 0
        self.flat_timer = 0
        return self._next_observation(), {}
    
    def _next_observation(self):
        obs = self.features[self.current_step].copy()
        return np.append(obs, [self.position]).astype(np.float32)
    
    def step(self, action):
        # --- Mechanical Constraints ---
        raw_action = float(action[0])
        
        # Snap to nearest bucket
        target_pos = self.EXPOSURE_BUCKETS[np.argmin(np.abs(self.EXPOSURE_BUCKETS - raw_action))]
        
        can_enter = self.flat_timer <= 0
        can_exit = self.hold_timer <= 0
        
        if self.position == 0.0 and can_enter:
            self.position = target_pos
            if target_pos != 0:
                self.hold_timer = self.MIN_HOLD_HOURS
        elif self.position != 0.0 and can_exit and target_pos == 0.0:
            self.position = 0.0
            self.flat_timer = self.MIN_FLAT_HOURS
        
        # --- PnL ---
        current_price = self.prices[self.current_step]
        next_price = (self.prices[self.current_step + 1]
                      if self.current_step < self.n_steps - 1
                      else current_price)
        
        price_ret = (next_price - current_price) / current_price
        pnl_pct = (self.position * price_ret) - self.TRADING_FEE
        
        self.net_worth *= (1 + pnl_pct)
        
        # --- Timers ---
        self.hold_timer -= 1
        self.flat_timer -= 1
        
        # --- Reward ---
        reward = np.log(1 + max(pnl_pct, -0.99)) * 100.0
        
        done = (self.current_step >= self.n_steps - 1) or (self.net_worth <= 0)
        truncated = done
        self.current_step += 1
        
        return self._next_observation(), reward, done, truncated, {}
