import gymnasium as gym
import numpy as np
import pandas as pd
import yfinance as yf
import os
import matplotlib.pyplot as plt

from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

# =========================
# CONFIG
# =========================
MODEL_DIR = "models"
LOG_DIR = "logs"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

INITIAL_BALANCE = 10_000
FEE = 0.001
TRAIN_TIMESTEPS = 250_000
MAX_HOLD_STEPS = 48  # 🔥 force re-evaluation (2 days on 1h data)

# =========================
# DATA + INDICATORS
# =========================
def add_indicators(df):
    df = df.copy()

    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["SMA_200"] = df["Close"].rolling(200).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))

    df["Trend_Short"] = df["SMA_20"] / df["SMA_50"]
    df["Trend_Macro"] = df["Close"] / df["SMA_200"]
    df["Volatility"] = df["Close"].pct_change().rolling(20).std()

    return df.dropna().reset_index(drop=True)

# =========================
# SAFE SAC ENV
# =========================
class SafeTradingEnv(gym.Env):
    def __init__(self, df):
        super().__init__()
        self.df = df

        # SAC action → probability of being IN the market
        self.action_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)

        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(6,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = INITIAL_BALANCE
        self.in_position = 0
        self.entry_price = 0.0
        self.net_worth = INITIAL_BALANCE
        self.prev_net_worth = INITIAL_BALANCE
        self.hold_steps = 0
        self.step_idx = 0
        return self._get_obs(), {}

    def _get_obs(self):
        r = self.df.iloc[self.step_idx]
        return np.array([
            r["RSI"] / 100,
            r["Trend_Short"],
            r["Trend_Macro"],
            r["Volatility"],
            float(self.in_position),
            self.hold_steps / MAX_HOLD_STEPS
        ], dtype=np.float32)

    def step(self, action):
        r = self.df.iloc[self.step_idx]
        price = r["Close"]
        vol = max(r["Volatility"], 1e-6)

        target_in = 1 if action[0] > 0.5 else 0

        # Force exit after max hold
        if self.in_position and self.hold_steps >= MAX_HOLD_STEPS:
            target_in = 0

        # ENTRY
        if target_in and not self.in_position:
            self.entry_price = price
            self.balance *= (1 - FEE)
            self.in_position = 1
            self.hold_steps = 0

        # EXIT
        elif not target_in and self.in_position:
            ret = (price - self.entry_price) / self.entry_price
            self.balance *= (1 + ret) * (1 - FEE)
            self.in_position = 0
            self.entry_price = 0.0
            self.hold_steps = 0

        if self.in_position:
            self.hold_steps += 1

        self.net_worth = self.balance

        # =========================
        # VOL-NORMALIZED REWARD
        # =========================
        step_ret = (self.net_worth - self.prev_net_worth) / INITIAL_BALANCE
        reward = step_ret / vol

        # Penalize exposure in bad regimes
        if self.in_position and r["Trend_Macro"] < 1.0:
            reward -= 0.05

        # Penalize churn
        reward -= abs(target_in - self.in_position) * 0.02

        self.prev_net_worth = self.net_worth
        self.step_idx += 1
        done = self.step_idx >= len(self.df) - 1

        return self._get_obs(), reward, done, False, {
            "net_worth": self.net_worth
        }

# =========================
# MAIN
# =========================
if __name__ == "__main__":

    print("Downloading BTC data...")
    data = yf.download("BTC-USD", period="730d", interval="1h")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = add_indicators(data[["Close"]])

    split = int(len(data) * 0.8)
    train_df = data.iloc[:split]
    test_df = data.iloc[split:]

    train_env = DummyVecEnv([lambda: SafeTradingEnv(train_df)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)

    eval_env = DummyVecEnv([lambda: Monitor(SafeTradingEnv(test_df))])
    eval_env = VecNormalize(eval_env, training=False, norm_reward=False)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=MODEL_DIR,
        log_path=LOG_DIR,
        eval_freq=25_000,
        deterministic=True
    )

    model = SAC(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        batch_size=256,
        train_freq=4,
        gradient_steps=1,
        ent_coef="auto_0.1",
        gamma=0.995,
        tau=0.02,
        verbose=1,
        device="cpu"
    )

    print("Training SAFE SAC...")
    model.learn(TRAIN_TIMESTEPS, callback=eval_callback)

    train_env.save(f"{MODEL_DIR}/vec_normalize.pkl")

    # =========================
    # TEST BEST MODEL
    # =========================
    test_env = DummyVecEnv([lambda: SafeTradingEnv(test_df)])
    test_env = VecNormalize.load(f"{MODEL_DIR}/vec_normalize.pkl", test_env)
    test_env.training = False
    test_env.norm_reward = False

    best_model = SAC.load(f"{MODEL_DIR}/best_model", env=test_env)

    obs = test_env.reset()
    equity = []
    done = False

    while not done:
        action, _ = best_model.predict(obs, deterministic=True)
        obs, reward, done, info = test_env.step(action)
        equity.append(info[0]["net_worth"])

    print(f"Final Net Worth: ${equity[-1]:.2f}")

    plt.plot(equity)
    plt.title("Equity Curve — SAFE SAC")
    plt.xlabel("Steps")
    plt.ylabel("Net Worth ($)")
    plt.grid(True)
    plt.show()
