"""Volatility-targeting environment and the position rule shared with live signals."""

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from .data import FEATURES

COST_PER_TURNOVER = 0.0005  # 0.04% fee + 0.01% slippage, on the traded share of equity
TARGET_VOL_BULL = 0.80
TARGET_VOL_BEAR = 0.20
SMOOTHING = 0.5


def next_position(action: float, previous: float, ann_vol: float, is_bull: bool) -> float:
    """Turn a raw action in [-1, 1] into a smoothed position (share of equity) in [-1, 1]."""
    if (action > 0) != is_bull:
        action *= 0.5  # halve bets against the trend
    target_vol = TARGET_VOL_BULL if is_bull else TARGET_VOL_BEAR
    ideal = np.clip(action * target_vol / max(ann_vol, 1e-6), -1, 1)
    return float(SMOOTHING * ideal + (1 - SMOOTHING) * previous)


def observe(features: np.ndarray, position: float) -> np.ndarray:
    return np.append(features, position).astype(np.float32)


class VolTargetingEnv(gym.Env):
    """At candle t the agent sees data up to t's close and earns the return from t to t+1."""

    def __init__(self, frame: pd.DataFrame, episode_length: int | None = None):
        if len(frame) < 2:
            raise ValueError("At least two candles are needed")
        self.features = frame[FEATURES].to_numpy(np.float32)
        self.prices = frame["close"].to_numpy(float)
        self.ann_vol = frame["ann_vol"].to_numpy(float)
        self.is_bull = (frame["close"] > frame["sma_50"]).to_numpy()
        self.last = len(frame) - 1
        self.episode_length = min(episode_length or self.last, self.last)
        shape = (len(FEATURES) + 1,)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape, np.float32)
        self.action_space = spaces.Box(-1, 1, (1,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_index = int(self.np_random.integers(0, self.last - self.episode_length + 1))
        self.end = self.step_index + self.episode_length
        self.position, self.equity = 0.0, 1.0
        return observe(self.features[self.step_index], self.position), {}

    def step(self, action):
        i = self.step_index
        raw = float(np.clip(np.asarray(action).ravel()[0], -1, 1))
        position = next_position(raw, self.position, self.ann_vol[i], bool(self.is_bull[i]))
        cost = abs(position - self.position) * COST_PER_TURNOVER
        change = self.prices[i + 1] / self.prices[i] - 1
        growth = max(1 + position * change - cost, 1e-6)
        self.equity *= growth
        self.position = position
        self.step_index += 1

        # Losing everything ends the episode; running out of data only truncates it.
        terminated = growth <= 1e-6
        truncated = not terminated and self.step_index >= self.end
        info = {"equity": self.equity, "position": position, "cost": cost}
        observation = observe(self.features[self.step_index], position)
        return observation, float(np.log(growth) * 100), terminated, truncated, info
