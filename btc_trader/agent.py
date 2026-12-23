"""Train, save, load and evaluate the recurrent PPO agent."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .data import FEATURES, PERIODS_PER_YEAR
from .env import VolTargetingEnv, next_position, observe


class Agent:
    def __init__(self, model: RecurrentPPO, normalizer: VecNormalize):
        self.model = model
        self.normalizer = normalizer
        self.normalizer.training = False

    @classmethod
    def train(
        cls, frame: pd.DataFrame, timesteps: int, seed: int = 42, envs: int = 4, n_steps: int = 256
    ) -> "Agent":
        vec = DummyVecEnv([lambda: VolTargetingEnv(frame, episode_length=365)] * envs)
        vec = VecNormalize(vec, gamma=0.99)
        model = RecurrentPPO(
            "MlpLstmPolicy",
            vec,
            n_steps=n_steps,
            batch_size=n_steps,
            gamma=0.99,
            ent_coef=0.005,
            policy_kwargs={"lstm_hidden_size": 64, "net_arch": {"pi": [64], "vf": [64]}},
            seed=seed,
            device="cpu",
        )
        model.learn(timesteps)
        return cls(model, vec)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save(folder / "model.zip")
        self.normalizer.save(str(folder / "normalizer.pkl"))
        (folder / "features.json").write_text(json.dumps(FEATURES), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "Agent":
        """Only load models you trained yourself: these files can execute code when opened."""
        if not (folder / "model.zip").exists():
            raise FileNotFoundError(f"No trained model in {folder}. Run the train command first.")
        if json.loads((folder / "features.json").read_text(encoding="utf-8")) != FEATURES:
            raise ValueError("This model was trained on different features. Train it again.")
        candles = pd.DataFrame(
            1.0, index=range(2), columns=[*FEATURES, "close", "ann_vol", "sma_50"]
        )
        vec = DummyVecEnv([lambda: VolTargetingEnv(candles)])
        normalizer = VecNormalize.load(str(folder / "normalizer.pkl"), vec)
        return cls(RecurrentPPO.load(folder / "model.zip", device="cpu"), normalizer)

    def positions(self, frame: pd.DataFrame) -> np.ndarray:
        """Position chosen at each candle's close, using the same rule as training."""
        features = frame[FEATURES].to_numpy(np.float32)
        volatility = frame["ann_vol"].to_numpy(float)
        is_bull = (frame["close"] > frame["sma_50"]).to_numpy()
        state, position, result = None, 0.0, []
        for i in range(len(frame)):
            observation = self.normalizer.normalize_obs(observe(features[i], position))
            action, state = self.model.predict(
                observation, state=state, episode_start=np.array([i == 0]), deterministic=True
            )
            position = next_position(float(action[0]), position, volatility[i], bool(is_bull[i]))
            result.append(position)
        return np.array(result)


def evaluate(prices: np.ndarray, positions: np.ndarray, cost: float) -> dict[str, float]:
    """Performance after costs. positions[i] is held from candle i to i+1."""
    prices, held = np.asarray(prices, float), np.asarray(positions, float)[:-1]
    turnover = np.abs(np.diff(held, prepend=0.0))
    returns = held * (prices[1:] / prices[:-1] - 1) - turnover * cost
    equity = np.concatenate([[1.0], np.cumprod(1 + returns)])
    deviation = returns.std()
    annual = np.sqrt(PERIODS_PER_YEAR)
    return {
        "total_return": float(equity[-1] - 1),
        "sharpe": float(returns.mean() / deviation * annual) if deviation > 0 else 0.0,
        "max_drawdown": float((1 - equity / np.maximum.accumulate(equity)).max()),
        "annual_volatility": float(deviation * annual),
        "turnover": float(turnover.sum()),
    }
