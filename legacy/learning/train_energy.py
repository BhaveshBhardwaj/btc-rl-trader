import gymnasium as gym
from matplotlib.pylab import seed
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
import matplotlib.pyplot as plt


class EnergyGridEnv(gym.Env):
    def __init__(self):
        super().__init__()

        # --- CONFIG ---
        self.battery_capacity = 100.0   # kWh
        self.max_charge_rate = 20.0     # kWh per hour
        self.base_price = 0.15          # $/kWh

        # Actions: 0=Hold, 1=Charge, 2=Discharge
        self.action_space = spaces.Discrete(3)

        self.observation_space = spaces.Box(
            low=np.zeros(4, dtype=np.float32),
            high=np.ones(4, dtype=np.float32),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.battery_level = 50.0
        self.hour = 0
        self.total_profit = 0.0
        self.cloud_cover = np.random.uniform(0, 0.5)

        # 🔧 FIX: initialize state-dependent variables
        self.current_solar = self._get_solar()
        self.current_price = self._get_price()

        return self._get_obs(), {}


    def _get_solar(self):
        if 6 <= self.hour <= 18:
            solar = np.sin((self.hour - 6) * np.pi / 12)
            return max(0.0, solar * (1 - self.cloud_cover)) * 50.0
        return 0.0

    def _get_price(self):
        if 17 <= self.hour <= 21:
            return self.base_price * 3
        return self.base_price

    def _get_obs(self):
        return np.array([
            self.battery_level / self.battery_capacity,
            self.current_solar / 50.0,
            self.current_price / (self.base_price * 3),
            self.hour / 24.0
        ], dtype=np.float32)

    def step(self, action):
        reward = 0.0
        self.current_solar = self._get_solar()
        self.current_price = self._get_price()

        solar = self.current_solar

        # --- CHARGE ---
        if action == 1:
            charge = min(self.max_charge_rate,
                         self.battery_capacity - self.battery_level)

            used_solar = min(charge, solar)
            grid_energy = charge - used_solar

            cost = grid_energy * self.current_price
            self.battery_level += charge
            reward -= cost

        # --- DISCHARGE ---
        elif action == 2:
            discharge = min(self.max_charge_rate, self.battery_level)
            self.battery_level -= discharge
            reward += discharge * self.current_price

            # Sell solar directly
            reward += solar * self.current_price

        # --- HOLD ---
        else:
            # Sell solar automatically
            reward += solar * self.current_price

        self.total_profit += reward
        self.hour += 1

        terminated = self.hour >= 24
        truncated = False

        return self._get_obs(), reward, terminated, truncated, {
            "profit": self.total_profit
        }


# --- TRAIN ---
if __name__ == "__main__":
    env = EnergyGridEnv()
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=50_000)

    # --- TEST ---
    obs, _ = env.reset()
    profits, battery, prices = [], [], []

    for _ in range(24):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        battery.append(obs[0])
        prices.append(obs[2])
        profits.append(info["profit"])

    plt.plot(battery, label="Battery")
    plt.plot(prices, label="Price")
    plt.title(f"Total Profit: ${profits[-1]:.2f}")
    plt.legend()
    plt.grid()
    plt.show()
