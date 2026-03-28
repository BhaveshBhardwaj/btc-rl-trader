import gymnasium as gym
from stable_baselines3 import PPO
import os
import torch

# 1. SETUP: Check if your RTX 4050 is detected
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Training on: {device.upper()}") 
# (On your RTX 4050, this should print 'CUDA')

# 2. CREATE ENVIRONMENT
# We use 'LunarLander-v2'. 
# render_mode=None during training makes it faster (we don't need to see it yet)
env = gym.make("LunarLander-v3", render_mode=None)

# 3. DEFINE THE MODEL
# MlpPolicy = Multi-Layer Perceptron (simple neural network)
# verbose=1 allows us to see the progress log
model = PPO("MlpPolicy", env, verbose=1, device=device)

# 4. TRAIN THE MODEL
# 100,000 timesteps is usually enough for LunarLander to get decent.
# This might take 2-5 minutes on your GPU.
# print("Starting training... (this may take a few minutes)")
# model.learn(total_timesteps=100000)
# print("Training finished!")

# 5. SAVE THE MODEL
model_path = "lunar_lander_model"
# model.save(model_path)
# print(f"Model saved to {model_path}.zip")

# --- TESTING SECTION ---

# 6. RELOAD FOR VISUALIZATION
# We recreate the environment with render_mode='human' so we can watch it play
del model # remove the old model from memory
env.close()

test_env = gym.make("LunarLander-v3", render_mode="human")
model = PPO.load(model_path)

print("Starting test run... Press Ctrl+C in terminal to stop.")

obs, _ = test_env.reset()
for i in range(20000):
    # The model predicts the best action based on the current observation
    action, _states = model.predict(obs, deterministic=True)
    
    # Take the action in the environment
    obs, reward, terminated, truncated, info = test_env.step(action)
    
    # If the game ends (crash or land), reset it
    if terminated or truncated:
        obs, _ = test_env.reset()

test_env.close()