import gymnasium as gym
from stable_baselines3 import PPO
import os
import torch

# 1. SETUP
# Verify we are using the GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Training on: {device.upper()}") 

# 2. CREATE ENVIRONMENT
# CarRacing-v2 is the environment. 
# continuous=True means steering is -1.0 to +1.0 (not just Left/Right)
print("Creating environment...")
env = gym.make("CarRacing-v3", continuous=True, render_mode=None)

# 3. DEFINE THE MODEL
# Key Change: We use "CnnPolicy" instead of "MlpPolicy".
# CNNs (Convolutional Neural Networks) are used for processing images.
# We increase the learning_rate slightly to speed up initial learning.
model = PPO("CnnPolicy", env, verbose=1, device=device, learning_rate=0.0003)

# 4. TRAIN THE MODEL
# We need more steps for image-based learning. 
# 200,000 is a "short" run for pixel games, but enough to see it learn to drive straight.
# For a pro driver, you might eventually need 1M+ steps.
print("Starting training... (This will take 10-15 mins on RTX 4050)")
model.learn(total_timesteps=200000)
print("Training finished!")

# 5. SAVE
model_path = "carracing_model"
model.save(model_path)
print(f"Model saved to {model_path}.zip")

# --- TESTING SECTION ---

# 6. WATCH IT DRIVE
del model
env.close()

# Re-open with human rendering to watch
test_env = gym.make("CarRacing-v3", continuous=True, render_mode="human")
model = PPO.load(model_path)

print("Starting test drive... Press Ctrl+C to stop.")

obs, _ = test_env.reset()
while True:
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = test_env.step(action)
    
    # If the car crashes or finishes, reset
    if terminated or truncated:
        obs, _ = test_env.reset()