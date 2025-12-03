import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

if len(sys.argv) != 2:
    print("Usage: python3 ./CartPolePPO.py <Timesteps>")
    exit()


log_dir = "./logs/"
new_logger = configure(log_dir, ["csv"])

# Properties of CartPole:
# only 4 floats
# +1 reward per each time step
def make_env():
    env = gym.make("CartPole-v1")
    env = Monitor(env)
    return env

env = make_env()

model_path = "ppo-cartpole.zip"

# Hyperparmeters:
# 
# Learning Rate: 0.001 -> Very simple task at hand, so no need to slow the learning rate down
# Num Steps: 256 -> CartPole episodes are max 500 timesteps, this allows us to get a gool number of rollouts 
# Batch Size: 64 -> Gives fairly fast gradient update without too much noise
# Gamma: 0.99 -> Reward future states just as much. This encourages a policy that lasts a lot of timesteps
# GAE Lambda: 0.95 -> Default value, helps reduce bias/variance trade off
# ent_coeff: 0.1 -> Encourages a small amount of exploration, allows us to find a good policy faster
# clip_range: 0.3 -> Larger clip range allows a more aggressive policy update.
# vf_coef: 0.5 -> default value that stabilizes the critic
#
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=1e-3,
    n_steps=256,
    batch_size=64,
    n_epochs=5,
    gamma=0.99,
    gae_lambda=0.95,
    ent_coef=0.1,
    clip_range=0.3,
    vf_coef=0.5,
    seed=0,
    verbose=1
)

# Load the model if it already exists
if os.path.isfile(model_path):
    print(f"Found model file: {model_path}, loading...")
    model = PPO.load(model_path, env=env)
# Otherwise, train the model with given number of timesteps
else:
    print(f"No saved model found at {model_path}. Training a new one...")
    model.set_logger(new_logger)
    model.learn(total_timesteps=int(sys.argv[1]), progress_bar=True)
    model.save(model_path)
    log_path = log_dir+"progress.csv"
    if os.path.isfile(log_path):
        df = pd.read_csv(log_path)
    
        plt.figure(figsize=(12, 6))
    
        plt.subplot(2,2,1)
        plt.plot(df["rollout/ep_rew_mean"])
        plt.plot(df["rollout/ep_len_mean"])
        plt.xlabel("Rollouts")
        plt.ylabel("Average Episode Reward/Len")
    
        plt.subplot(2,2,2)
        plt.plot(df["train/approx_kl"])
        plt.xlabel("Rollouts")
        plt.ylabel("Approximate KL Divergance")
    
        plt.subplot(2,2,3)
        plt.plot(df["train/entropy_loss"])
        plt.xlabel("Rollouts")
        plt.ylabel("Entropy Loss")
    
        plt.subplot(2,2,4)
        plt.plot(df["train/clip_fraction"])
        plt.xlabel("Rollouts")
        plt.ylabel("Clip Fraction")
    
        plt.show()


# -----------------------------
# Test the trained agent with rendering
# -----------------------------
test_env = gym.make("CartPole-v1", render_mode="human")
obs, _ = test_env.reset()
for _ in range(2000):
    action, _ = model.predict(obs)
    obs, reward, terminated, truncated, info = test_env.step(action)
    if terminated or truncated:
        obs, _ = test_env.reset()

test_env.close()
