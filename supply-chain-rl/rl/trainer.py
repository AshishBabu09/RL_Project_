"""
trainer.py
Training pipeline that ties environment, replay buffer, and TD3 agent together.

Training protocol:
 - Warm-up with random actions for `start_steps`
 - Then select actions from policy + exploration noise
 - Store transitions in replay buffer and call agent.train()
 - Log scalar metrics and save models periodically
 - Generates training reward curves
"""

import os
import time
import numpy as np
from tqdm import trange
import torch

from .replay_buffer import ReplayBuffer
from .td3_agent import TD3Agent

class Trainer:
    def __init__(self, env, cfg):
        self.env = env
        self.cfg = cfg
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        self.agent = TD3Agent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            max_action=1.0,
            actor_lr=float(cfg['training']['actor_lr']),
            critic_lr=float(cfg['training']['critic_lr']),
            gamma=float(cfg['training']['gamma']),
            tau=float(cfg['training']['tau']),
            policy_noise=float(cfg['training']['policy_noise']),
            noise_clip=float(cfg['training']['noise_clip']),
            policy_delay=int(cfg['training']['policy_delay'])
        )
        self.replay_size = 1_000_000
        self.replay_buffer = ReplayBuffer(obs_dim, act_dim, size=self.replay_size)
        self.total_steps = cfg['training']['total_steps']
        self.start_steps = cfg['training']['start_steps']
        self.batch_size = cfg['training']['batch_size']
        self.save_freq = cfg['logging']['save_freq_steps']
        self.model_dir = cfg['logging']['model_dir']
        os.makedirs(self.model_dir, exist_ok=True)
        self.results_dir = cfg['logging']['results_dir']
        os.makedirs(self.results_dir, exist_ok=True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def run(self):
        obs = self.env.reset()
        episode_reward = 0.0
        episode_steps = 0
        episode = 0
        rewards = []
        start_time = time.time()
        for t in trange(1, self.total_steps + 1):
            if t < self.start_steps:
                action = self.env.action_space.sample()
            else:
                action = self.agent.select_action(obs, noise=0.1)

            next_obs, reward, done, info = self.env.step(action)
            self.replay_buffer.store(obs, action, reward, next_obs, float(done))
            obs = next_obs
            episode_reward += reward
            episode_steps += 1

            if t >= self.start_steps:
                train_info = self.agent.train(self.replay_buffer, batch_size=self.batch_size)

            # For this environment, we won't set done; but implement artificial episode boundaries for logging
            if episode_steps >= 365:  # log by-year episodes (approx.)
                rewards.append(episode_reward)
                # reset episode
                obs = self.env.reset()
                episode_reward = 0.0
                episode_steps = 0
                episode += 1

            # periodic save
            if t % self.save_freq == 0:
                path = os.path.join(self.model_dir, f"td3_step_{t}.pt")
                self.agent.save(path)

        total_time = time.time() - start_time
        # final save
        final_path = os.path.join(self.model_dir, "td3_latest.pt")
        self.agent.save(final_path)
        return {
            "rewards": rewards,
            "total_time": total_time,
            "final_model": final_path
        }
