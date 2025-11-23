"""
td3_agent.py
TD3 implementation (PyTorch) with:
- two critics
- one actor
- target networks
- policy noise and clipping
- delayed policy updates
- polyak averaging (tau)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy

from .networks import Actor, Critic

class TD3Agent:
    def __init__(self, obs_dim, act_dim, max_action=1.0,
                 actor_lr=1e-3, critic_lr=1e-3, gamma=0.99, tau=0.005,
                 policy_noise=0.2, noise_clip=0.5, policy_delay=2, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.actor = Actor(obs_dim, act_dim, max_action).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)

        self.critic = Critic(obs_dim, act_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.total_it = 0

    def select_action(self, obs, noise=0.0):
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        act = self.actor(obs_t).cpu().data.numpy().flatten()
        if noise != 0.0:
            act = act + np.random.normal(0, noise, size=act.shape)
        return np.clip(act, -self.max_action, self.max_action)

    def train(self, replay_buffer, batch_size=256):
        self.total_it += 1
        data = replay_buffer.sample_batch(batch_size)
        obs = torch.FloatTensor(data['obs']).to(self.device)
        acts = torch.FloatTensor(data['acts']).to(self.device)
        rews = torch.FloatTensor(data['rews']).unsqueeze(1).to(self.device)
        next_obs = torch.FloatTensor(data['next_obs']).to(self.device)
        done = torch.FloatTensor(data['done']).unsqueeze(1).to(self.device)

        # select action according to target policy with clipped noise
        with torch.no_grad():
            noise = (torch.randn_like(acts) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_obs) + noise).clamp(-self.max_action, self.max_action)

            # compute target Q value
            target_q1, target_q2 = self.critic_target(next_obs, next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q = rews + (1.0 - done) * self.gamma * target_q

        # current Q estimates
        current_q1, current_q2 = self.critic(obs, acts)
        critic_loss = nn.MSELoss()(current_q1, target_q) + nn.MSELoss()(current_q2, target_q)

        # optimize critics
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # delayed policy updates
        if self.total_it % self.policy_delay == 0:
            # actor loss
            actor_loss = -self.critic.q1(obs, self.actor(obs)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # polyak averaging update of target networks
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item() if (self.total_it % self.policy_delay == 0) else None
        }

    def save(self, filename):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict()
        }, filename)

    def load(self, filename):
        checkpoint = torch.load(filename, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
