"""
networks.py

Actor and Critic networks for TD3.
Actor: outputs continuous action vector (tanh) mapped to action range.
Critic: Q-network that takes observation+action and outputs scalar Q-value.

Architectural constraints per paper:
- Two hidden layers with sizes [300, 400] (we'll use 300 then 400).
- ReLU activations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, max_action=1.0):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, 300)
        self.fc2 = nn.Linear(300, 400)
        self.fc3 = nn.Linear(400, act_dim)
        self.max_action = max_action

        # weight init (small)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, obs):
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        x = torch.tanh(self.fc3(x))
        return x * self.max_action

class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        # Q1 architecture
        self.q1_fc1 = nn.Linear(obs_dim + act_dim, 300)
        self.q1_fc2 = nn.Linear(300, 400)
        self.q1_fc3 = nn.Linear(400, 1)
        # Q2 architecture
        self.q2_fc1 = nn.Linear(obs_dim + act_dim, 300)
        self.q2_fc2 = nn.Linear(300, 400)
        self.q2_fc3 = nn.Linear(400, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, obs, act):
        xu = torch.cat([obs, act], dim=-1)
        # Q1
        x1 = F.relu(self.q1_fc1(xu))
        x1 = F.relu(self.q1_fc2(x1))
        q1 = self.q1_fc3(x1)
        # Q2
        x2 = F.relu(self.q2_fc1(xu))
        x2 = F.relu(self.q2_fc2(x2))
        q2 = self.q2_fc3(x2)
        return q1, q2

    def q1(self, obs, act):
        xu = torch.cat([obs, act], dim=-1)
        x1 = F.relu(self.q1_fc1(xu))
        x1 = F.relu(self.q1_fc2(x1))
        q1 = self.q1_fc3(x1)
        return q1
