"""
stochastic_demand_env.py

An environment wrapper that adds sudden demand shocks and trend changes to the base environment.
It wraps the existing SupplyChainEnv by modifying the underlying demand stream or inserting shocks.
"""

import numpy as np

class StochasticDemandWrapper:
    def __init__(self, base_env, shock_prob=0.001, shock_scale=2.0, trend_change_prob=0.0005):
        self.env = base_env
        self.shock_prob = shock_prob
        self.shock_scale = shock_scale
        self.trend_change_prob = trend_change_prob
        self.rng = np.random.default_rng(1234)

    def reset(self):
        return self.env.reset()

    def step(self, action):
        # with probability insert a shock by directly modifying the demand stream at next index
        if self.rng.random() < self.shock_prob:
            # scale upcoming demand in demand stream
            # naive operation: multiply next few days
            # This assumes access to env.demand_stream internal array
            idx = self.env.demand_stream.cursor
            end = min(idx + 7, self.env.demand_stream.days)
            self.env.demand_stream.demand[idx:end] *= self.shock_scale
        return self.env.step(action)

    def __getattr__(self, name):
        return getattr(self.env, name)
