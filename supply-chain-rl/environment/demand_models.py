"""
demand_models.py
Helper wrappers for demand series. Provides a DemandStream class that can be
used by the environment to fetch per-timestep demand for all products and warehouses.
"""

import numpy as np

class DemandStream:
    def __init__(self, demand_array):
        """
        demand_array: shape (days, n_products, n_warehouses), ints
        """
        self.demand = demand_array
        self.days = demand_array.shape[0]
        self.cursor = 0

    def reset(self):
        self.cursor = 0

    def step(self):
        if self.cursor >= self.days:
            # wrap or stay at last day
            return self.demand[-1]
        d = self.demand[self.cursor]
        self.cursor += 1
        return d

    def get_at(self, idx):
        return self.demand[idx % self.days]
