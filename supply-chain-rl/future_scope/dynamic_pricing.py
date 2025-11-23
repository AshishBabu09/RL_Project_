"""
dynamic_pricing.py

Simple dynamic pricing module. Pricing can be made RL-controllable.
Exposes a DynamicPricing class where `get_price(product, state)` returns current price.
"""

import numpy as np

class DynamicPricing:
    def __init__(self, base_prices, min_mult=0.5, max_mult=1.5):
        self.base_prices = np.array(base_prices)
        self.min_mult = min_mult
        self.max_mult = max_mult

    def get_price(self, multipliers=None):
        """
        multipliers: if provided, array of per-product multipliers; otherwise return base_prices
        """
        if multipliers is None:
            return self.base_prices
        else:
            multipliers = np.clip(multipliers, self.min_mult, self.max_mult)
            return self.base_prices * multipliers
