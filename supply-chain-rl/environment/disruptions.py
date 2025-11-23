"""
disruptions.py
Lightweight disruption model: sets disruption flags that the main environment consumes.
Used for future scope. Basic random supplier delays or strike flags.
"""

import numpy as np

class DisruptionGenerator:
    def __init__(self, days, seed=0, disruption_prob=0.001):
        self.days = days
        self.rng = np.random.default_rng(seed)
        self.disruption_prob = disruption_prob

    def sample(self, day_idx):
        # returns dict of flags; currently single flag supplier_delay (bool)
        if self.rng.random() < self.disruption_prob:
            # severity scale 0-1
            return {"supplier_delay": True, "severity": self.rng.uniform(0.2, 1.0)}
        else:
            return {"supplier_delay": False, "severity": 0.0}
