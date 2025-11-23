"""
transport_delay_model.py

Implements random transport delays and a simple outstanding order queue.
This module defines a TransportDelay class that can be integrated into the environment:
- delays shipments for K days with probability p
- increases transport cost during strikes or delays
"""

import numpy as np
from collections import deque

class TransportDelayModel:
    def __init__(self, n_products, n_warehouses, max_delay=7, delay_prob=0.01, seed=0):
        self.n_products = n_products
        self.n_warehouses = n_warehouses
        self.max_delay = max_delay
        self.delay_prob = delay_prob
        self.rng = np.random.default_rng(seed)
        # queue of shipments: list of deques, queue[w] contains tuples (arrival_day, product_array)
        self.queues = [deque() for _ in range(n_warehouses)]

    def enqueue_shipment(self, day_idx, warehouse_idx, shipment_array):
        if self.rng.random() < self.delay_prob:
            delay = self.rng.integers(1, self.max_delay+1)
            arrival = day_idx + delay
        else:
            arrival = day_idx + 1
        self.queues[warehouse_idx].append((arrival, shipment_array.copy()))

    def deliver(self, day_idx):
        delivered = [np.zeros(self.n_products, dtype=float) for _ in range(self.n_warehouses)]
        for w in range(self.n_warehouses):
            while self.queues[w] and self.queues[w][0][0] <= day_idx:
                _, arr = self.queues[w].popleft()
                delivered[w] += arr
        return np.array(delivered)
