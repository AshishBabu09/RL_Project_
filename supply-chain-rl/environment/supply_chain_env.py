"""
supply_chain_env.py
Gym-compatible multi-echelon supply chain environment.

State includes:
 - factory_stock (n_products)
 - warehouse_stock (n_warehouses, n_products) flattened
 - demand_history (last K days) flattened
 - timestep (scalar normalized)
 - optional disruption flags

Action:
 - continuous vector:
   [production_per_product (n_p), shipments_per_product_per_warehouse (n_p * n_w)]
 Actions are in [0,1] and scaled internally by capacities.

Reward is:
  revenue - production_cost - holding_cost - transport_cost - stockout_penalty

This environment is vectorized for single-agent RL (not batched).
"""


import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .demand_models import DemandStream
from .disruptions import DisruptionGenerator
# Integrate dynamic pricing and transport delay
from future_scope.dynamic_pricing import DynamicPricing
from future_scope.transport_delay_model import TransportDelayModel

class SupplyChainEnv(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self,
                 demand_array,
                 n_products=2,
                 n_warehouses=3,
                 demand_history=7,
                 max_factory_capacity=1000,
                 max_warehouse_capacity=500,
                 price_per_product=None,
                 production_cost_per_unit=None,
                 holding_cost_per_unit=None,
                 transport_cost_per_unit_per_km=0.01,
                 stockout_penalty_per_unit=5.0,
                 warehouse_distances=None,
                 seed=0,
                 enable_dynamic_pricing=False,
                 enable_transport_delay=False,
                 enable_disruptions=True):
        super().__init__()
        self.n_products = n_products
        self.n_warehouses = n_warehouses
        self.demand_history = demand_history
        self.max_factory_capacity = max_factory_capacity
        self.max_warehouse_capacity = max_warehouse_capacity
        self.enable_disruptions = enable_disruptions
        self.base_price_per_product = np.array(price_per_product if price_per_product is not None
                                               else [10.0]*n_products)
        self.price_per_product = self.base_price_per_product.copy()
        # Dynamic pricing
        self.enable_dynamic_pricing = enable_dynamic_pricing
        if self.enable_dynamic_pricing:
            self.dynamic_pricing = DynamicPricing(self.base_price_per_product)
        # Transport delay
        self.enable_transport_delay = enable_transport_delay
        if self.enable_transport_delay:
            self.transport_delay_model = TransportDelayModel(n_products, n_warehouses, seed=seed)
        self.production_cost_per_unit = np.array(production_cost_per_unit if production_cost_per_unit is not None
                                                 else [3.0]*n_products)
        self.holding_cost_per_unit = np.array(holding_cost_per_unit if holding_cost_per_unit is not None
                                              else [0.1]*n_products)
        self.transport_cost_per_unit_per_km = transport_cost_per_unit_per_km
        self.stockout_penalty_per_unit = stockout_penalty_per_unit

        if warehouse_distances is None:
            # just a symmetric dummy distance per warehouse (km)
            self.warehouse_distances = np.linspace(10, 100, n_warehouses)
        else:
            self.warehouse_distances = np.array(warehouse_distances)

        # demand stream
        self.demand_stream = DemandStream(demand_array)
        self.disruption_gen = DisruptionGenerator(days=demand_array.shape[0], seed=seed)

        # observation: factory_stock (n_p) + warehouses (n_w * n_p) + demand_history (demand_history * n_p * n_w) + timestep + 3 disruption flags
        obs_len = n_products + n_warehouses * n_products + (demand_history * n_products * n_warehouses) + 1 + 3
        self.observation_space = spaces.Box(low=0.0, high=1e6, shape=(obs_len,), dtype=np.float32)

        # action: [production per product] + [shipments per product per warehouse] + [dynamic pricing multipliers]
        act_len = n_products + (n_products * n_warehouses)
        if self.enable_dynamic_pricing:
            act_len += n_products  # pricing multipliers per product
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(act_len,), dtype=np.float32)

        self.seed(seed)
        self.reset()

    def seed(self, s):
        self.np_random = np.random.default_rng(s)

    def reset(self):
        # stocks
        # Initialize with buffer stock to avoid immediate stockouts
        self.factory_stock = np.full(self.n_products, 200.0, dtype=float)
        self.warehouse_stock = np.full((self.n_warehouses, self.n_products), 100.0, dtype=float)
        # demand history buffer stored as (demand_history, n_warehouses, n_products)
        self.d_hist = np.zeros((self.demand_history, self.n_warehouses, self.n_products), dtype=float)
        # reset streams
        self.demand_stream.reset()
        self.disruption_idx = 0
        self.timestep = 0
        self.disruption_history = []
        # warm fill demand history with first days
        for i in range(self.demand_history):
            # demand_stream.step() returns (n_products, n_warehouses)
            # store transposed to (n_warehouses, n_products)
            self.d_hist[i] = self.demand_stream.step().T
            self.disruption_idx += 1
            self.timestep += 1
        return self._get_obs()

    def _get_obs(self):
        # normalize some fields (we keep raw numeric values but RL will learn scaling)
        obs = []
        obs.extend(self.factory_stock.tolist())
        obs.extend(self.warehouse_stock.flatten().tolist())
        obs.extend(self.d_hist.flatten().tolist())
        # timestep normalized
        obs.append(self.timestep)
        # 3 disruption flags
        if self.enable_disruptions:
            dis = self.disruption_gen.sample(self.disruption_idx)
            supplier_delay_flag = dis.get('severity', 0.0) if dis.get('supplier_delay', False) else 0.0
            demand_spike_flag = dis.get('demand_spike_factor', 1.0) - 1.0 if dis.get('demand_spike', False) else 0.0
            transport_issue_flag = dis.get('transport_severity', 0.0) if dis.get('transport_issue', False) else 0.0
        else:
            supplier_delay_flag = 0.0
            demand_spike_flag = 0.0
            transport_issue_flag = 0.0
        obs.extend([supplier_delay_flag, demand_spike_flag, transport_issue_flag])
        return np.array(obs, dtype=np.float32)

    def _apply_action(self, action):
        """
        action: vector of length n_products + n_products*n_warehouses (+ n_products for pricing if enabled)
        returns scaled production, shipments, and pricing multipliers
        """
        # map [-1,1] to [0,1] for production and shipments
        prod_end = self.n_products
        ship_end = prod_end + self.n_products * self.n_warehouses
        frac = np.clip((action[:ship_end] + 1.0) / 2.0, 0.0, 1.0)
        prod_frac = frac[:self.n_products]
        shipment_frac = frac[self.n_products:].reshape(self.n_products, self.n_warehouses)

        # production amounts limited by factory capacity minus current factory stock
        max_producible = np.maximum(self.max_factory_capacity - self.factory_stock, 0.0)
        production = prod_frac * max_producible

        # shipments: for each product, distribute from factory to warehouses but limited by factory stock after production
        shipments = np.zeros((self.n_products, self.n_warehouses), dtype=float)
        for p in range(self.n_products):
            # desired shipments per warehouse
            desired = shipment_frac[p] * self.max_warehouse_capacity
            # cap by warehouse free capacity
            free_caps = np.maximum(self.max_warehouse_capacity - self.warehouse_stock[:, p], 0.0)
            cap_limited = np.minimum(desired, free_caps)
            # cap by available factory stock (we will allocate proportionally)
            avail = self.factory_stock[p] + production[p]
            total_desired = cap_limited.sum()
            if total_desired > 0:
                scale = min(1.0, avail / (total_desired + 1e-8))
                cap_limited *= scale
            shipments[p] = cap_limited

        # dynamic pricing multipliers
        pricing_mult = None
        if self.enable_dynamic_pricing:
            pricing_mult = np.clip((action[ship_end:ship_end+self.n_products] + 1.0) / 2.0, 0.5, 1.5)
        return production, shipments, pricing_mult

    def step(self, action):
        """
        1. Interpret action -> production + shipments (+ pricing)
        2. Update stocks
        3. Shipments may be delayed (transport delay)
        4. Observe demand and fulfill from warehouses (FIFO)
        5. Compute reward components
        6. Advance demand history and timestep
        """
        production, shipments, pricing_mult = self._apply_action(action)
        # Dynamic pricing: update price_per_product
        if self.enable_dynamic_pricing and pricing_mult is not None:
            self.price_per_product = self.dynamic_pricing.get_price(pricing_mult)
        else:
            self.price_per_product = self.base_price_per_product.copy()

        # add production to factory stock
        self.factory_stock += production

        # Shipments: either instant or delayed
        arrivals = np.zeros((self.n_warehouses, self.n_products), dtype=float)
        if self.enable_transport_delay:
            # Deduct from factory, enqueue to transport delay model
            for p in range(self.n_products):
                shipped_total = shipments[p].sum()
                available = min(self.factory_stock[p], shipped_total)
                factor = available / (shipped_total + 1e-8) if shipped_total > 0 else 0.0
                actual_ship = shipments[p] * factor
                self.factory_stock[p] -= actual_ship.sum()
                for w in range(self.n_warehouses):
                    self.transport_delay_model.enqueue_shipment(self.timestep, w, np.array([actual_ship[w] if i == p else 0.0 for i in range(self.n_products)]))
            # Deliver any shipments that have arrived
            arrivals = self.transport_delay_model.deliver(self.timestep)
            self.warehouse_stock += arrivals
        else:
            # move shipments from factory to warehouses (deduct from factory; add to warehouses)
            for p in range(self.n_products):
                shipped_total = shipments[p].sum()
                available = min(self.factory_stock[p], shipped_total)
                factor = available / (shipped_total + 1e-8) if shipped_total > 0 else 0.0
                actual_ship = shipments[p] * factor
                self.factory_stock[p] -= actual_ship.sum()
                self.warehouse_stock[:, p] += actual_ship
                # Track immediate arrivals (no delay)
                arrivals[:, p] += actual_ship

        # observe demand at this timestep
        raw_demand = self.demand_stream.step()  # (n_products, n_warehouses)
        demand = raw_demand.T                   # (n_warehouses, n_products)
        self.disruption_idx += 1
        # fulfillment: for each warehouse and product, serve demand from warehouse stock
        fulfilled = np.minimum(self.warehouse_stock, demand)
        unfilled = demand - fulfilled
        self.warehouse_stock -= fulfilled

        # compute reward components
        revenue = np.sum(fulfilled * self.price_per_product.reshape(1, -1))
        production_cost = np.sum(production * self.production_cost_per_unit)
        holding_cost = np.sum(self.warehouse_stock * self.holding_cost_per_unit.reshape(1, -1))
        # transport cost approximate: shipped units * distance * per_km cost
        transport_cost = 0.0
        for w in range(self.n_warehouses):
            dist = self.warehouse_distances[w]
            if self.enable_transport_delay:
                # Use arrivals for cost calculation
                transport_cost += dist * self.transport_cost_per_unit_per_km * (arrivals[w].sum())
            else:
                transport_cost += dist * self.transport_cost_per_unit_per_km * (shipments[:, w].sum())
        stockout_penalty = np.sum(unfilled) * self.stockout_penalty_per_unit

        reward = revenue - production_cost - holding_cost - transport_cost - stockout_penalty
        # Scale reward to stabilize TD3 training
        reward = reward / 100.0

        # prepare next state
        # shift demand history and append today's demand
        self.d_hist = np.roll(self.d_hist, shift=-1, axis=0)
        self.d_hist[-1] = demand
        self.timestep += 1

        # non-episodic by default — provide info; user may decide termination
        done = False
        info = {
            "revenue": revenue,
            "production_cost": production_cost,
            "holding_cost": holding_cost,
            "transport_cost": transport_cost,
            "stockout_penalty": stockout_penalty,
            "fulfilled_total": fulfilled.sum(),
            "unfilled_total": unfilled.sum()
        }
        return self._get_obs(), reward, done, info

    def render(self, mode='human'):
        print(f"t={self.timestep} factory_stock={self.factory_stock} warehouses={self.warehouse_stock.sum(axis=0)}")
