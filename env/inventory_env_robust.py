import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ENV_CONFIG


class DemandDistribution(Enum):
    NORMAL = "normal"
    POISSON = "poisson"
    UNIFORM = "uniform"
    SEASONAL = "seasonal"
    SPIKE = "spike"


@dataclass
class InventoryState:
    period: int
    review_interval: int
    lead_time: int
    demand: float
    inventory: float
    backlog: float
    order_sum: float
    demand_history: List[float]
    lead_time_history: List[int]
    
    def to_dict(self) -> Dict:
        return {
            'period': self.period,
            'review_interval': self.review_interval,
            'lead_time': self.lead_time,
            'demand': self.demand,
            'inventory': self.inventory,
            'backlog': self.backlog,
            'order_sum': self.order_sum,
        }


class InventoryEnvironmentRobust:
    
    def __init__(self,
                 seed: int = 42,
                 demand_dist: str = "normal",
                 demand_params: Dict = None,
                 lead_time_min: int = None,
                 lead_time_max: int = None,
                 holding_cost: float = None,
                 stockout_cost: float = None,
                 planning_horizon: int = None,
                 review_periods: List[int] = None):
        
        self.seed = seed
        self.demand_dist = demand_dist
        self.demand_params = demand_params or {}
        
        self.lead_time_min = lead_time_min or ENV_CONFIG['lead_time_min']
        self.lead_time_max = lead_time_max or ENV_CONFIG['lead_time_max']
        self.holding_cost = holding_cost or ENV_CONFIG['holding_cost']
        self.stockout_cost = stockout_cost or ENV_CONFIG['stockout_cost']
        self.planning_horizon = planning_horizon or ENV_CONFIG['planning_horizon']
        self.review_periods = review_periods or ENV_CONFIG['review_periods']
        
        self.history_demand_len = ENV_CONFIG['history_demand_len']
        self.history_vlt_len = ENV_CONFIG['history_vlt_len']
        
        self.max_lead = self.lead_time_max + 1
        
        self.rng = None
        self.period = 0
        self.inventory = 0.0
        self.backlog = 0.0
        self.order = None
        
        self.demand_sequence = None
        self.lead_time_sequence = None
        self.review_interval_sequence = None
        
        self.demand_history = []
        self.lead_time_history = []
        
        self.total_cost = 0.0
        self.step_count = 0
        
        self.reset(seed)
    
    def reset(self, seed: Optional[int] = None) -> InventoryState:
        if seed is not None:
            self.seed = seed
        
        self.rng = np.random.RandomState(self.seed)
        self.period = 0
        self.inventory = 0.0
        self.backlog = 0.0
        self.order = np.zeros(self.max_lead)
        
        self.demand_history = []
        self.lead_time_history = []
        self.total_cost = 0.0
        self.step_count = 0
        
        self._generate_sequences()
        self._generate_review_sequence()
        
        return self._get_state()
    
    def _generate_sequences(self):
        total_periods = self.planning_horizon + self.history_demand_len + 20
        
        if self.demand_dist == "normal":
            mean = self.demand_params.get('mean', ENV_CONFIG['demand_mean'])
            std = self.demand_params.get('std', ENV_CONFIG['demand_std'])
            self.demand_sequence = np.round(
                self.rng.normal(mean, std, total_periods)
            ).astype(float)
            self.demand_sequence = np.clip(
                self.demand_sequence,
                self.demand_params.get('min', ENV_CONFIG['demand_min']),
                self.demand_params.get('max', ENV_CONFIG['demand_max'])
            )
            self._distribution_info = f"Normal({mean}, {std})"
        
        elif self.demand_dist == "poisson":
            lam = self.demand_params.get('lambda', 20)
            self.demand_sequence = self.rng.poisson(lam, total_periods).astype(float)
            self._distribution_info = f"Poisson(λ={lam})"
        
        elif self.demand_dist == "uniform":
            min_val = self.demand_params.get('min', 10)
            max_val = self.demand_params.get('max', 35)
            self.demand_sequence = np.round(self.rng.uniform(min_val, max_val, total_periods)).astype(int)
            self._distribution_info = f"Uniform({min_val}, {max_val})"
        
        elif self.demand_dist == "seasonal":
            base = self.demand_params.get('base', 20)
            amplitude = self.demand_params.get('amplitude', 10)
            period = self.demand_params.get('period', 12)
            
            t = np.arange(total_periods)
            seasonal = amplitude * np.sin(2 * np.pi * t / period)
            noise = self.rng.normal(0, 2, total_periods)
            self.demand_sequence = np.round(base + seasonal + noise).astype(int)
            self.demand_sequence = np.maximum(self.demand_sequence, 0)
            self._distribution_info = f"Seasonal(base={base}, amplitude={amplitude}, period={period})"
        
        elif self.demand_dist == "spike":
            mean = self.demand_params.get('mean', 20)
            std = self.demand_params.get('std', 5)
            spike_prob = self.demand_params.get('spike_prob', 0.1)
            spike_multiplier = self.demand_params.get('spike_multiplier', 3)
            
            self.demand_sequence = self.rng.normal(mean, std, total_periods)
            
            spike_count = int(total_periods * spike_prob)
            spike_periods = self.rng.choice(total_periods, spike_count, replace=False)
            self.demand_sequence[spike_periods] *= spike_multiplier
            self.demand_sequence = np.round(self.demand_sequence).astype(int)
            self.demand_sequence = np.maximum(self.demand_sequence, 0)
            self._distribution_info = f"Spike(mean={mean}, spike_prob={spike_prob}, multiplier={spike_multiplier})"
        
        else:
            raise ValueError(f"Unknown demand distribution: {self.demand_dist}")
        
        self.lead_time_sequence = self.rng.randint(
            self.lead_time_min,
            self.lead_time_max + 1,
            self.planning_horizon + self.history_vlt_len + self.lead_time_max + 10
        )
        
        self.demand_history = list(self.demand_sequence[:self.history_demand_len])
        self.lead_time_history = list(self.lead_time_sequence[:self.history_vlt_len])
    
    def _generate_review_sequence(self):
        self.review_interval_sequence = []
        while len(self.review_interval_sequence) < self.planning_horizon + 20:
            self.review_interval_sequence.extend(self.review_periods)
        self.review_interval_sequence = self.review_interval_sequence[:self.planning_horizon + 20]
    
    def _get_demand_time_step(self, action_step: int) -> int:
        res = 0
        for i in range(min(action_step, len(self.review_interval_sequence))):
            res += self.review_interval_sequence[i]
        return res + 1
    
    def _get_state(self) -> InventoryState:
        demand_idx = self._get_demand_time_step(self.step_count) - 1
        demand_idx = min(demand_idx, len(self.demand_sequence) - 1)
        
        lead_time_idx = min(self.step_count + self.history_vlt_len, len(self.lead_time_sequence) - 1)
        review_idx = min(self.step_count, len(self.review_interval_sequence) - 1)
        
        return InventoryState(
            period=int(self.period),
            review_interval=int(self.review_interval_sequence[review_idx]),
            lead_time=int(self.lead_time_sequence[lead_time_idx]),
            demand=float(self.demand_sequence[demand_idx]) if demand_idx < len(self.demand_sequence) else 0.0,
            inventory=float(self.inventory),
            backlog=float(self.backlog),
            order_sum=float(np.sum(self.order)),
            demand_history=[float(x) for x in self.demand_history.copy()],
            lead_time_history=[int(x) for x in self.lead_time_history.copy()]
        )
    
    def step(self, action: float) -> Tuple[InventoryState, float, bool, Dict]:
        action = max(0, int(action))
        
        review_idx = min(self.step_count, len(self.review_interval_sequence) - 1)
        lead_time_idx = min(self.step_count + self.history_vlt_len, len(self.lead_time_sequence) - 1)
        
        review_interval = self.review_interval_sequence[review_idx]
        demand_time_step = self._get_demand_time_step(self.step_count)
        
        period_cost = 0.0
        period_holding_cost = 0.0
        period_stockout_cost = 0.0
        
        for j in range(review_interval):
            demand_idx = demand_time_step + j - 1
            if demand_idx < len(self.demand_sequence):
                demand = self.demand_sequence[demand_idx] + self.backlog
            else:
                demand = self.backlog
            
            sellable = self.inventory + self.order[0]
            sales = min(demand, sellable)
            
            self.inventory = sellable - sales
            self.backlog = max(demand - sales, 0)
            
            self.order = np.concatenate([self.order[1:], np.zeros(1)])
            
            if j == 0:
                lead_time = int(self.lead_time_sequence[lead_time_idx])
                if lead_time < len(self.order):
                    self.order[lead_time] += action
            
            if demand_idx < len(self.demand_sequence):
                self.demand_history.append(float(self.demand_sequence[demand_idx]))
            
            day_holding_cost = self.holding_cost * self.inventory
            day_stockout_cost = self.stockout_cost * self.backlog
            period_holding_cost += day_holding_cost
            period_stockout_cost += day_stockout_cost
        
        period_cost = -(period_holding_cost + period_stockout_cost)
        self.total_cost += period_cost
        
        self.lead_time_history.append(int(self.lead_time_sequence[lead_time_idx]))
        self.step_count += 1
        self.period += review_interval
        
        done = self.step_count >= self.planning_horizon
        
        if done:
            next_state = None
        else:
            next_state = self._get_state()
        
        optimal_action, optimal_S = self.get_optimal_action()
        
        info = {
            'period_cost': period_cost,
            'period_holding_cost': period_holding_cost,
            'period_stockout_cost': period_stockout_cost,
            'total_cost': self.total_cost,
            'optimal_action': optimal_action,
            'optimal_S': optimal_S,
        }
        
        return next_state, period_cost, done, info
    
    def get_optimal_action(self) -> Tuple[float, float]:
        B = self.stockout_cost
        H = self.holding_cost
        
        current_step = self.step_count
        lead_time_idx = min(current_step + self.history_vlt_len, len(self.lead_time_sequence) - 1)
        
        current_lead_time = int(self.lead_time_sequence[lead_time_idx])
        v_m = self._get_demand_time_step(current_step) + current_lead_time
        
        next_lead_time_idx = current_step + 1 + self.history_vlt_len
        if next_lead_time_idx < len(self.lead_time_sequence):
            next_lead_time = int(self.lead_time_sequence[next_lead_time_idx])
            v_m_1 = self._get_demand_time_step(current_step + 1) + next_lead_time + 1
        else:
            v_m_1 = v_m + current_lead_time + 1
        
        coverage = int(B * (v_m_1 - v_m) / (B + H))
        coverage = max(1, coverage)
        
        if v_m < len(self.demand_sequence) and v_m + coverage < len(self.demand_sequence):
            S = np.sum(self.demand_sequence[v_m : v_m + coverage])
        else:
            S = np.mean(self.demand_history[-20:]) if self.demand_history else 20
            S *= coverage
        
        I_L = self.inventory - self.backlog
        
        for t in range(min(current_lead_time, len(self.demand_sequence) - self._get_demand_time_step(current_step))):
            demand_idx = self._get_demand_time_step(current_step) + t - 1
            if demand_idx < len(self.demand_sequence):
                I_L -= self.demand_sequence[demand_idx]
        
        I_L += np.sum(self.order)
        
        if I_L < S:
            optimal_action = S - I_L
        else:
            optimal_action = 0
        
        return float(optimal_action), float(S)
    
    def get_distribution_info(self) -> str:
        return self._distribution_info


if __name__ == "__main__":
    print("Testing robustness environment...")
    
    distributions = [
        ("normal", {"mean": 20.13, "std": 5.6}),
        ("poisson", {"lambda": 20}),
        ("uniform", {"min": 10, "max": 35}),
        ("seasonal", {"base": 20, "amplitude": 10, "period": 12}),
        ("spike", {"mean": 20, "std": 5, "spike_prob": 0.1, "spike_multiplier": 3}),
    ]
    
    for dist_name, params in distributions:
        print(f"\n{'='*50}")
        print(f"Testing distribution: {dist_name}")
        print(f"Parameters: {params}")
        
        env = InventoryEnvironmentRobust(
            seed=42,
            demand_dist=dist_name,
            demand_params=params
        )
        
        print(f"Distribution info: {env.get_distribution_info()}")
        
        state = env.reset()
        print(f"Initial demand history (first 10): {state.demand_history[:10]}")
        
        for i in range(3):
            optimal_action, _ = env.get_optimal_action()
            next_state, reward, done, info = env.step(optimal_action)
            print(f"  Step {i+1}: demand={next_state.demand:.1f}, optimal={optimal_action:.1f}")
            
            if done:
                break
        
        print(f"Total cost: {env.total_cost:.1f}")