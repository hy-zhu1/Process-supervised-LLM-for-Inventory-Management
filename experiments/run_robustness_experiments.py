import json
import numpy as np
from typing import Dict, List
from dataclasses import dataclass, asdict
from scipy import stats
import os
import sys
from tqdm import tqdm
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EXPERIMENT_CONFIG, TEST_DATA_DIR, DEEPSEEK_CONFIG, LOCAL_MODEL_CONFIG, ENV_CONFIG
from env.inventory_env_robust import InventoryEnvironmentRobust

from vllm import LLM, SamplingParams


OUTPUT_DIR = os.path.join(TEST_DATA_DIR, "robustness")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED_START = EXPERIMENT_CONFIG['test_seed_start']
SEED_END = EXPERIMENT_CONFIG['test_seed_end']

DEMAND_DISTRIBUTIONS = {
    "normal": {
        "demand_dist": "normal",
        "demand_params": {"mean": 20.13, "std": 5.6}
    },
    "poisson": {
        "demand_dist": "poisson", 
        "demand_params": {"lambda": 20}
    },
    "uniform": {
        "demand_dist": "uniform",
        "demand_params": {"min": 10, "max": 35}
    },
    "seasonal": {
        "demand_dist": "seasonal",
        "demand_params": {"base": 20, "amplitude": 10, "period": 12}
    },
    "spike": {
        "demand_dist": "spike",
        "demand_params": {"mean": 20, "std": 5, "spike_prob": 0.1, "spike_multiplier": 3}
    }
}

MODEL_DIR = ""
LORA_DIR = ""

TENSOR_PARALLEL_SIZE = 1
GPU_MEMORY_UTILIZATION = 0.9
MAX_MODEL_LEN = 4096
MAX_NEW_TOKENS = 512


AGENT_PROMPT_TEMPLATE = """
{{
    "BACKGROUND": "It's a supply chain simulation, where demand and lead time are random. During the inventory review periods, output replenishment numbers based on current inventory, backlog, demand, and orders in transit to minimise inventory holding costs and backlog costs.",
    "INVENTORY_STATUS": {{
        "Review_Interval": {review_interval},
        "Lead_Time": {lead_time},
        "Current_Demand": {demand},
        "Inventory": {inventory},
        "Backlog": {backlog},
        "Order_Sum": {order_sum}
    }},
    "INFORMATION": "{information}",
    "MEMORY": "History actions: {context}",
    "ATTENTION_Review_Interval": "Where Review Interval refers to the next inventory review time, for example, the current Review Interval: 2, which means that you will not be able to replenish the stock until 2 periods later, so you need to consider whether the current inventory can meet the next two periods.",
    "ATTENTION_Lead_Time": "Lead time: In supply chain management, the interval between the receipt of a purchase order by the supplier and the delivery of the goods to the purchaser is called lead time. For example, if the lead time is 2, i.e. two periods before the goods arrive at the warehouse.",
    "GOAL": "Minimize the cost, which is calculated as follows, Cost = backlog * {stockout_cost} + inventory * {holding_cost}. Stockout cost is {cost_ratio:.1f}x holding cost, so avoid stockouts is critical.",
    "STRATEGY": "Balance inventory holding costs vs stockout risks. Consider: 1. Predict the current lead time based on the historical lead time, consider how to meet future needs when there is uncertainty about lead time; 2. Consider the demand for future review cycles, which should be met by stockpiles for that period of time; 3. Maintain appropriate safety stock to buffer against demand and lead time variability; 4. Since stockout cost is 9x holding cost, prioritize avoiding stockouts.",
    "OUTPUT_RULE": "Please adhere strictly to the following JSON format for outputting replenishment decisions. All fields must be included, do not add any explanatory text outside JSON:",
    "OUTPUT_FORMAT": {{
        "THOUGHTS": "Step-by-step reasoning including: 1) Current inventory analysis, 2) Demand forecast, 3) Lead time and safety stock consideration, 4) Final decision (max 200 words)",
        "REPLENISHMENT": {{"order_num": "int"}}
    }}
}}
"""


@dataclass
class StepRecord:
    step: int
    action: float
    demand: float
    inventory: float
    backlog: float
    order_sum: float
    optimal_action: float
    period_cost: float
    period_holding_cost: float = 0.0
    period_stockout_cost: float = 0.0


@dataclass
class ExperimentResult:
    seed: int
    method: str
    distribution: str
    total_cost: float
    total_holding_cost: float = 0.0
    total_stockout_cost: float = 0.0
    stockout_count: int = 0
    stockout_rate: float = 0.0
    avg_inventory: float = 0.0
    service_level: float = 0.0
    trajectory: List[StepRecord] = None


class BaselineMethods:
    
    @staticmethod
    def s_S_policy(env, s: float = 30, S: float = 150) -> float:
        state = env._get_state()
        inventory_position = state.inventory - state.backlog + state.order_sum
        
        if inventory_position <= s:
            return max(0, S - inventory_position)
        return 0
    
    @staticmethod
    def newsvendor_policy(env) -> float:
        state = env._get_state()
        
        if len(state.demand_history) > 0:
            mean_demand = np.mean(state.demand_history[-20:])
            std_demand = np.std(state.demand_history[-20:]) if len(state.demand_history) >= 2 else 5
        else:
            mean_demand = 20
            std_demand = 5
        
        critical_ratio = env.stockout_cost / (env.holding_cost + env.stockout_cost)
        lead_time = state.lead_time
        
        mean_total = mean_demand * lead_time
        std_total = std_demand * np.sqrt(lead_time)
        
        optimal = mean_total + std_total * stats.norm.ppf(critical_ratio)
        inventory_position = state.inventory - state.backlog + state.order_sum
        
        return max(0, optimal - inventory_position)


class VLLMAgent:
    
    def __init__(self, model_dir, lora_dir=None, distribution_info: str = "Normal(20.13, 5.6)",
                 tensor_parallel_size=1, gpu_memory_utilization=0.9, max_model_len=4096, max_new_tokens=512):
        
        print(f"\n{'='*60}")
        print(f"Loading vLLM model: {model_dir}")
        if lora_dir:
            print(f"LoRA: {lora_dir}")
        print(f"Tensor Parallel: {tensor_parallel_size}")
        print(f"GPU Memory: {gpu_memory_utilization*100:.0f}%")
        print(f"{'='*60}\n")
        
        self.llm = LLM(
            model=model_dir,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=True,
            dtype="bfloat16",
            enforce_eager=True,
            enable_lora=True if lora_dir else False,
        )
        
        self.lora_request = None
        if lora_dir:
            from vllm.lora.request import LoRARequest
            self.lora_request = LoRARequest("lora_adapter", 1, lora_dir)
            print("✅ LoRA loaded successfully")
        
        self.sampling_params = SamplingParams(temperature=0.7, max_tokens=max_new_tokens)
        
        self.holding_cost = ENV_CONFIG.get('holding_cost', 1)
        self.stockout_cost = ENV_CONFIG.get('stockout_cost', 9)
        self.distribution_info = distribution_info
        
        print("✅ vLLM model loaded successfully\n")
    
    def build_prompt(self, state, action_history=None) -> str:
        if action_history:
            start_idx = max(0, len(action_history) - 10)
            context = ', '.join([f"step{start_idx+i+1}: order {a}" for i, a in enumerate(action_history[-10:])])
        else:
            context = "No previous actions in this episode"
        
        info = f"Demand follows {self.distribution_info}. Lead time follows discrete uniform distribution U[1, 8]."
        
        return AGENT_PROMPT_TEMPLATE.format(
            review_interval=int(state.review_interval),
            lead_time=int(state.lead_time),
            demand=int(state.demand),
            inventory=int(state.inventory),
            backlog=int(state.backlog),
            order_sum=int(state.order_sum),
            information=info,
            holding_cost=self.holding_cost,
            stockout_cost=self.stockout_cost,
            cost_ratio=self.stockout_cost / self.holding_cost,
            context=context
        )
    
    def batch_generate(self, prompts):
        outputs = self.llm.generate(prompts, self.sampling_params, lora_request=self.lora_request)
        return [output.outputs[0].text for output in outputs]
    
    def parse_decision(self, response: str) -> float:
        import re
        try:
            clean = response.replace("```json", "").replace("```", "").strip()
            result = json.loads(clean)
            if "REPLENISHMENT" in result:
                r = result["REPLENISHMENT"]
                if isinstance(r, dict) and "order_num" in r:
                    return float(r["order_num"])
            for key in ["order_num", "order", "ORDER"]:
                if key in result:
                    v = result[key]
                    return float(v["order_num"] if isinstance(v, dict) else v)
        except:
            m = re.search(r'"order_num"[:\s]+(\d+)', response)
            if m:
                return float(m.group(1))
            nums = re.findall(r'\b\d{2,4}\b', response)
            if nums:
                candidates = [int(n) for n in nums if 10 <= int(n) <= 500]
                if candidates:
                    return float(max(candidates))
        return 20.0


def run_traditional_method(dist_name: str, dist_config: Dict, method_name: str, method_func) -> List[ExperimentResult]:
    print(f"\n{'='*60}")
    print(f"Distribution: {dist_name}, Method: {method_name}")
    print(f"{'='*60}")
    
    results = load_results(dist_name, method_name)
    completed_seeds = {r.seed for r in results}
    
    for seed in tqdm(range(SEED_START, SEED_END), desc=f"{dist_name}/{method_name}"):
        if seed in completed_seeds:
            continue
        
        env = InventoryEnvironmentRobust(
            seed=seed,
            demand_dist=dist_config["demand_dist"],
            demand_params=dist_config["demand_params"]
        )
        state = env.reset()
        
        done = False
        stockout_count = 0
        inventory_sum = 0
        step_count = 0
        trajectory = []
        total_holding = 0.0
        total_stockout = 0.0
        
        while not done:
            action = method_func(env)
            state, cost, done, info = env.step(action)
            
            total_holding += info.get('period_holding_cost', 0)
            total_stockout += info.get('period_stockout_cost', 0)
            
            trajectory.append(StepRecord(
                step=step_count + 1,
                action=float(action),
                demand=float(state.demand) if state else 0,
                inventory=float(state.inventory) if state else 0,
                backlog=float(state.backlog) if state else 0,
                order_sum=float(state.order_sum) if state else 0,
                optimal_action=float(info.get('optimal_action', 0)),
                period_cost=float(cost),
                period_holding_cost=float(info.get('period_holding_cost', 0)),
                period_stockout_cost=float(info.get('period_stockout_cost', 0))
            ))
            
            if state is not None:
                if state.backlog > 0:
                    stockout_count += 1
                inventory_sum += state.inventory
            step_count += 1
        
        result = ExperimentResult(
            seed=seed,
            method=method_name,
            distribution=dist_name,
            total_cost=env.total_cost,
            total_holding_cost=total_holding,
            total_stockout_cost=total_stockout,
            stockout_count=stockout_count,
            stockout_rate=stockout_count / step_count * 100 if step_count > 0 else 0,
            avg_inventory=inventory_sum / step_count if step_count > 0 else 0,
            service_level=100 - (stockout_count / step_count * 100) if step_count > 0 else 100,
            trajectory=trajectory
        )
        results.append(result)
        
        save_results(dist_name, method_name, results)
    
    print_summary(results, method_name, dist_name)
    
    return results


def run_vllm_method(dist_name: str, dist_config: Dict, method_name: str, 
                    model_dir: str, lora_dir: str = None) -> List[ExperimentResult]:
    print(f"\n{'='*60}")
    print(f"Distribution: {dist_name}, Method: {method_name}")
    print(f"{'='*60}")
    
    distribution_info = InventoryEnvironmentRobust(
        seed=0,
        demand_dist=dist_config["demand_dist"],
        demand_params=dist_config["demand_params"]
    ).get_distribution_info()
    
    agent = VLLMAgent(model_dir, lora_dir, distribution_info=distribution_info)
    
    results = load_results(dist_name, method_name)
    completed_seeds = {r.seed for r in results}
    
    envs = {}
    for seed in range(SEED_START, SEED_END):
        if seed in completed_seeds:
            continue
        env = InventoryEnvironmentRobust(
            seed=seed,
            demand_dist=dist_config["demand_dist"],
            demand_params=dist_config["demand_params"]
        )
        envs[seed] = {
            'env': env,
            'state': env.reset(),
            'action_history': [],
            'step': 0,
            'trajectory': [],
            'total_holding': 0.0,
            'total_stockout': 0.0,
            'stockout_count': 0,
            'inventory_sum': 0.0,
            'done': False
        }
    
    if not envs:
        print("All seeds completed!")
        print_summary(results, method_name, dist_name)
        return results
    
    total_seeds = len(envs)
    finished_seeds = 0
    
    with tqdm(total=total_seeds * 75, desc=f"{dist_name}/{method_name}") as pbar:
        while any(not e['done'] for e in envs.values()):
            active_seeds = [s for s, e in envs.items() if not e['done']]
            
            batch_prompts = []
            for seed in active_seeds:
                e = envs[seed]
                prompt = agent.build_prompt(e['state'], e['action_history'])
                batch_prompts.append((seed, prompt))
            
            prompts_only = [p[1] for p in batch_prompts]
            responses = agent.batch_generate(prompts_only)
            
            for (seed, _), response in zip(batch_prompts, responses):
                e = envs[seed]
                action = agent.parse_decision(response)
                
                next_state, cost, done, info = e['env'].step(action)
                e['action_history'].append(int(action))
                e['total_holding'] += info.get('period_holding_cost', 0)
                e['total_stockout'] += info.get('period_stockout_cost', 0)
                
                e['trajectory'].append(StepRecord(
                    step=e['step'] + 1,
                    action=float(action),
                    demand=float(next_state.demand) if next_state else 0,
                    inventory=float(next_state.inventory) if next_state else 0,
                    backlog=float(next_state.backlog) if next_state else 0,
                    order_sum=float(next_state.order_sum) if next_state else 0,
                    optimal_action=float(info.get('optimal_action', 0)),
                    period_cost=float(cost),
                    period_holding_cost=float(info.get('period_holding_cost', 0)),
                    period_stockout_cost=float(info.get('period_stockout_cost', 0))
                ))
                
                if next_state:
                    if next_state.backlog > 0:
                        e['stockout_count'] += 1
                    e['inventory_sum'] += next_state.inventory
                
                e['step'] += 1
                e['state'] = next_state
                e['done'] = done
                
                pbar.update(1)
                
                if done:
                    result = ExperimentResult(
                        seed=seed,
                        method=method_name,
                        distribution=dist_name,
                        total_cost=e['env'].total_cost,
                        total_holding_cost=e['total_holding'],
                        total_stockout_cost=e['total_stockout'],
                        stockout_count=e['stockout_count'],
                        stockout_rate=e['stockout_count'] / e['step'] * 100 if e['step'] > 0 else 0,
                        avg_inventory=e['inventory_sum'] / e['step'] if e['step'] > 0 else 0,
                        service_level=100 - (e['stockout_count'] / e['step'] * 100) if e['step'] > 0 else 100,
                        trajectory=e['trajectory']
                    )
                    results.append(result)
                    save_results(dist_name, method_name, results)
                    finished_seeds += 1
                    print(f"\n✅ Seed {seed} completed ({finished_seeds}/{total_seeds}) - Cost: {e['env'].total_cost:.1f}")
    
    print_summary(results, method_name, dist_name)
    return results



def save_results(dist_name: str, method_name: str, results: List[ExperimentResult]):
    output_file = os.path.join(OUTPUT_DIR, f"robustness_{dist_name}.json")
    
    data = {}
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    
    costs = [r.total_cost for r in results]
    data[method_name] = {
        'summary': {
            'method': method_name,
            'distribution': dist_name,
            'total_cost_mean': np.mean(costs),
            'total_cost_std': np.std(costs),
            'num_runs': len(results)
        },
        'details': [asdict(r) for r in results]
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_results(dist_name: str, method_name: str) -> List[ExperimentResult]:
    output_file = os.path.join(OUTPUT_DIR, f"robustness_{dist_name}.json")
    results = []
    
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if method_name in data:
            for item in data[method_name]['details']:
                results.append(ExperimentResult(**item))
    
    if results:
        print(f"Loaded {len(results)} existing results")
    
    return results


def print_summary(results: List[ExperimentResult], method_name: str, dist_name: str):
    if not results:
        return
    
    costs = [r.total_cost for r in results]
    holdings = [r.total_holding_cost for r in results]
    stockouts = [r.total_stockout_cost for r in results]
    stockout_rates = [r.stockout_rate for r in results]
    
    print(f"\n{'='*60}")
    print(f"Experiment Results: {method_name} @ {dist_name}")
    print(f"{'='*60}")
    print(f"Total Cost: {np.mean(costs):.1f} ± {np.std(costs):.1f}")
    print(f"Holding Cost: {np.mean(holdings):.1f}")
    print(f"Stockout Cost: {np.mean(stockouts):.1f}")
    print(f"Stockout Rate: {np.mean(stockout_rates):.2f}%")
    print(f"Number of Experiments: {len(results)}")


def run_all_distributions(distributions: List[str] = None, methods: List[str] = None):
    
    if distributions is None:
        distributions = ["uniform", "seasonal", "spike"]
    
    if methods is None:
        methods = ["(s,S)", "Base_Qwen", "Ours"]
    

    print(f"\n{'='*70}")
    print("Robustness Testing Experiment")
    print(f"{'='*70}")
    print(f"Distributions: {distributions}")
    print(f"Methods: {methods}")
    print(f"Seed Range: [{SEED_START}, {SEED_END - 1}]")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"{'='*70}\n")
    
    for dist_name in distributions:
        dist_config = DEMAND_DISTRIBUTIONS[dist_name]
        print(f"\n{'#'*70}")
        print(f"# Distribution: {dist_name}")
        print(f"# Configuration: {dist_config}")
        print(f"{'#'*70}")
        
        if "(s,S)" in methods:
            run_traditional_method(dist_name, dist_config, "(s,S)", BaselineMethods.s_S_policy)
        
        if "Base_Qwen" in methods:
            run_vllm_method(dist_name, dist_config, "Base_Qwen", MODEL_DIR, lora_dir=None)
        
        if "Ours" in methods:
            run_vllm_method(dist_name, dist_config, "Ours", MODEL_DIR, lora_dir=LORA_DIR)
    
    print(f"\n{'='*70}")
    print("✅ Robustness testing experiment completed!")
    print(f"Results saved in: {OUTPUT_DIR}")
    print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(description="Robustness Testing Experiment")
    parser.add_argument("--dist", type=str, default=None,
                        help="Run only specified distributions (normal/poisson/uniform/seasonal/spike)")
    parser.add_argument("--method", type=str, default=None,
                        help="Run only specified methods")
    
    args = parser.parse_args()
    
    distributions = [args.dist] if args.dist else None
    methods = [args.method] if args.method else None
    
    run_all_distributions(distributions, methods)


if __name__ == "__main__":
    main()