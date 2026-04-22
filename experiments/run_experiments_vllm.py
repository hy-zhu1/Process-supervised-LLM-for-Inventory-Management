import json
import numpy as np
from typing import Dict, List
from dataclasses import dataclass, asdict
import os
import sys
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EXPERIMENT_CONFIG, TEST_DATA_DIR, ENV_CONFIG
from env.inventory_env import InventoryEnvironment

from vllm import LLM, SamplingParams


MODEL_DIR = ""
LORA_DIR = ""

METHOD_NAME = "Qwen2.5-Base-vLLM"

SEED_START = EXPERIMENT_CONFIG['test_seed_start']
SEED_END = EXPERIMENT_CONFIG['test_seed_end']

TENSOR_PARALLEL_SIZE = 1
GPU_MEMORY_UTILIZATION = 0.9
MAX_MODEL_LEN = 4096
MAX_NEW_TOKENS = 512
BATCH_SIZE = 64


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
    "INFORMATION": "Demand follows normal distribution N(20.13, 5.6) with range [3, 37]. Lead time follows discrete uniform distribution U[1, 8].",
    "MEMORY": "History actions: {context}",
    "ATTENTION_Review_Interval": "Where Review Interval refers to the next inventory review time, for example, the current Review Interval: 2, which means that you will not be able to replenish the stock until 2 periods later, so you need to consider whether the current inventory can meet the next two periods.",
    "ATTENTION_Lead_Time": "Lead time: In supply chain management, the interval between the receipt of a purchase order by the supplier and the delivery of the goods to the purchaser is called lead time. For example, if the lead time is 2, i.e. two periods before the goods arrive at the warehouse.",
    "GOAL": "Minimize the cost, which is calculated as follows, Cost = backlog * {stockout_cost} + inventory * {holding_cost}. Stockout cost is {cost_ratio:.1f}x holding cost, so avoid stockouts is critical.",
    "STRATEGY": "Balance inventory holding costs vs stockout risks. Consider: 1. Predict the current lead time based on the historical lead time, consider how to meet future needs when there is uncertainty about lead time; 2. Consider the demand for future review cycles, which should be met by stockpiles for that period of time; 3. Maintain appropriate safety stock to buffer against demand and lead time variability; 4. Since stockout cost is 9x holding cost, prioritize avoiding stockouts.",
    "OUTPUT_RULE": "Please adhere strictly to the following JSON format for outputting replenishment decisions. All fields must be included, do not add any explanatory text outside JSON:",
    "OUTPUT_FORMAT": {{
        "THOUGHTS": "Step-by-step reasoning including: 1) Current inventory analysis, 2) Demand forecast, 3) Lead time and safety stock consideration, 4) Final decision (max 200 words)"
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
    total_cost: float
    total_holding_cost: float = 0.0
    total_stockout_cost: float = 0.0
    stockout_count: int = 0
    stockout_rate: float = 0.0
    avg_inventory: float = 0.0
    service_level: float = 0.0
    trajectory: List[StepRecord] = None


class VLLMAgent:
    
    def __init__(self, model_dir, lora_dir=None, tensor_parallel_size=1, 
                 gpu_memory_utilization=0.9, max_model_len=4096, max_new_tokens=512):
        print(f"\n{'='*60}")
        print("Loading vLLM model...")
        print(f"Path: {model_dir}")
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
            print(f"Loading LoRA: {lora_dir}")
            from vllm.lora.request import LoRARequest
            self.lora_request = LoRARequest("lora_adapter", 1, lora_dir)
            print("✅ LoRA loaded successfully")
        
        self.sampling_params = SamplingParams(
            temperature=0.7,
            max_tokens=max_new_tokens,
        )
        
        self.max_new_tokens = max_new_tokens
        self.holding_cost = ENV_CONFIG.get('holding_cost', 1)
        self.stockout_cost = ENV_CONFIG.get('stockout_cost', 9)
        
        print("✅ vLLM model loaded successfully\n")
    
    def build_prompt(self, state, action_history=None):
        if action_history:
            start_idx = max(0, len(action_history) - 10)
            context = ', '.join([f"step{start_idx+i+1}: order {a}" for i, a in enumerate(action_history[-10:])])
        else:
            context = "No previous actions in this episode"
        
        return AGENT_PROMPT_TEMPLATE.format(
            review_interval=int(state.review_interval),
            lead_time=int(state.lead_time),
            demand=int(state.demand),
            inventory=int(state.inventory),
            backlog=int(state.backlog),
            order_sum=int(state.order_sum),
            holding_cost=self.holding_cost,
            stockout_cost=self.stockout_cost,
            cost_ratio=self.stockout_cost / self.holding_cost,
            context=context
        )
    
    def batch_generate(self, prompts):
        outputs = self.llm.generate(
            prompts, 
            self.sampling_params,
            lora_request=self.lora_request
        )
        results = [output.outputs[0].text for output in outputs]
        return results
    
    def parse_decision(self, response):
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
            m = re.search(r'[Oo]rder[:\s]+(\d+)', response)
            if m:
                return float(m.group(1))
            nums = re.findall(r'\b\d{2,4}\b', response)
            if nums:
                candidates = [int(n) for n in nums if 10 <= int(n) <= 500]
                if candidates:
                    return float(max(candidates))
        return 20.0


def run_vllm_experiments():
    
    print(f"\n{'='*70}")
    print(f"vLLM batch inference experiment: {METHOD_NAME}")
    print(f"Seeds: {SEED_START} - {SEED_END - 1} (total {SEED_END - SEED_START} seeds)")
    print(f"{'='*70}\n")
    
    agent = VLLMAgent(
        MODEL_DIR, 
        LORA_DIR,
        TENSOR_PARALLEL_SIZE,
        GPU_MEMORY_UTILIZATION,
        MAX_MODEL_LEN,
        MAX_NEW_TOKENS
    )
    
    results = load_results(METHOD_NAME)
    completed_seeds = {r.seed for r in results}
    
    envs = {}
    for seed in range(SEED_START, SEED_END):
        if seed in completed_seeds:
            continue
        env = InventoryEnvironment(seed=seed)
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
        return
    
    total_seeds = len(envs)
    finished_seeds = 0
    
    with tqdm(total=total_seeds * 75, desc="Total Progress") as pbar:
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
                
                if done and seed in envs:
                    result = ExperimentResult(
                        seed=seed,
                        method=METHOD_NAME,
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
                    save_result(METHOD_NAME, results)
                    finished_seeds += 1
                    print(f"\n✅ Seed {seed} completed ({finished_seeds}/{total_seeds}) - Cost: {e['env'].total_cost:.1f}")
    
    print_summary(results, METHOD_NAME)
    print(f"\nResults saved to: {os.path.join(TEST_DATA_DIR, 'experiment_results_vllm.json')}")


def load_results(method_name):
    output_file = os.path.join(TEST_DATA_DIR, "experiment_results_vllm.json")
    results = []
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if method_name in data:
                    for item in data[method_name]['details']:
                        results.append(ExperimentResult(**item))
            print(f"Loaded {len(results)} existing results")
        except:
            pass
    return results


def save_result(method_name, results):
    output_file = os.path.join(TEST_DATA_DIR, "experiment_results_vllm.json")
    data = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except:
            pass
    
    costs = [r.total_cost for r in results]
    data[method_name] = {
        'summary': {
            'method': method_name,
            'total_cost_mean': np.mean(costs),
            'total_cost_std': np.std(costs),
            'num_runs': len(results)
        },
        'details': [asdict(r) for r in results]
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def print_summary(results, method_name):
    costs = [r.total_cost for r in results]
    holdings = [r.total_holding_cost for r in results]
    stockouts = [r.total_stockout_cost for r in results]
    
    print(f"\n{'='*70}")
    print(f"Experiment Results: {method_name}")
    print(f"{'='*70}")
    print(f"Total Cost: {np.mean(costs):.1f} ± {np.std(costs):.1f}")
    print(f"Holding Cost: {np.mean(holdings):.1f}")
    print(f"Stockout Cost: {np.mean(stockouts):.1f}")
    print(f"Number of Experiments: {len(results)}")


if __name__ == "__main__":
    run_vllm_experiments()