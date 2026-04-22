import json
import time
import asyncio
import aiohttp
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from scipy import stats
import os
import sys
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EXPERIMENT_CONFIG, TEST_DATA_DIR, DEEPSEEK_CONFIG, ENV_CONFIG, LOCAL_MODEL_CONFIG
from env.inventory_env import InventoryEnvironment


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
    total_cost: float
    total_holding_cost: float = 0.0
    total_stockout_cost: float = 0.0
    stockout_count: int = 0
    stockout_rate: float = 0.0
    avg_inventory: float = 0.0
    service_level: float = 0.0
    trajectory: List[StepRecord] = None


@dataclass
class MethodResults:
    method_name: str
    results: List[ExperimentResult]
    
    def summary(self) -> Dict:
        costs = [r.total_cost for r in self.results]
        holding_costs = [r.total_holding_cost for r in self.results]
        stockout_costs = [r.total_stockout_cost for r in self.results]
        stockout_rates = [r.stockout_rate for r in self.results]
        service_levels = [r.service_level for r in self.results]
        
        return {
            'method': self.method_name,
            'total_cost_mean': np.mean(costs),
            'total_cost_std': np.std(costs),
            'total_holding_cost_mean': np.mean(holding_costs),
            'total_holding_cost_std': np.std(holding_costs),
            'total_stockout_cost_mean': np.mean(stockout_costs),
            'total_stockout_cost_std': np.std(stockout_costs),
            'stockout_rate_mean': np.mean(stockout_rates),
            'stockout_rate_std': np.std(stockout_rates),
            'service_level_mean': np.mean(service_levels),
            'service_level_std': np.std(service_levels),
            'num_runs': len(self.results)
        }


class BaselineMethods:
    
    @staticmethod
    def s_S_policy(env: InventoryEnvironment, s: float = 30, S: float = 150) -> float:
        state = env._get_state()
        inventory_position = state.inventory - state.backlog + state.order_sum
        
        if inventory_position <= s:
            return max(0, S - inventory_position)
        return 0
    
    @staticmethod
    def newsvendor_policy(env: InventoryEnvironment) -> float:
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


class DeepSeekChatAgent:
    
    def __init__(self, model: str = 'deepseek-chat'):
        self.api_key = DEEPSEEK_CONFIG['api_key']
        self.base_url = DEEPSEEK_CONFIG['base_url']
        self.model = model
        self.timeout = 300 if model == 'deepseek-reasoner' else DEEPSEEK_CONFIG.get('timeout', 60)
        self.max_retries = DEEPSEEK_CONFIG.get('max_retries', 3)
        
        self.holding_cost = ENV_CONFIG.get('holding_cost', 1)
        self.stockout_cost = ENV_CONFIG.get('stockout_cost', 9)
        
        self.action_history = []
    
    def build_prompt(self, state) -> str:
        if self.action_history:
            start_idx = max(0, len(self.action_history) - 10)
            context_parts = []
            for i, a in enumerate(self.action_history[-10:]):
                actual_step = start_idx + i + 1
                context_parts.append(f"step{actual_step}: order {a}")
            context = ', '.join(context_parts)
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
    
    async def get_decision(self, env: InventoryEnvironment) -> float:
        state = env._get_state()
        prompt = self.build_prompt(state)
        
        for attempt in range(self.max_retries):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        f"{self.base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json"
                        },
                        json={
                            "model": self.model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.7,
                            "max_tokens": 8192 if self.model == 'deepseek-reasoner' else 256
                        },
                        timeout=aiohttp.ClientTimeout(total=self.timeout)
                    ) as response:
                        if response.status == 200:
                            result = await response.json()
                            print(f"  [DEBUG] API response keys: {result['choices'][0]['message'].keys()}")
                            
                            message = result['choices'][0]['message']
                            content = message.get('content', '')
                            reasoning = message.get('reasoning_content', '')
                            
                            print(f"  [DEBUG] content length: {len(content)}, reasoning length: {len(reasoning)}")
                            
                            if len(content) > 1000:
                                print(f"  [DEBUG] content end: ...{content[-500:]}")
                            
                            if not content or content.strip() == '':
                                print(f"  [Warning] R1 returned empty content, retry {attempt+1}/{self.max_retries}")
                                await asyncio.sleep(2)
                                continue
                            
                            return self._parse_decision(content)
                        else:
                            print(f"  [Error] API returned error: {response.status}, retry {attempt+1}/{self.max_retries}")
                            
            except Exception as e:
                print(f"  [Error] API call failed: {e}, retry {attempt+1}/{self.max_retries}")
                await asyncio.sleep(1)
        
        print(f"  [Error] All retries failed, using default decision 20")
        return 20
    
    def _parse_decision(self, response: str) -> float:
        import re
        
        print(f"\n  [DEBUG] API response length: {len(response)}")
        
        if '<think>' in response:
            think_end = response.find('</think>')
            if think_end != -1:
                response = response[think_end + 8:].strip()
                print(f"  [DEBUG] After removing think tag: {response[:200]}...")
        
        try:
            response_clean = response.replace("```json", "").replace("```", "").strip()
            result = json.loads(response_clean)
            
            print(f"  [DEBUG] Parsing result: {result}")
            
            if "REPLENISHMENT" in result:
                replenishment = result["REPLENISHMENT"]
                if isinstance(replenishment, dict) and "order_num" in replenishment:
                    return float(replenishment["order_num"])
            
            if "ORDER" in result:
                return float(result["ORDER"])
            
            for key in ["order_num", "order", "replenishment"]:
                if key in result:
                    val = result[key]
                    if isinstance(val, dict):
                        return float(val.get("order_num", 20))
                    return float(val)
            
            return 20.0
            
        except json.JSONDecodeError as e:
            print(f"  [DEBUG] JSON parsing failed, attempting to extract from text...")
            
            match = re.search(r'"order_num"[:\s]+(\d+)', response)
            if match:
                print(f"  [DEBUG] Extracted from order_num: {match.group(1)}")
                return float(match.group(1))
            
            match = re.search(r'"ORDER"[:\s]+(\d+)', response)
            if match:
                print(f"  [DEBUG] Extracted from ORDER: {match.group(1)}")
                return float(match.group(1))
            
            match = re.search(r'[Oo]rder[:\s]+(\d+)', response)
            if match:
                print(f"  [DEBUG] Extracted from Order: {match.group(1)}")
                return float(match.group(1))
            
            sentences = response.split('.')
            for sent in reversed(sentences):
                if 'order' in sent.lower() or 'replenish' in sent.lower():
                    numbers = re.findall(r'\d+', sent)
                    if numbers:
                        print(f"  [DEBUG] Extracted from relevant sentence: {numbers[0]}")
                        return float(numbers[0])
            
            all_numbers = re.findall(r'\b\d{2,4}\b', response)
            if all_numbers:
                candidates = [int(n) for n in all_numbers if 10 <= int(n) <= 500]
                if candidates:
                    result = float(max(candidates))
                    print(f"  [DEBUG] Extracted max from candidate numbers: {result}")
                    return result
            
            match = re.search(r'Order[:\s]+(\d+)', response, re.IGNORECASE)
            if match:
                return float(match.group(1))
            
            numbers = re.findall(r'\d+', response)
            if numbers:
                return float(numbers[-1])
            
            print(f"  [Warning] Cannot parse decision, using default value 20")
            return 20.0


class LocalLLMAgent:
    
    def __init__(self, 
                 base_url: str = None,
                 model_name: str = None,
                 api_key: str = None):
        config = LOCAL_MODEL_CONFIG['base_model']
        self.base_url = (base_url or config['base_url']).rstrip('/')
        self.model_name = model_name or config['model_name']
        self.api_key = api_key or config['api_key']
        self.timeout = LOCAL_MODEL_CONFIG.get('timeout', 120)
        self.max_retries = LOCAL_MODEL_CONFIG.get('max_retries', 3)
        
        self.holding_cost = ENV_CONFIG.get('holding_cost', 1)
        self.stockout_cost = ENV_CONFIG.get('stockout_cost', 9)
        
        self.action_history = []
    
    def build_prompt(self, state) -> str:
        if self.action_history:
            start_idx = max(0, len(self.action_history) - 10)
            context_parts = []
            for i, a in enumerate(self.action_history[-10:]):
                actual_step = start_idx + i + 1
                context_parts.append(f"step{actual_step}: order {a}")
            context = ', '.join(context_parts)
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
    
    async def get_decision(self, env: InventoryEnvironment) -> float:
        state = env._get_state()
        prompt = self.build_prompt(state)
        
        for attempt in range(self.max_retries):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        f"{self.base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json"
                        },
                        json={
                            "model": self.model_name,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.7,
                            "max_tokens": 512
                        },
                        timeout=aiohttp.ClientTimeout(total=self.timeout)
                    ) as response:
                        if response.status == 200:
                            result = await response.json()
                            message = result['choices'][0]['message']
                            content = message.get('content', '')
                            
                            print(f"  [DEBUG] API response keys: {message.keys()}")
                            print(f"  [DEBUG] content length: {len(content)}")
                            
                            if not content or content.strip() == '':
                                print(f"  [Warning] Empty content returned, retry {attempt+1}/{self.max_retries}")
                                await asyncio.sleep(1)
                                continue
                            
                            return self._parse_decision(content)
                        else:
                            error_text = await response.text()
                            print(f"  [Error] API returned error {response.status}: {error_text[:200]}")
                            print(f"  Retry {attempt+1}/{self.max_retries}")
                            
            except asyncio.TimeoutError:
                print(f"  [Error] Request timeout, retry {attempt+1}/{self.max_retries}")
            except Exception as e:
                print(f"  [Error] API call failed: {e}, retry {attempt+1}/{self.max_retries}")
            
            await asyncio.sleep(1)
        
        print(f"  [Error] All retries failed, using default decision 20")
        return 20
    
    def _parse_decision(self, response: str) -> float:
        import re
        
        print(f"\n  [DEBUG] API response length: {len(response)}")
        
        if 'etzen' in response or 'andenk' in response.lower():
            think_end = response.find('eiten')
            if think_end != -1:
                response = response[think_end + 6:].strip()
                print(f"  [DEBUG] After removing think tag: {response[:200]}...")
        
        try:
            response_clean = response.replace("```json", "").replace("```", "").strip()
            result = json.loads(response_clean)
            
            print(f"  [DEBUG] Parsing result: {result}")
            
            if "REPLENISHMENT" in result:
                replenishment = result["REPLENISHMENT"]
                if isinstance(replenishment, dict) and "order_num" in replenishment:
                    print(f"  [DEBUG] Extracted from REPLENISHMENT.order_num: {replenishment['order_num']}")
                    return float(replenishment["order_num"])
            
            for key in ["order_num", "order", "ORDER"]:
                if key in result:
                    val = result[key]
                    if isinstance(val, dict):
                        return float(val.get("order_num", 20))
                    print(f"  [DEBUG] Extracted from {key}: {val}")
                    return float(val)
            
            return 20.0
            
        except json.JSONDecodeError:
            print(f"  [DEBUG] JSON parsing failed, attempting to extract from text...")
            
            match = re.search(r'"order_num"[:\s]+(\d+)', response)
            if match:
                print(f"  [DEBUG] Extracted from order_num: {match.group(1)}")
                return float(match.group(1))
            
            match = re.search(r'[Oo]rder[:\s]+(\d+)', response)
            if match:
                print(f"  [DEBUG] Extracted from Order: {match.group(1)}")
                return float(match.group(1))
            
            numbers = re.findall(r'\b\d{2,4}\b', response)
            if numbers:
                candidates = [int(n) for n in numbers if 10 <= int(n) <= 500]
                if candidates:
                    result = float(max(candidates))
                    print(f"  [DEBUG] Extracted max from candidate numbers: {result}")
                    return result
            
            print(f"  [Warning] Cannot parse decision, using default value 20")
            return 20.0


class ExperimentRunner:
    
    def __init__(self, 
                 seed_start: int = None,
                 seed_end: int = None):
        self.seed_start = seed_start or EXPERIMENT_CONFIG['test_seed_start']
        self.seed_end = seed_end or EXPERIMENT_CONFIG['test_seed_end']
        self.results: Dict[str, MethodResults] = {}
    
    def run_traditional_method(self, method_name: str, method_func) -> MethodResults:
        print(f"\nRunning {method_name}...")
        
        results = self._load_existing_results(method_name)
        completed_seeds = {r.seed for r in results}
        
        for seed in tqdm(range(self.seed_start, self.seed_end)):
            if seed in completed_seeds:
                continue
                
            env = InventoryEnvironment(seed=seed)
            state = env.reset()
            
            done = False
            stockout_count = 0
            inventory_sum = 0
            step_count = 0
            trajectory = []
            total_holding_cost = 0.0
            total_stockout_cost = 0.0
            
            while not done:
                prev_inventory = state.inventory if state else 0
                prev_backlog = state.backlog if state else 0
                
                action = method_func(env)
                state, period_cost, done, info = env.step(action)
                
                total_holding_cost += info.get('period_holding_cost', 0)
                total_stockout_cost += info.get('period_stockout_cost', 0)
                
                trajectory.append(StepRecord(
                    step=step_count + 1,
                    action=float(action),
                    demand=float(state.demand) if state else 0,
                    inventory=float(state.inventory) if state else 0,
                    backlog=float(state.backlog) if state else 0,
                    order_sum=float(state.order_sum) if state else 0,
                    optimal_action=float(info.get('optimal_action', 0)),
                    period_cost=float(period_cost),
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
                total_cost=env.total_cost,
                total_holding_cost=total_holding_cost,
                total_stockout_cost=total_stockout_cost,
                stockout_count=stockout_count,
                stockout_rate=stockout_count / step_count * 100 if step_count > 0 else 0,
                avg_inventory=inventory_sum / step_count if step_count > 0 else 0,
                service_level=100 - (stockout_count / step_count * 100) if step_count > 0 else 100,
                trajectory=trajectory
            )
            results.append(result)
            
            self._save_method_results(method_name, results)
        
        method_results = MethodResults(method_name=method_name, results=results)
        self.results[method_name] = method_results
        
        return method_results
    
    async def run_llm_method(self, method_name: str, agent) -> MethodResults:
        print(f"\nRunning {method_name}...")
        
        results = self._load_existing_results(method_name)
        completed_seeds = {r.seed for r in results}
        
        for seed in tqdm(range(self.seed_start, self.seed_end)):
            if seed in completed_seeds:
                continue
                
            env = InventoryEnvironment(seed=seed)
            state = env.reset()
            
            agent.action_history = []
            
            done = False
            stockout_count = 0
            inventory_sum = 0
            step_count = 0
            trajectory = []
            total_holding_cost = 0.0
            total_stockout_cost = 0.0
            
            while not done:
                action = await agent.get_decision(env)
                
                agent.action_history.append(int(action))
                
                state, period_cost, done, info = env.step(action)
                
                total_holding_cost += info.get('period_holding_cost', 0)
                total_stockout_cost += info.get('period_stockout_cost', 0)
                
                trajectory.append(StepRecord(
                    step=step_count + 1,
                    action=float(action),
                    demand=float(state.demand) if state else 0,
                    inventory=float(state.inventory) if state else 0,
                    backlog=float(state.backlog) if state else 0,
                    order_sum=float(state.order_sum) if state else 0,
                    optimal_action=float(info.get('optimal_action', 0)),
                    period_cost=float(period_cost),
                    period_holding_cost=float(info.get('period_holding_cost', 0)),
                    period_stockout_cost=float(info.get('period_stockout_cost', 0))
                ))
                
                if state is not None:
                    if state.backlog > 0:
                        stockout_count += 1
                    inventory_sum += state.inventory
                step_count += 1
                
                await asyncio.sleep(0.1)
            
            result = ExperimentResult(
                seed=seed,
                method=method_name,
                total_cost=env.total_cost,
                total_holding_cost=total_holding_cost,
                total_stockout_cost=total_stockout_cost,
                stockout_count=stockout_count,
                stockout_rate=stockout_count / step_count * 100 if step_count > 0 else 0,
                avg_inventory=inventory_sum / step_count if step_count > 0 else 0,
                service_level=100 - (stockout_count / step_count * 100) if step_count > 0 else 100,
                trajectory=trajectory
            )
            results.append(result)
            
            self._save_method_results(method_name, results)
        
        method_results = MethodResults(method_name=method_name, results=results)
        self.results[method_name] = method_results
        
        return method_results
    
    def _load_existing_results(self, method_name: str) -> List[ExperimentResult]:
        output_file = os.path.join(TEST_DATA_DIR, "experiment_results.json")
        results = []
        
        if os.path.exists(output_file):
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if method_name in data:
                    for item in data[method_name]['details']:
                        results.append(ExperimentResult(**item))
                print(f"  Loaded {len(results)} existing results, continuing from checkpoint...")
            except Exception as e:
                print(f"  Failed to load existing results: {e}, starting from beginning")
        
        return results
    
    def _save_method_results(self, method_name: str, results: List[ExperimentResult]):
        output_file = os.path.join(TEST_DATA_DIR, "experiment_results.json")
        
        data = {}
        if os.path.exists(output_file):
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except:
                pass
        
        method_results = MethodResults(method_name=method_name, results=results)
        data[method_name] = {
            'summary': method_results.summary(),
            'details': [asdict(r) for r in results]
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def save_results(self, output_file: str = None):
        output_file = output_file or os.path.join(TEST_DATA_DIR, "experiment_results.json")
        
        data = {}
        for method_name, method_results in self.results.items():
            data[method_name] = {
                'summary': method_results.summary(),
                'details': [asdict(r) for r in method_results.results]
            }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"\nResults saved to: {output_file}")
        
        print("\n" + "="*90)
        print("Experiment Results Summary")
        print("="*90)
        print(f"{'Method':<25} {'TotalCost':>12} {'HoldCost':>12} {'StockCost':>12} {'Stockout%':>10}")
        print("-"*90)
        for method_name, method_results in self.results.items():
            s = method_results.summary()
            print(f"{s['method']:<25} {s['total_cost_mean']:>12.1f} {s['total_holding_cost_mean']:>12.1f} {s['total_stockout_cost_mean']:>12.1f} {s['stockout_rate_mean']:>9.1f}%")
    
    def print_comparison(self):
        if 'DeepSeek Chat' not in self.results:
            return
        
        ds_results = self.results['DeepSeek Chat'].results
        ds_cost = np.mean([r.total_cost for r in ds_results])
        ds_holding = np.mean([r.total_holding_cost for r in ds_results])
        ds_stockout = np.mean([r.total_stockout_cost for r in ds_results])
        
        print("\n" + "="*70)
        print("Verification Conclusion")
        print("="*70)
        
        print(f"\nDeepSeek Chat Average Cost: {ds_cost:.1f} (Holding: {ds_holding:.1f}, Stockout: {ds_stockout:.1f})")
        
        for method_name in ['(s,S) Policy', 'Newsvendor']:
            if method_name in self.results:
                results = self.results[method_name].results
                cost = np.mean([r.total_cost for r in results])
                holding = np.mean([r.total_holding_cost for r in results])
                stockout = np.mean([r.total_stockout_cost for r in results])
                print(f"{method_name} Average Cost: {cost:.1f} (Holding: {holding:.1f}, Stockout: {stockout:.1f})")
        
        baseline_costs = []
        for method_name in ['(s,S) Policy', 'Newsvendor']:
            if method_name in self.results:
                baseline_costs.append(np.mean([r.total_cost for r in self.results[method_name].results]))
        
        if baseline_costs:
            min_baseline = min(baseline_costs)
            if ds_cost < min_baseline:
                print("\n✅ DeepSeek Chat outperforms all baselines! You can use chat to generate training data.")
            elif ds_cost < max(baseline_costs):
                print("\n⚠️ DeepSeek Chat outperforms some baselines, suggest considering using R1 to generate data.")
            else:
                print("\n❌ DeepSeek Chat is worse than baseline, suggest using R1 to generate data.")


async def run_quick_validation(num_seeds: int = 5, model_type: str = 'chat'):
    model_name = 'DeepSeek Chat' if model_type == 'chat' else 'DeepSeek R1'
    model = 'deepseek-chat' if model_type == 'chat' else 'deepseek-reasoner'
    
    print("\n" + "="*70)
    print(" Quick Verification Mode ")
    print(f" Purpose: Verify if {model_name} outperforms baseline ")
    print(f" Seeds: {num_seeds}")
    print("="*70)
    
    runner = ExperimentRunner(seed_start=80, seed_end=80+num_seeds)
    
    print("--- Baseline Methods ---")
    runner.run_traditional_method(
        "(s,S) Policy",
        lambda env: BaselineMethods.s_S_policy(env, s=30, S=150)
    )
    
    runner.run_traditional_method(
        "Newsvendor",
        BaselineMethods.newsvendor_policy
    )
    
    print(f"\n--- {model_name} ---")
    agent = DeepSeekChatAgent(model=model)
    await runner.run_llm_method(model_name, agent)
    
    runner.print_comparison()
    
    output_file = os.path.join(TEST_DATA_DIR, f"experiment_results_{model_type}.json")
    runner.save_results(output_file)
    
    return runner


async def run_all_experiments():
    runner = ExperimentRunner()
    
    print("\n" + "="*70)
    print("Running Qwen2.5-7B Base (unfine-tuned) Experiment")
    print("="*70)
    
    base_config = LOCAL_MODEL_CONFIG['base_model']
    base_agent = LocalLLMAgent(
        base_url=base_config['base_url'],
        model_name=base_config['model_name'],
        api_key=base_config['api_key']
    )
    await runner.run_llm_method("Qwen2.5-Base", base_agent)
    
    runner.save_results()
    
    return runner


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Inventory Management Experiment')
    parser.add_argument('--mode', type=str, default='quick', choices=['quick', 'full'],
                        help='Run Mode: quick=quick verification (5 seeds), full=full experiment (20 seeds)')
    parser.add_argument('--seeds', type=int, default=5,
                        help='Number of seeds for verification mode')
    parser.add_argument('--model', type=str, default='chat', choices=['chat', 'r1'],
                        help='Model Type: chat=deepseek-chat, r1=deepseek-reasoner')
    
    args = parser.parse_args()
    
    if args.mode == 'quick':
        asyncio.run(run_quick_validation(num_seeds=args.seeds, model_type=args.model))
    else:
        asyncio.run(run_all_experiments())
