import json
import time
import asyncio
import aiohttp
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import os
import sys
from tqdm import tqdm


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DEEPSEEK_CONFIG, EXPERIMENT_CONFIG, TRAIN_DATA_DIR, DATA_GENERATION_CONFIG
from env.inventory_env import InventoryEnvironment, InventoryState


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

AGENT2_PROMPT_TEMPLATE = """
{{
    "BACKGROUND": "It's a supply chain simulation, where demand and lead time are random. You are an inventory management expert analyzing the optimal replenishment decision.",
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
    "OPTIMAL_DECISION": {{
        "Optimal_Order_Quantity": {optimal_action:.0f},
        "Target_Inventory_Level": {optimal_S:.0f}
    }},
    "ATTENTION_Review_Interval": "Where Review Interval refers to the next inventory review time, for example, the current Review Interval: 2, which means that you will not be able to replenish the stock until 2 periods later, so you need to consider whether the current inventory can meet the next two periods.",
    "ATTENTION_Lead_Time": "Lead time: In supply chain management, the interval between the receipt of a purchase order by the supplier and the delivery of the goods to the purchaser is called lead time. For example, if the lead time is 2, i.e. two periods before the goods arrive at the warehouse.",
    "GOAL": "Minimize the cost, which is calculated as follows, Cost = backlog * {stockout_cost} + inventory * {holding_cost}. Stockout cost is {cost_ratio:.1f}x holding cost, so avoid stockouts is critical.",
    "STRATEGY": "Analyze why the optimal decision is correct. Consider: 1. Inventory position analysis; 2. Demand forecast during lead time + review interval; 3. Safety stock consideration for demand and lead time variability; 4. Cost trade-off between holding and stockout (stockout cost is 9x holding cost).",
    "OUTPUT_RULE": "Please provide your reasoning in the following JSON format. Focus on explaining the optimal decision:",
    "OUTPUT_FORMAT": {{
        "THOUGHTS": "Step-by-step reasoning explaining the optimal decision (max 200 words)"
    }}
}}
"""


class DeepSeekClient:
    
    def __init__(self, api_key: str = None, base_url: str = None):
        self.api_key = api_key or DEEPSEEK_CONFIG['api_key']
        self.base_url = base_url or DEEPSEEK_CONFIG['base_url']
        self.timeout = DEEPSEEK_CONFIG.get('timeout', 180)
        self.max_retries = DEEPSEEK_CONFIG.get('max_retries', 3)
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
    
    async def call_api(self, 
                       prompt: str, 
                       model: str = None,
                       temperature: float = None,
                       max_tokens: int = None) -> str:
        
        model = model or DEEPSEEK_CONFIG['model_agent1']
        temperature = temperature or DEEPSEEK_CONFIG['temperature']
        max_tokens = max_tokens or DEEPSEEK_CONFIG['max_tokens']
        
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        last_error = None
        for attempt in range(self.max_retries):
            try:
                timeout = aiohttp.ClientTimeout(total=self.timeout)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(url, headers=self.headers, json=payload) as response:
                        if response.status == 200:
                            result = await response.json()
                            return result['choices'][0]['message']['content']
                        else:
                            error_text = await response.text()
                            raise Exception(f"API Error {response.status}: {error_text}")
            except asyncio.TimeoutError:
                last_error = f"Timeout after {self.timeout}s (attempt {attempt+1}/{self.max_retries})"
                print(f"  {last_error}, retrying...")
                await asyncio.sleep(2)  
            except Exception as e:
                last_error = str(e)
                print(f"  Error: {last_error} (attempt {attempt+1}/{self.max_retries}), retrying...")
                await asyncio.sleep(2)
        
        raise Exception(f"API failed after {self.max_retries} retries: {last_error}")



def build_agent_prompt(state: InventoryState, 
                       action_history: List[int] = None,
                       holding_cost: float = 1,
                       stockout_cost: float = 9) -> str:
    
    cost_ratio = stockout_cost / holding_cost if holding_cost > 0 else 9
    
  
    if action_history:
        start_idx = max(0, len(action_history) - 10)
        context_parts = []
        for i, a in enumerate(action_history[-10:]):
            actual_step = start_idx + i + 1
            context_parts.append(f"step{actual_step}: order {a}")
        context = ', '.join(context_parts)
    else:
        context = "No previous actions in this episode"
    
    prompt = AGENT_PROMPT_TEMPLATE.format(
        review_interval=int(state.review_interval),
        lead_time=int(state.lead_time),
        demand=int(state.demand),
        inventory=int(state.inventory),
        backlog=int(state.backlog),
        order_sum=int(state.order_sum),
        holding_cost=holding_cost,
        stockout_cost=stockout_cost,
        cost_ratio=cost_ratio,
        context=context
    )
    
    return prompt


def build_agent2_prompt(state: InventoryState,
                        optimal_action: float,
                        optimal_S: float,
                        action_history: List[int] = None,
                        holding_cost: float = 1,
                        stockout_cost: float = 9) -> str:
    
    cost_ratio = stockout_cost / holding_cost if holding_cost > 0 else 9
    

    if action_history:
        start_idx = max(0, len(action_history) - 10)
        context_parts = []
        for i, a in enumerate(action_history[-10:]):
            actual_step = start_idx + i + 1
            context_parts.append(f"step{actual_step}: order {a}")
        context = ', '.join(context_parts)
    else:
        context = "No previous actions in this episode"
    
    prompt = AGENT2_PROMPT_TEMPLATE.format(
        review_interval=int(state.review_interval),
        lead_time=int(state.lead_time),
        demand=int(state.demand),
        inventory=int(state.inventory),
        backlog=int(state.backlog),
        order_sum=int(state.order_sum),
        optimal_action=optimal_action,
        optimal_S=optimal_S,
        holding_cost=holding_cost,
        stockout_cost=stockout_cost,
        cost_ratio=cost_ratio,
        context=context
    )
    
    return prompt



def parse_agent1_response(response: str) -> Tuple[int, str]:
    try:
        response_clean = response.replace("```json", "").replace("```", "").strip()
        result = json.loads(response_clean)
        
        order_num = int(result.get("REPLENISHMENT", {}).get("order_num", 0))
        thoughts = result.get("THOUGHTS", "")
        
        return order_num, thoughts
    except json.JSONDecodeError:
        import re
        order_match = re.search(r'"order_num"[:\s]+(\d+)', response)
        order_num = int(order_match.group(1)) if order_match else 0
        return order_num, response


def parse_agent2_response(response: str) -> str:
    try:
        response_clean = response.replace("```json", "").replace("```", "").strip()
        result = json.loads(response_clean)
        return result.get("THOUGHTS", response)
    except json.JSONDecodeError:
        return response


async def generate_one_step(env: InventoryEnvironment,
                            client: DeepSeekClient,
                            state: InventoryState,
                            action_history: List[int] = None) -> Dict:
    
    optimal_action, optimal_S = env.get_optimal_action()
    
    agent1_prompt = build_agent_prompt(
        state=state,
        action_history=action_history,
        holding_cost=env.holding_cost,
        stockout_cost=env.stockout_cost
    )
    
    try:
        agent1_response = await client.call_api(
            prompt=agent1_prompt,
            model=DEEPSEEK_CONFIG['model_agent1']
        )
        actual_action, agent1_thoughts = parse_agent1_response(agent1_response)
    except Exception as e:
        print(f"Agent1 API Error: {e}")
        actual_action = optimal_action 
    
    agent2_prompt = build_agent2_prompt(
        state=state,
        optimal_action=optimal_action,
        optimal_S=optimal_S,
        action_history=action_history,
        holding_cost=env.holding_cost,
        stockout_cost=env.stockout_cost
    )
    
    try:
        agent2_response = await client.call_api(
            prompt=agent2_prompt,
            model=DEEPSEEK_CONFIG['model_agent2']
        )
        cot = parse_agent2_response(agent2_response)
    except Exception as e:
        print(f"Agent2 API Error: {e}")
        cot = f"Optimal order quantity is {optimal_action:.0f} to minimize total cost."
    
    sample = {
        "instruction": "agent1_prompt",  
        "input": "",  
        "output": json.dumps({
            "THOUGHTS": cot,
            "REPLENISHMENT": {"order_num": int(optimal_action)}
        }, ensure_ascii=False)
    }
    
    return sample, actual_action


async def generate_training_data(seed_start: int = 0,
                                 seed_end: int = 80,
                                 output_file: str = None):
    
    import numpy as np
    
    output_file = output_file or os.path.join(TRAIN_DATA_DIR, "train_data.jsonl")
    
    client = DeepSeekClient()
    
    all_samples = []
    
    for seed in range(seed_start, seed_end):
        print(f"\n{'='*60}")
        print(f"Processing Seed {seed}/{seed_end-1}")
        print(f"{'='*60}")
        
        env = InventoryEnvironment(seed=seed)
        state = env.reset()
        
        print(f"  [Init] Demand mean={np.mean(state.demand_history):.1f}, "
              f"Lead time samples={state.lead_time_history[-5:]}")
        
        done = False
        step = 0
        seed_samples = []
        action_history = []
        
        while not done:
            print(f"  Step {step+1}/75...", end=" ")
            
            try:
                sample, action = await generate_one_step(env, client, state, action_history)
                seed_samples.append(sample)
                
                action_history.append(int(action))
                
                optimal_action, optimal_S = env.get_optimal_action()
                
                print(f"Action: {action}, Optimal: {optimal_action:.1f}, "
                      f"Inventory: {state.inventory:.0f}, Backlog: {state.backlog:.0f}")
                
                state, _, done, _ = env.step(action)
                step += 1
                
                await asyncio.sleep(1)
                
            except Exception as e:
                print(f"Error: {e}")
                optimal_action, _ = env.get_optimal_action()
                action_history.append(int(optimal_action))
                state, _, done, _ = env.step(optimal_action)
                step += 1
                
                if done:
                    break
        
        all_samples.extend(seed_samples)
        with open(output_file, 'a', encoding='utf-8') as f:
            for sample in seed_samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        print(f"  [Seed {seed} Done] Samples: {len(seed_samples)}, Total: {len(all_samples)}")
        print(f"  [Saved] {output_file}")
    
    print(f"\n{'='*60}")
    print(f"Completed! Generated {len(all_samples)} training data samples")
    print(f"Saved to: {output_file}")
    print(f"{'='*60}")
    
    return all_samples



def convert_to_llama_factory(input_file: str, output_file: str = None):
    
    output_file = output_file or input_file.replace('.jsonl', '_llama.json')
    
    samples = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            sample = json.loads(line.strip())
            samples.append({
                "instruction": sample["instruction"],
                "input": sample["input"],
                "output": sample["output"]
            })
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    
    print(f"Conversion completed: {output_file}")
    return output_file



if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate inventory management training data")
    parser.add_argument("--seed_start", type=int, default=None, help="Start seed (default: read from config file)")
    parser.add_argument("--seed_end", type=int, default=None, help="End seed (default: read from config file)")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    
    args = parser.parse_args()
    
    seed_start = args.seed_start if args.seed_start is not None else DATA_GENERATION_CONFIG['seed_start']
    seed_end = args.seed_end if args.seed_end is not None else DATA_GENERATION_CONFIG['seed_end']
    output_file = args.output or DATA_GENERATION_CONFIG['output_file']
    
    print(f"seed_start={seed_start}, seed_end={seed_end}")
    
    asyncio.run(generate_training_data(
        seed_start=seed_start,
        seed_end=seed_end,
        output_file=output_file
    ))