ENV_CONFIG = {
    'demand_mean': 20.13,
    'demand_std': 5.6,
    'demand_min': 3,
    'demand_max': 37,
    'lead_time_min': 1,
    'lead_time_max': 8,
    'holding_cost': 1,
    'stockout_cost': 9,
    'planning_horizon': 75,
    'review_periods': [2, 3],
    'history_demand_len': 100,
    'history_vlt_len': 10,
}

EXPERIMENT_CONFIG = {
    'train_seed_start': 0,
    'train_seed_end': 80,
    'test_seed_start': 80,
    'test_seed_end': 100,
    'num_train_samples': 6000,
    'num_test_runs': 20,
}

DATA_GENERATION_CONFIG = {
    'seed_start': 0,
    'seed_end': 80,
    'output_file': None,
}

DEEPSEEK_CONFIG = {
    'api_key': '',
    'base_url': 'https://api.deepseek.com/v1',
    'model_agent1': 'deepseek-chat',
    'model_agent2': 'deepseek-chat',
    'temperature': 0.7,
    'max_tokens': 2048,
    'timeout': 180,
    'max_retries': 3,
}

LOCAL_MODEL_CONFIG = {
    'base_model': {
        'base_url': 'http://localhost:8000/v1',
        'model_name': 'Qwen2.5-7B-Instruct',
        'api_key': 'EMPTY',
    },
    'finetuned_model': {
        'base_url': 'http://localhost:8000/v1',
        'model_name': 'Qwen2.5-7B-Instruct-lora',
        'api_key': 'EMPTY',
    },
    'timeout': 120,
    'max_retries': 3,
}


LORA_CONFIG = {
    'base_model': 'Qwen/Qwen2.5-7B-Instruct',
    'lora_r': 16,
    'lora_alpha': 32,
    'lora_dropout': 0.05,
    'learning_rate': 1e-4,
    'num_epochs': 3,
    'batch_size': 8,
    'gradient_accumulation_steps': 4,
}


import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
TRAIN_DATA_DIR = os.path.join(OUTPUT_DIR, 'train_data')
TEST_DATA_DIR = os.path.join(OUTPUT_DIR, 'test_data')

os.makedirs(TRAIN_DATA_DIR, exist_ok=True)
os.makedirs(TEST_DATA_DIR, exist_ok=True)
