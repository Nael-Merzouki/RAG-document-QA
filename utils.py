import os
import json
from pathlib import Path
from typing import Dict

def setup_directories():
    directories = ["data/uploaded", "data/vector_store", "data/cache"]
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
def load_config(config_path: str = "config.json") -> Dict:
    default_config = {
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "embedding_model": "text-embedding-3-small",
        "llm_model": "gpt-4o-mini",
        "temperature": 0.1,
        "top_k": 4,
        "max_tokens": 1000
    }

    if Path(config_path).exists():
        try:
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                default_config.update(user_config)
        except Exception as e:
            print(f"Error loading config: {e}. Using defaults.")
    
    return default_config