"""
Utility functions for medical text classification project
"""

import torch
import random
import numpy as np
import yaml
import os
from typing import Dict, Any, List
import logging
from datetime import datetime

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def save_config(config: Dict[str, Any], config_path: str = "config.yaml"):
    """Save configuration to YAML file"""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)

def setup_logging(log_file: str = None, level: int = logging.INFO):
    """Setup logging configuration"""
    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"logs/training_{timestamp}.log"
    
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def count_parameters(model):
    """Count the number of trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_device():
    """Get the best available device"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device

def create_directories(config: Dict[str, Any]):
    """Create necessary directories based on config"""
    paths_to_create = [
        config['paths']['raw_data'],
        config['paths']['processed_data'],
        config['paths']['model_save'],
        "results",
        "logs"
    ]
    
    for path in paths_to_create:
        os.makedirs(path, exist_ok=True)

def print_class_mapping(config: Dict[str, Any]):
    """Print class label mapping"""
    print("Class Label Mapping:")
    print("-" * 50)
    for idx, label in config['class_labels'].items():
        print(f"Class {idx}: {label}")
    print("-" * 50)

def format_time(seconds: float) -> str:
    """Format time in seconds to human readable format"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        seconds = seconds % 60
        return f"{int(minutes)}m {seconds:.1f}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        seconds = seconds % 60
        return f"{int(hours)}h {int(minutes)}m {seconds:.1f}s"

def validate_config(config: Dict[str, Any]) -> bool:
    """Validate configuration parameters"""
    required_keys = [
        'model', 'training', 'data', 'paths', 'class_labels'
    ]
    
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: {key}")
    
    # Validate model config
    model_required = ['name', 'max_length', 'num_classes']
    for key in model_required:
        if key not in config['model']:
            raise ValueError(f"Missing required model config key: {key}")
    
    # Validate training config
    training_required = ['batch_size', 'learning_rate', 'num_epochs']
    for key in training_required:
        if key not in config['training']:
            raise ValueError(f"Missing required training config key: {key}")
    
    return True

class EarlyStopping:
    """Early stopping utility"""
    def __init__(self, patience: int = 5, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
        
        return self.early_stop

def medical_text_preprocessing(text: str) -> str:
    """Basic preprocessing for medical texts"""
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Basic medical abbreviation normalization (extend as needed)
    abbreviations = {
        'pt': 'patient',
        'pts': 'patients',
        'hx': 'history',
        'dx': 'diagnosis',
        'tx': 'treatment',
        'sx': 'symptoms',
        'mg': 'milligram',
        'ml': 'milliliter',
        'w/': 'with',
        'w/o': 'without',
        's/p': 'status post',
        'r/o': 'rule out'
    }
    
    words = text.lower().split()
    processed_words = []
    
    for word in words:
        if word in abbreviations:
            processed_words.append(abbreviations[word])
        else:
            processed_words.append(word)
    
    return ' '.join(processed_words)