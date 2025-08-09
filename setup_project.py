#!/usr/bin/env python3
"""
Setup script to create the medical text classification project structure
"""

import os
import yaml

def create_directories():
    """Create all necessary directories"""
    directories = [
        'data/raw',
        'data/processed', 
        'models/saved',
        'src',
        'scripts',
        'results',
        'logs'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")

def create_init_files():
    """Create __init__.py files"""
    init_files = [
        'src/__init__.py',
        'scripts/__init__.py'
    ]
    
    # Content for src/__init__.py
    src_init_content = '''"""
Medical Text Classification Package
"""

__version__ = "1.0.0"
__author__ = "Medical ML Team"

# Import main classes
from .data_downloader import MedicalDataDownloader
from .data_splitter import DataSplitter
from .trainer import MedicalTextTrainer
from .predictor import MedicalTextPredictor
from .evaluator import MedicalTextEvaluator

__all__ = [
    'MedicalDataDownloader',
    'DataSplitter', 
    'MedicalTextTrainer',
    'MedicalTextPredictor',
    'MedicalTextEvaluator'
]
'''

    # Content for scripts/__init__.py
    scripts_init_content = '''"""
Scripts package for medical text classification
"""
'''

    # Create src/__init__.py
    with open('src/__init__.py', 'w') as f:
        f.write(src_init_content)
    print("Created: src/__init__.py")
    
    # Create scripts/__init__.py
    with open('scripts/__init__.py', 'w') as f:
        f.write(scripts_init_content)
    print("Created: scripts/__init__.py")

def create_config():
    """Create config.yaml file"""
    config = {
        'model': {
            'name': 'distilbert-base-uncased',
            'max_length': 512,
            'num_classes': 5
        },
        'training': {
            'batch_size': 16,
            'learning_rate': 2e-5,
            'num_epochs': 3,
            'weight_decay': 0.01,
            'warmup_steps': 500,
            'save_steps': 1000,
            'eval_steps': 500
        },
        'data': {
            'dataset_name': 'TimSchopf/medical_abstracts',
            'train_split': 'train',
            'test_split': 'test',
            'text_column': 'medical_abstract',
            'label_column': 'condition_label'
        },
        'paths': {
            'raw_data': 'data/raw/',
            'processed_data': 'data/processed/',
            'model_save': 'models/saved/'
        },
        'class_labels': {
            '0': 'Neoplasms',
            '1': 'Digestive system diseases',
            '2': 'Nervous system diseases',
            '3': 'Cardiovascular diseases',
            '4': 'General pathological conditions'
        }
    }
    
    with open('config.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
    print("Created: config.yaml")

def create_requirements():
    """Create requirements.txt file"""
    requirements = """torch>=1.12.0
transformers>=4.20.0
datasets>=2.3.0
scikit-learn>=1.1.0
pandas>=1.4.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
tqdm>=4.64.0
pyyaml>=6.0
"""
    
    with open('requirements.txt', 'w') as f:
        f.write(requirements)
    print("Created: requirements.txt")

def main():
    print("Setting up Medical Text Classification Project...")
    print("=" * 50)
    
    create_directories()
    create_init_files()
    create_config()
    create_requirements()
    
    print("=" * 50)
    print("Project setup completed successfully!")
    print("\nNext steps:")
    print("1. Install requirements: pip install -r requirements.txt")
    print("2. Run data download: python scripts/1_download_data.py")

if __name__ == "__main__":
    main()
