#!/usr/bin/env python3
"""
Script to train the medical text classification model
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_splitter import DataSplitter
from src.trainer import MedicalTextTrainer
from src.utils import setup_logging, set_seed, load_config, print_class_mapping
import time

def main():
    # Setup
    config = load_config()
    setup_logging()
    set_seed(42)
    
    print("=" * 60)
    print("MEDICAL TEXT CLASSIFICATION TRAINING")
    print("=" * 60)
    
    print_class_mapping(config)
    
    print("\n1. Creating train/validation splits...")
    splitter = DataSplitter()
    splitter.create_train_val_split(test_size=0.2)
    
    print("\n2. Initializing trainer...")
    trainer = MedicalTextTrainer()
    
    print(f"\n3. Starting training with {config['model']['name']}...")
    print(f"   - Epochs: {config['training']['num_epochs']}")
    print(f"   - Batch size: {config['training']['batch_size']}")
    print(f"   - Learning rate: {config['training']['learning_rate']}")
    
    start_time = time.time()
    trainer.train()
    training_time = time.time() - start_time
    
    print(f"\n4. Training completed in {training_time/60:.1f} minutes")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("Best model saved to models/saved/best_model/")
    print("=" * 60)

if __name__ == "__main__":
    main()