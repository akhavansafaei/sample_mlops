#!/usr/bin/env python3
"""
Script to download and preprocess medical abstracts data
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_downloader import MedicalDataDownloader
from src.utils import setup_logging, set_seed, create_directories, load_config

def main():
    # Setup
    config = load_config()
    setup_logging()
    set_seed(42)
    create_directories(config)
    
    print("=" * 60)
    print("MEDICAL ABSTRACTS DATA DOWNLOAD")
    print("=" * 60)
    
    # Download and process data
    downloader = MedicalDataDownloader()
    
    print("\n1. Downloading dataset from HuggingFace...")
    raw_data = downloader.download_data()
    
    print("\n2. Preprocessing data...")
    processed_data = downloader.preprocess_data(raw_data)
    
    print("\n3. Saving processed data...")
    downloader.save_data(processed_data)
    
    print("\n4. Data statistics:")
    downloader.get_class_distribution(processed_data)
    
    print("\n" + "=" * 60)
    print("DATA DOWNLOAD COMPLETED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    main()