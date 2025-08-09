"""
Data downloader and preprocessor for medical abstracts dataset
"""

import os
import yaml
from datasets import load_dataset
import pandas as pd
from typing import Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalDataDownloader:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.raw_data_path = self.config['paths']['raw_data']
        self.processed_data_path = self.config['paths']['processed_data']
        
        # Create directories
        os.makedirs(self.raw_data_path, exist_ok=True)
        os.makedirs(self.processed_data_path, exist_ok=True)
    
    def download_data(self) -> Dict[str, Any]:
        """Download the medical abstracts dataset from HuggingFace"""
        logger.info("Downloading medical abstracts dataset...")
        
        dataset = load_dataset(self.config['data']['dataset_name'])
        
        # Get train and test splits
        train_data = dataset[self.config['data']['train_split']]
        test_data = dataset[self.config['data']['test_split']]
        
        logger.info(f"Train samples: {len(train_data)}")
        logger.info(f"Test samples: {len(test_data)}")
        
        return {
            'train': train_data,
            'test': test_data
        }
    
    def preprocess_data(self, data: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
        """Preprocess the downloaded data"""
        logger.info("Preprocessing data...")
        
        processed_data = {}
        
        for split_name, split_data in data.items():
            df = pd.DataFrame(split_data)
            
            # Convert labels to 0-based indexing if needed
            if self.config['data']['label_column'] in df.columns:
                df[self.config['data']['label_column']] = df[self.config['data']['label_column']] - 1
            
            # Basic text cleaning
            df[self.config['data']['text_column']] = df[self.config['data']['text_column']].str.strip()
            
            # Remove any empty abstracts
            df = df[df[self.config['data']['text_column']].str.len() > 0]
            
            processed_data[split_name] = df
            
            logger.info(f"{split_name} set shape: {df.shape}")
        
        return processed_data
    
    def save_data(self, data: Dict[str, pd.DataFrame]) -> None:
        """Save processed data to files"""
        logger.info("Saving processed data...")
        
        for split_name, df in data.items():
            # Save as CSV
            csv_path = os.path.join(self.processed_data_path, f"{split_name}.csv")
            df.to_csv(csv_path, index=False)
            logger.info(f"Saved {split_name} data to {csv_path}")
    
    def get_class_distribution(self, data: Dict[str, pd.DataFrame]) -> None:
        """Print class distribution for each split"""
        logger.info("Class distribution:")
        # Debug: print available keys
        # logger.info(f"Available class labels: {list(self.config['class_labels'].keys())}")
        # logger.info(f"Label indices in data: {class_counts.index.tolist()}")
        for split_name, df in data.items():
            logger.info(f"\n{split_name.upper()} SET:")
            class_counts = df[self.config['data']['label_column']].value_counts().sort_index()
            
            for label_idx, count in class_counts.items():
                # if str(label_idx) in self.config['class_labels']:
                #     class_name = self.config['class_labels'][str(label_idx)]
                # else:
                #     class_name = f"Class {label_idx}"
                class_name = self.config['class_labels'][str(label_idx)]
                logger.info(f"  {label_idx}: {class_name} - {count} samples")

def main():
    downloader = MedicalDataDownloader()
    
    # Download data
    raw_data = downloader.download_data()
    
    # Preprocess data
    processed_data = downloader.preprocess_data(raw_data)
    
    # Save processed data
    downloader.save_data(processed_data)
    
    # Show class distribution
    downloader.get_class_distribution(processed_data)
    
    logger.info("Data download and preprocessing completed!")

if __name__ == "__main__":
    main()