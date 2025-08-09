"""
Data splitter for creating train/validation splits
"""

import pandas as pd
import yaml
import os
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedShuffleSplit
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataSplitter:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.processed_data_path = self.config['paths']['processed_data']
    
    def load_train_data(self) -> pd.DataFrame:
        """Load the training data"""
        train_path = os.path.join(self.processed_data_path, "train.csv")
        return pd.read_csv(train_path)
    
    def create_train_val_split(self, test_size: float = 0.2, random_state: int = 42) -> None:
        """Create train/validation split from training data"""
        logger.info("Creating train/validation split...")
        
        # Load training data
        train_df = self.load_train_data()
        
        # Stratified split to maintain class balance
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        
        text_col = self.config['data']['text_column']
        label_col = self.config['data']['label_column']
        
        train_idx, val_idx = next(sss.split(train_df[text_col], train_df[label_col]))
        
        train_split = train_df.iloc[train_idx].copy()
        val_split = train_df.iloc[val_idx].copy()
        
        # Save splits
        train_split_path = os.path.join(self.processed_data_path, "train_split.csv")
        val_split_path = os.path.join(self.processed_data_path, "val_split.csv")
        
        train_split.to_csv(train_split_path, index=False)
        val_split.to_csv(val_split_path, index=False)
        
        logger.info(f"Train split: {len(train_split)} samples")
        logger.info(f"Validation split: {len(val_split)} samples")
        logger.info(f"Saved to {train_split_path} and {val_split_path}")
        
        # Show class distribution
        self._show_split_distribution(train_split, val_split)
    
    def _show_split_distribution(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
        """Show class distribution for train/val splits"""
        label_col = self.config['data']['label_column']
        
        logger.info("\nClass distribution in splits:")
        
        train_dist = train_df[label_col].value_counts().sort_index()
        val_dist = val_df[label_col].value_counts().sort_index()
        
        for label_idx in sorted(train_dist.index):
            class_name = self.config['class_labels'][str(label_idx)]
            train_count = train_dist.get(label_idx, 0)
            val_count = val_dist.get(label_idx, 0)
            
            logger.info(f"  {class_name}:")
            logger.info(f"    Train: {train_count} ({train_count/len(train_df)*100:.1f}%)")
            logger.info(f"    Val: {val_count} ({val_count/len(val_df)*100:.1f}%)")

def main():
    splitter = DataSplitter()
    splitter.create_train_val_split(test_size=0.2)
    logger.info("Data splitting completed!")

if __name__ == "__main__":
    main()