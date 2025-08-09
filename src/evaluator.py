"""
Model evaluator for medical text classification
"""

import torch
from torch.utils.data import DataLoader
import pandas as pd
import yaml
import os
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
from src.trainer import MedicalDataset
from src.predictor import MedicalTextPredictor
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalTextEvaluator:
    def __init__(self, model_path: str = None, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.predictor = MedicalTextPredictor(model_path, config_path)
        
    def load_test_data(self) -> pd.DataFrame:
        """Load test data"""
        processed_path = self.config['paths']['processed_data']
        test_path = os.path.join(processed_path, "test.csv")
        return pd.read_csv(test_path)
    
    def evaluate(self) -> Dict:
        """Evaluate the model on test data"""
        logger.info("Starting model evaluation...")
        
        # Load test data
        test_df = self.load_test_data()
        
        text_col = self.config['data']['text_column']
        label_col = self.config['data']['label_column']
        
        # Get predictions
        logger.info("Making predictions on test set...")
        predictions = []
        true_labels = test_df[label_col].tolist()
        
        # Predict in batches for efficiency
        batch_size = 32
        for i in range(0, len(test_df), batch_size):
            batch_texts = test_df[text_col].iloc[i:i+batch_size].tolist()
            batch_results = self.predictor.predict(batch_texts)
            
            for result in batch_results:
                predictions.append(result['predicted_class'])
        
        # Calculate metrics
        metrics = self._calculate_metrics(true_labels, predictions)
        
        # Generate reports
        self._generate_classification_report(true_labels, predictions)
        self._plot_confusion_matrix(true_labels, predictions)
        self._plot_class_distribution(test_df[label_col])
        
        return metrics
    
    def _calculate_metrics(self, true_labels: List[int], predictions: List[int]) -> Dict:
        """Calculate evaluation metrics"""
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, support = precision_recall_fscore_support(
            true_labels, predictions, average=None
        )
        
        # Overall metrics
        overall_precision = precision_recall_fscore_support(
            true_labels, predictions, average='weighted'
        )[0]
        overall_recall = precision_recall_fscore_support(
            true_labels, predictions, average='weighted'
        )[1]
        overall_f1 = precision_recall_fscore_support(
            true_labels, predictions, average='weighted'
        )[2]
        
        metrics = {
            'accuracy': accuracy,
            'overall_precision': overall_precision,
            'overall_recall': overall_recall,
            'overall_f1': overall_f1,
            'per_class_metrics': {}
        }
        
        # Per-class metrics
        for i in range(len(precision)):
            class_name = self.config['class_labels'][str(i)]
            metrics['per_class_metrics'][class_name] = {
                'precision': precision[i],
                'recall': recall[i],
                'f1': f1[i],
                'support': support[i]
            }
        
        # Log results
        logger.info(f"Overall Accuracy: {accuracy:.4f}")
        logger.info(f"Overall Precision: {overall_precision:.4f}")
        logger.info(f"Overall Recall: {overall_recall:.4f}")
        logger.info(f"Overall F1-Score: {overall_f1:.4f}")
        
        return metrics
    
    def _generate_classification_report(self, true_labels: List[int], predictions: List[int]):
        """Generate and save classification report"""
        class_names = [self.config['class_labels'][str(i)] for i in range(len(self.config['class_labels']))]
        
        report = classification_report(
            true_labels, predictions,
            target_names=class_names,
            digits=4
        )
        
        logger.info("Classification Report:")
        logger.info("\n" + report)
        
        # Save report
        os.makedirs("results", exist_ok=True)
        with open("results/classification_report.txt", "w") as f:
            f.write(report)
    
    def _plot_confusion_matrix(self, true_labels: List[int], predictions: List[int]):
        """Plot and save confusion matrix"""
        cm = confusion_matrix(true_labels, predictions)
        
        plt.figure(figsize=(10, 8))
        class_names = [self.config['class_labels'][str(i)] for i in range(len(self.config['class_labels']))]
        
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
        
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        os.makedirs("results", exist_ok=True)
        plt.savefig("results/confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.show()
        logger.info("Confusion matrix saved to results/confusion_matrix.png")
    
    def _plot_class_distribution(self, labels: pd.Series):
        """Plot class distribution in test set"""
        plt.figure(figsize=(12, 6))
        
        class_counts = labels.value_counts().sort_index()
        class_names = [self.config['class_labels'][str(i)] for i in class_counts.index]
        
        plt.bar(class_names, class_counts.values)
        plt.title('Class Distribution in Test Set')
        plt.xlabel('Medical Condition')
        plt.ylabel('Number of Samples')
        plt.xticks(rotation=45, ha='right')
        
        # Add count labels on bars
        for i, count in enumerate(class_counts.values):
            plt.text(i, count + 10, str(count), ha='center', va='bottom')
        
        plt.tight_layout()
        
        os.makedirs("results", exist_ok=True)
        plt.savefig("results/class_distribution.png", dpi=300, bbox_inches='tight')
        plt.show()
        logger.info("Class distribution plot saved to results/class_distribution.png")

def main():
    evaluator = MedicalTextEvaluator()
    metrics = evaluator.evaluate()
    
    logger.info("Evaluation completed!")
    return metrics

if __name__ == "__main__":
    main()