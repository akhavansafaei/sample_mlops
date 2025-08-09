#!/usr/bin/env python3
"""
Script to evaluate the trained medical text classification model
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluator import MedicalTextEvaluator
from src.utils import setup_logging, load_config, print_class_mapping

def main():
    # Setup
    config = load_config()
    setup_logging()
    
    print("=" * 60)
    print("MEDICAL TEXT CLASSIFICATION EVALUATION")
    print("=" * 60)
    
    print_class_mapping(config)
    
    print("\n1. Loading trained model...")
    evaluator = MedicalTextEvaluator()
    
    print("\n2. Evaluating on test set...")
    metrics = evaluator.evaluate()
    
    print("\n3. Evaluation Results:")
    print("-" * 40)
    print(f"Overall Accuracy: {metrics['accuracy']:.4f}")
    print(f"Overall Precision: {metrics['overall_precision']:.4f}")
    print(f"Overall Recall: {metrics['overall_recall']:.4f}")
    print(f"Overall F1-Score: {metrics['overall_f1']:.4f}")
    
    print("\n4. Per-Class Results:")
    print("-" * 40)
    for class_name, class_metrics in metrics['per_class_metrics'].items():
        print(f"{class_name}:")
        print(f"  Precision: {class_metrics['precision']:.4f}")
        print(f"  Recall: {class_metrics['recall']:.4f}")
        print(f"  F1-Score: {class_metrics['f1']:.4f}")
        print(f"  Support: {class_metrics['support']}")
        print()
    
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED SUCCESSFULLY!")
    print("Results saved to results/ directory")
    print("=" * 60)

if __name__ == "__main__":
    main()