"""
Model predictor for medical text classification
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import yaml
import os
import numpy as np
from typing import List, Dict, Union
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalTextPredictor:
    def __init__(self, model_path: str = None, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Determine model path
        if model_path is None:
            model_path = os.path.join(self.config['paths']['model_save'], "best_model")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"Model loaded from {model_path}")
    
    def predict(self, texts: Union[str, List[str]], return_probabilities: bool = False) -> Union[Dict, List[Dict]]:
        """
        Predict medical condition for given text(s)
        
        Args:
            texts: Single text string or list of text strings
            return_probabilities: Whether to return class probabilities
            
        Returns:
            Dictionary with prediction results
        """
        # Handle single text input
        if isinstance(texts, str):
            texts = [texts]
            single_input = True
        else:
            single_input = False
        
        results = []
        
        with torch.no_grad():
            for text in texts:
                # Tokenize
                inputs = self.tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=self.config['model']['max_length'],
                    return_tensors='pt'
                )
                
                # Move to device
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Predict
                outputs = self.model(**inputs)
                logits = outputs.logits
                
                # Get predictions
                probabilities = torch.nn.functional.softmax(logits, dim=-1)
                predicted_class = torch.argmax(logits, dim=-1).item()
                confidence = probabilities[0][predicted_class].item()
                
                # Prepare result
                result = {
                    'text': text,
                    'predicted_class': predicted_class,
                    'predicted_label': self.config['class_labels'][str(predicted_class)],
                    'confidence': confidence
                }
                
                if return_probabilities:
                    class_probabilities = {}
                    for i, prob in enumerate(probabilities[0]):
                        class_name = self.config['class_labels'][str(i)]
                        class_probabilities[class_name] = prob.item()
                    result['class_probabilities'] = class_probabilities
                
                results.append(result)
        
        # Return single result if single input
        return results[0] if single_input else results
    
    def predict_batch(self, texts: List[str], batch_size: int = 16) -> List[Dict]:
        """Predict in batches for better efficiency with large datasets"""
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_results = self.predict(batch_texts)
            results.extend(batch_results)
        
        return results

def main():
    # Example usage
    predictor = MedicalTextPredictor()
    
    # Sample medical abstracts for testing
    sample_texts = [
        "Patient presented with chest pain and shortness of breath. ECG showed ST elevation in leads V2-V4.",
        "Colonoscopy revealed multiple polyps in the ascending colon. Histology confirmed adenomatous changes.",
        "MRI brain showed multiple enhancing lesions consistent with metastatic disease.",
        "Patient complained of severe headache and visual disturbances. CT scan revealed intracranial hemorrhage.",
        "Abdominal pain and elevated liver enzymes. Ultrasound showed hepatomegaly and fatty infiltration."
    ]
    
    logger.info("Making predictions on sample texts...")
    
    for text in sample_texts:
        result = predictor.predict(text, return_probabilities=True)
        
        print(f"\nText: {text[:100]}...")
        print(f"Predicted: {result['predicted_label']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print("Class probabilities:")
        for class_name, prob in result['class_probabilities'].items():
            print(f"  {class_name}: {prob:.3f}")

if __name__ == "__main__":
    main()