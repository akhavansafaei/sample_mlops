#!/usr/bin/env python3
"""
Script to make predictions using the trained medical text classification model
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predictor import MedicalTextPredictor
from src.utils import setup_logging, load_config, print_class_mapping

def main():
    # Setup
    config = load_config()
    setup_logging()
    
    print("=" * 60)
    print("MEDICAL TEXT CLASSIFICATION PREDICTION")
    print("=" * 60)
    
    print_class_mapping(config)
    
    print("\n1. Loading trained model...")
    predictor = MedicalTextPredictor()
    
    print("\n2. Making predictions on sample texts...")
    
    # Sample medical abstracts for demonstration
    sample_texts = [
        "Patient presented with acute myocardial infarction. ECG showed ST-segment elevation in anterior leads. Cardiac enzymes were elevated with troponin I level of 25.3 ng/mL. Patient underwent primary percutaneous coronary intervention with stent placement in the left anterior descending artery.",
        
        "Colonoscopy revealed multiple adenomatous polyps throughout the colon. The largest polyp measured 2.5 cm in the ascending colon. Histopathological examination confirmed tubular adenoma with high-grade dysplasia. No evidence of invasive carcinoma was observed.",
        
        "MRI brain demonstrated multiple enhancing lesions in both cerebral hemispheres consistent with metastatic disease. The largest lesion measured 3.2 cm in the right frontal lobe with significant surrounding vasogenic edema. Patient has known history of lung adenocarcinoma.",
        
        "Patient complained of severe headache, neck stiffness, and photophobia. Lumbar puncture showed elevated white cell count and protein levels. CSF culture was positive for Streptococcus pneumoniae. Diagnosis of bacterial meningitis was confirmed.",
        
        "Ultrasound abdomen revealed hepatomegaly with diffuse fatty infiltration. Liver function tests showed elevated ALT and AST levels. Patient has history of alcohol abuse and presents with signs of chronic liver disease including ascites and spider angiomata."
    ]
    
    print("\nPrediction Results:")
    print("=" * 80)
    
    for i, text in enumerate(sample_texts, 1):
        result = predictor.predict(text, return_probabilities=True)
        
        print(f"\nSample {i}:")
        print("-" * 40)
        print(f"Text: {text[:100]}...")
        print(f"Predicted Condition: {result['predicted_label']}")
        print(f"Confidence: {result['confidence']:.3f}")
        
        print("All Class Probabilities:")
        sorted_probs = sorted(
            result['class_probabilities'].items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        for class_name, prob in sorted_probs:
            print(f"  {class_name:<35}: {prob:.3f}")
    
    print("\n" + "=" * 60)
    print("PREDICTION COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    # Interactive prediction mode
    print("\n" + "=" * 60)
    print("INTERACTIVE PREDICTION MODE")
    print("Enter medical abstracts for classification (type 'quit' to exit)")
    print("=" * 60)
    
    while True:
        try:
            user_input = input("\nEnter medical abstract: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            
            if not user_input:
                continue
            
            result = predictor.predict(user_input, return_probabilities=True)
            
            print(f"\nPredicted Condition: {result['predicted_label']}")
            print(f"Confidence: {result['confidence']:.3f}")
            
            print("\nTop 3 predictions:")
            sorted_probs = sorted(
                result['class_probabilities'].items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:3]
            
            for i, (class_name, prob) in enumerate(sorted_probs, 1):
                print(f"  {i}. {class_name}: {prob:.3f}")
        
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
    
    print("\nGoodbye!")

if __name__ == "__main__":
    main()