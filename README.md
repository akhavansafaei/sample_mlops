
## README.md

```markdown
# Medical Abstracts Text Classification

This project implements a machine learning pipeline for classifying medical abstracts into 5 different medical conditions using the Medical Abstracts TC Corpus dataset.

## Dataset
- **Source**: https://huggingface.co/datasets/TimSchopf/medical_abstracts
- **Classes**: 5 medical conditions
- **Training samples**: 11,550
- **Test samples**: 2,888
- **Total samples**: 14,438

### Medical Conditions:
1. Neoplasms (3,163 samples)
2. Digestive system diseases (1,494 samples)  
3. Nervous system diseases (1,925 samples)
4. Cardiovascular diseases (3,051 samples)
5. General pathological conditions (4,805 samples)

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download and prepare data:
```bash
python scripts/1_download_data.py
```

3. Train the model:
```bash
python scripts/2_train_model.py
```

4. Evaluate the model:
```bash
python scripts/3_evaluate_model.py
```

5. Make predictions:
```bash
python scripts/4_predict.py
```

## Model Architecture
- **Base Model**: DistilBERT
- **Task**: Multi-class text classification
- **Classes**: 5 medical conditions
- **Optimizer**: AdamW
- **Loss Function**: CrossEntropyLoss

## Citation
```bibtex
@inproceedings{schopf2022evaluating,
  title={Evaluating Unsupervised Text Classification: Zero-shot and Similarity-based Approaches},
  author={Schopf, Tim},
  booktitle={NLPIR 2022},
  year={2022}
}
```
```
