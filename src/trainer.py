"""
Model trainer for medical text classification
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
import pandas as pd
import yaml
import os
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts.iloc[idx])
        label = self.labels.iloc[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class MedicalTextTrainer:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.config['model']['name'])
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.config['model']['name'],
            num_labels=self.config['model']['num_classes']
        ).to(self.device)
    
    def load_data(self):
        """Load training and validation data"""
        processed_path = self.config['paths']['processed_data']
        
        train_df = pd.read_csv(os.path.join(processed_path, "train_split.csv"))
        val_df = pd.read_csv(os.path.join(processed_path, "val_split.csv"))
        
        text_col = self.config['data']['text_column']
        label_col = self.config['data']['label_column']
        
        # Create datasets
        train_dataset = MedicalDataset(
            train_df[text_col], train_df[label_col],
            self.tokenizer, self.config['model']['max_length']
        )
        
        val_dataset = MedicalDataset(
            val_df[text_col], val_df[label_col],
            self.tokenizer, self.config['model']['max_length']
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False
        )
        
        return train_loader, val_loader
    
    def train(self):
        """Train the model"""
        logger.info("Starting training...")
        
        # Load data
        train_loader, val_loader = self.load_data()
        
        # Setup optimizer and scheduler
        optimizer = AdamW(
            self.model.parameters(),
            # lr=self.config['training']['learning_rate'],
            lr=float(self.config['training']['learning_rate']),
            weight_decay=float(self.config['training']['weight_decay'])
            # weight_decay=self.config['training']['weight_decay']
        )
        total_steps = len(train_loader) * self.config['training']['num_epochs']
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.config['training']['warmup_steps'],
            num_training_steps=total_steps
        )
        
        best_val_f1 = 0
        
        for epoch in range(self.config['training']['num_epochs']):
            logger.info(f"Epoch {epoch + 1}/{self.config['training']['num_epochs']}")
            
            # Training phase
            train_loss = self._train_epoch(train_loader, optimizer, scheduler)
            
            # Validation phase
            val_loss, val_acc, val_f1 = self._validate_epoch(val_loader)
            
            logger.info(f"Train Loss: {train_loss:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            # Save best model
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                self.save_model("best_model")
                logger.info(f"New best model saved with F1: {best_val_f1:.4f}")
        
        logger.info("Training completed!")
    
    def _train_epoch(self, train_loader, optimizer, scheduler):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            optimizer.zero_grad()
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        return total_loss / len(train_loader)
    
    def _validate_epoch(self, val_loader):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                total_loss += outputs.loss.item()
                
                predictions = torch.argmax(outputs.logits, dim=-1)
                all_preds.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        return avg_loss, accuracy, f1
    
    def save_model(self, name: str):
        """Save the model and tokenizer"""
        save_path = os.path.join(self.config['paths']['model_save'], name)
        os.makedirs(save_path, exist_ok=True)
        
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        
        logger.info(f"Model saved to {save_path}")

def main():
    trainer = MedicalTextTrainer()
    trainer.train()

if __name__ == "__main__":
    main()