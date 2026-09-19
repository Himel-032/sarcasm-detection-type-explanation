import os
import sys
import json
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from tqdm import tqdm
from feature_extractor import extract_and_cache_embeddings

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

class Stage1SarcasmDetector:
    def __init__(
        self,
        model_name: str = "roberta-base",
        max_len: int = 64,
        device: str = None
    ):
        self.model_name = model_name
        self.max_len = max_len
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = None

    def build_model(self, num_labels: int = 2):
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=num_labels
        )
        self.model.to(self.device)

    def train(
        self,
        train_csv: str = "data/splits/train.csv",
        val_csv: str = "data/splits/val.csv",
        output_dir: str = "models/stage1_detector",
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 1e-3,
        class_weights: list = None
    ):
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs("data/cache", exist_ok=True)
        
        train_df = pd.read_csv(train_csv)
        val_df = pd.read_csv(val_csv)

        # 1. Extract / Load Cached RoBERTa [CLS] Embeddings
        train_emb = extract_and_cache_embeddings(train_csv, "data/cache/train_emb.npy", model_name=self.model_name, max_len=self.max_len, device=self.device)
        val_emb = extract_and_cache_embeddings(val_csv, "data/cache/val_emb.npy", model_name=self.model_name, max_len=self.max_len, device=self.device)

        X_train = torch.tensor(train_emb, dtype=torch.float32)
        y_train = torch.tensor(train_df['sarcastic'].values, dtype=torch.long)
        X_val = torch.tensor(val_emb, dtype=torch.float32)
        y_val = torch.tensor(val_df['sarcastic'].values, dtype=torch.long)

        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        
        if self.model is None:
            self.build_model(num_labels=2)

        # Train the classification head
        head = self.model.classifier
        head.to(self.device)
        head.train()

        # Loss function with inverse-frequency class weights
        if class_weights is not None:
            weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weights_tensor)
            print(f"Stage 1 Training with Class Weights: {weights_tensor.cpu().numpy()}")
        else:
            criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
        best_val_f1 = 0.0

        print(f"\nTraining Stage 1 Classifier Head for {epochs} epochs...")
        for epoch in range(1, epochs + 1):
            head.train()
            total_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                logits = head(bx.unsqueeze(1) if bx.ndim == 2 else bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # Validation
            head.eval()
            with torch.no_grad():
                val_in = X_val.to(self.device)
                val_logits = head(val_in.unsqueeze(1) if val_in.ndim == 2 else val_in)
                val_preds = torch.argmax(val_logits, dim=1).cpu().numpy()
                acc = accuracy_score(y_val.numpy(), val_preds)
                p, r, f1, _ = precision_recall_fscore_support(y_val.numpy(), val_preds, average='macro', zero_division=0)

            if epoch % 5 == 0 or epoch == epochs:
                print(f"Epoch {epoch:02d}/{epochs}: Train Loss={total_loss/len(train_loader):.4f} | Val Acc={acc*100:.2f}% | Val Macro-F1={f1*100:.2f}%")

            if f1 >= best_val_f1:
                best_val_f1 = f1
                self.save_model(output_dir)

        print(f"Stage 1 Training Complete! Best Validation Macro-F1: {best_val_f1*100:.2f}%")

    def evaluate_test(self, test_csv: str = "data/splits/test.csv"):
        test_df = pd.read_csv(test_csv)
        test_emb = extract_and_cache_embeddings(test_csv, "data/cache/test_emb.npy", model_name=self.model_name, max_len=self.max_len, device=self.device)
        
        X_test = torch.tensor(test_emb, dtype=torch.float32).to(self.device)
        y_test = test_df['sarcastic'].values

        self.model.eval()
        with torch.no_grad():
            test_in = X_test.unsqueeze(1) if X_test.ndim == 2 else X_test
            logits = self.model.classifier(test_in)
            preds = torch.argmax(logits, dim=1).cpu().numpy()

        acc = accuracy_score(y_test, preds)
        p, r, f1, _ = precision_recall_fscore_support(y_test, preds, average='macro', zero_division=0)

        print("\n" + "=" * 80)
        print("STAGE 1: TEST SET EVALUATION REPORT")
        print("=" * 80)
        print(f"Accuracy         : {acc * 100:.2f}%")
        print(f"Macro Precision  : {p * 100:.2f}%")
        print(f"Macro Recall     : {r * 100:.2f}%")
        print(f"Macro F1-Score   : {f1 * 100:.2f}%")
        print("\nDetailed Classification Report:")
        print(classification_report(y_test, preds, target_names=['Non-Sarcastic', 'Sarcastic'], digits=4))
        print("Confusion Matrix:")
        cm = confusion_matrix(y_test, preds)
        print(cm)
        return {
            'accuracy': acc,
            'macro_precision': p,
            'macro_recall': r,
            'macro_f1': f1,
            'preds': preds,
            'labels': y_test
        }

    def predict_proba(self, text: str) -> float:
        """End-to-end inference: tokenizes raw text, passes through RoBERTa + Head -> softmax prob."""
        self.model.eval()
        inputs = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
        return float(probs[1])

    def save_model(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

    def load_model(self, model_dir: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

if __name__ == "__main__":
    detector = Stage1SarcasmDetector(max_len=64)
    class_weights = None
    if os.path.exists("data/splits/metadata.json"):
        with open("data/splits/metadata.json") as f:
            meta = json.load(f)
            class_weights = meta.get("binary_class_weights")
    detector.train(epochs=25, batch_size=64, class_weights=class_weights)
    detector.evaluate_test()
