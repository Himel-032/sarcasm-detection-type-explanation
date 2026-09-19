import os
import sys
import json
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, classification_report
from tqdm import tqdm
from feature_extractor import extract_and_cache_embeddings

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

TYPE_COLUMNS = ['sarcasm', 'irony', 'satire', 'understatement', 'overstatement', 'rhetorical_question']
PRIORITY_ORDER = ['sarcasm', 'irony', 'satire', 'overstatement', 'understatement', 'rhetorical_question']

class Stage2TypeClassifier:
    def __init__(
        self,
        model_name: str = "roberta-base",
        num_labels: int = 6,
        max_len: int = 64,
        device: str = None
    ):
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_len = max_len
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = None

    def build_model(self):
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
            problem_type="multi_label_classification"
        )
        self.model.to(self.device)

    def train(
        self,
        train_csv: str = "data/splits/stage2_train.csv",
        val_csv: str = "data/splits/stage2_val.csv",
        output_dir: str = "models/stage2_classifier",
        epochs: int = 25,
        batch_size: int = 32,
        lr: float = 1e-3,
        pos_weights: list = None
    ):
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs("data/cache", exist_ok=True)

        train_df = pd.read_csv(train_csv)
        val_df = pd.read_csv(val_csv)

        train_emb = extract_and_cache_embeddings(train_csv, "data/cache/stage2_train_emb.npy", model_name=self.model_name, max_len=self.max_len, device=self.device)
        val_emb = extract_and_cache_embeddings(val_csv, "data/cache/stage2_val_emb.npy", model_name=self.model_name, max_len=self.max_len, device=self.device)

        X_train = torch.tensor(train_emb, dtype=torch.float32)
        y_train = torch.tensor(train_df[TYPE_COLUMNS].values, dtype=torch.float32)
        X_val = torch.tensor(val_emb, dtype=torch.float32)
        y_val = torch.tensor(val_df[TYPE_COLUMNS].values, dtype=torch.float32)

        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

        if self.model is None:
            self.build_model()

        head = self.model.classifier
        head.to(self.device)

        # Multi-label Binary Cross Entropy Loss with positive class weights
        if pos_weights is not None:
            pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float).to(self.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
            print(f"Stage 2 Training with Positive Class Weights: {pos_weight_tensor.cpu().numpy()}")
        else:
            criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
        best_val_f1 = -1.0
        best_head_state = None

        print(f"\nTraining Stage 2 Multi-Label Classifier Head for {epochs} epochs...")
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
                val_probs = torch.sigmoid(val_logits).cpu().numpy()
                val_preds = (val_probs >= 0.40).astype(int)
                for i in range(len(val_preds)):
                    if val_preds[i].sum() == 0:
                        val_preds[i, np.argmax(val_probs[i])] = 1

                micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(y_val.numpy(), val_preds, average='micro', zero_division=0)
                macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_val.numpy(), val_preds, average='macro', zero_division=0)

            if epoch % 5 == 0 or epoch == epochs:
                print(f"Epoch {epoch:02d}/{epochs}: Train Loss={total_loss/len(train_loader):.4f} | Val Micro-F1={micro_f1*100:.2f}% | Val Macro-F1={macro_f1*100:.2f}%")

            if macro_f1 >= best_val_f1:
                best_val_f1 = macro_f1
                best_head_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

        if best_head_state is not None:
            head.load_state_dict(best_head_state)
        self.save_model(output_dir)
        print(f"Stage 2 Training Complete! Best Validation Macro-F1: {best_val_f1*100:.2f}%")

    def evaluate_test(self, test_csv: str = "data/splits/stage2_test.csv", threshold: float = 0.4):
        test_df = pd.read_csv(test_csv)
        test_emb = extract_and_cache_embeddings(test_csv, "data/cache/stage2_test_emb.npy", model_name=self.model_name, max_len=self.max_len, device=self.device)
        
        X_test = torch.tensor(test_emb, dtype=torch.float32).to(self.device)
        y_test = test_df[TYPE_COLUMNS].values

        self.model.eval()
        with torch.no_grad():
            test_in = X_test.unsqueeze(1) if X_test.ndim == 2 else X_test
            logits = self.model.classifier(test_in)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= threshold).astype(int)
            for i in range(len(preds)):
                if preds[i].sum() == 0:
                    preds[i, np.argmax(probs[i])] = 1

        micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(y_test, preds, average='micro', zero_division=0)
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_test, preds, average='macro', zero_division=0)
        per_class_p, per_class_r, per_class_f1, support = precision_recall_fscore_support(y_test, preds, average=None, zero_division=0)

        per_class_dict = {}
        for idx, col in enumerate(TYPE_COLUMNS):
            per_class_dict[col] = {
                'precision': float(per_class_p[idx]),
                'recall': float(per_class_r[idx]),
                'f1': float(per_class_f1[idx]),
                'support': int(support[idx])
            }

        print("\n" + "=" * 80)
        print("STAGE 2: MULTI-LABEL TYPE TEST EVALUATION REPORT")
        print("=" * 80)
        print(f"Overall Micro F1-Score : {micro_f1 * 100:.2f}%")
        print(f"Overall Macro F1-Score : {macro_f1 * 100:.2f}%\n")
        
        print(f"{'Class':<22} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8} | {'Reliability'}")
        print("-" * 80)
        for col in TYPE_COLUMNS:
            info = per_class_dict[col]
            reliability = "LOW SUPPORT (<10)" if info['support'] < 10 else "RELIABLE"
            print(f"{col:<22} | {info['precision']*100:>8.2f}% | {info['recall']*100:>8.2f}% | {info['f1']*100:>8.2f}% | {info['support']:>8d} | {reliability}")
            
        print("=" * 80)
        return {
            'micro_f1': micro_f1,
            'macro_f1': macro_f1,
            'per_class': per_class_dict,
            'preds': preds,
            'labels': y_test,
            'probs': probs
        }

    def predict_types(self, text: str, threshold: float = 0.4, mode: str = "multi_label") -> list:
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
            probs = torch.sigmoid(outputs.logits).cpu().numpy()[0]

        active_indices = [i for i, p in enumerate(probs) if p >= threshold]
        if not active_indices:
            active_indices = [int(np.argmax(probs))]

        predicted_types = [TYPE_COLUMNS[i] for i in active_indices]

        if mode == "single_label_priority":
            for prio_type in PRIORITY_ORDER:
                if prio_type in predicted_types:
                    return [prio_type]
            return [predicted_types[0]]

        return predicted_types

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
    classifier = Stage2TypeClassifier(max_len=64)
    pos_weights = None
    if os.path.exists("data/splits/metadata.json"):
        with open("data/splits/metadata.json") as f:
            meta = json.load(f)
            pos_weights = [meta['type_class_weights'][c]['bce_pos_weight'] for c in TYPE_COLUMNS]
    classifier.train(epochs=25, batch_size=32, pos_weights=pos_weights)
    classifier.evaluate_test()
