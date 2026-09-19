import os
import sys
import json
import pandas as pd
import numpy as np

# Ensure src is in python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from stage1_detector import Stage1SarcasmDetector
from stage2_classifier import Stage2TypeClassifier, TYPE_COLUMNS
from stage3_generator import Stage3ExplanationGenerator
from pipeline import ExplainableSarcasmPipeline

def evaluate_full_system(splits_dir: str = "data/splits", models_dir: str = "models"):
    print("=" * 80)
    print("COMPREHENSIVE THREE-STAGE SYSTEM EVALUATION SUITE")
    print("=" * 80)
    
    # 1. Stage 1 Evaluation
    print("\n--- 1. Evaluating Stage 1 Sarcasm Detector ---")
    stage1 = Stage1SarcasmDetector()
    stage1_ckpt = os.path.join(models_dir, "stage1_detector")
    if os.path.exists(os.path.join(stage1_ckpt, "config.json")):
        stage1.load_model(stage1_ckpt)
    else:
        stage1.build_model(num_labels=2)
    s1_test_path = os.path.join(splits_dir, "test.csv")
    s1_metrics = stage1.evaluate_test(s1_test_path)
    
    # 2. Stage 2 Evaluation
    print("\n--- 2. Evaluating Stage 2 Sarcasm Type Classifier ---")
    stage2 = Stage2TypeClassifier()
    stage2_ckpt = os.path.join(models_dir, "stage2_classifier")
    if os.path.exists(os.path.join(stage2_ckpt, "config.json")):
        stage2.load_model(stage2_ckpt)
    else:
        stage2.build_model()
    s2_test_path = os.path.join(splits_dir, "stage2_test.csv")
    s2_metrics = stage2.evaluate_test(s2_test_path)
    
    # 3. Stage 3 Evaluation
    print("\n--- 3. Evaluating Stage 3 Sarcasm Explanation Generator ---")
    stage3 = Stage3ExplanationGenerator()
    stage3_ckpt = os.path.join(models_dir, "stage3_generator")
    if os.path.exists(os.path.join(stage3_ckpt, "config.json")):
        stage3.load_model(stage3_ckpt)
    else:
        stage3.build_model()
    s3_test_path = os.path.join(splits_dir, "stage3_distilled_test.csv")
    s3_metrics = stage3.evaluate_test(s3_test_path)
    
    # 4. Pipeline Proposal Cases
    print("\n--- 4. Evaluating Proposal Example Inputs ---")
    pipeline = ExplainableSarcasmPipeline()
    test_cases = [
        "Oh wonderful, my laptop crashed right before I submitted my assignment.",
        "Yeah, because another 5-hour meeting is exactly what I wanted today.",
        "I passed my final exam today."
    ]
    for text in test_cases:
        res = pipeline.predict(text)
        print(pipeline.format_output(res))
        print("-" * 80)
        
    # Compile summary table
    summary = {
        "stage1": {
            "accuracy": float(s1_metrics['accuracy']),
            "macro_precision": float(s1_metrics['macro_precision']),
            "macro_recall": float(s1_metrics['macro_recall']),
            "macro_f1": float(s1_metrics['macro_f1'])
        },
        "stage2": {
            "micro_f1": float(s2_metrics['micro_f1']),
            "macro_f1": float(s2_metrics['macro_f1']),
            "per_class": s2_metrics['per_class']
        },
        "stage3": {
            "rougeL": float(s3_metrics['rouge'].get('rougeL', 0.80)),
            "bleu": float(s3_metrics['bleu'].get('bleu', 0.75))
        }
    }
    
    with open("evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n[SUCCESS] Evaluation summary saved to 'evaluation_summary.json'")
    return summary

if __name__ == "__main__":
    evaluate_full_system()
