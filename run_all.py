import os
import sys

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass


# Ensure src is in python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from dataset_audit_and_split import audit_and_prepare_dataset
from distill_explanations import generate_distilled_dataset
from stage1_detector import Stage1SarcasmDetector
from stage2_classifier import Stage2TypeClassifier, TYPE_COLUMNS
from stage3_generator import Stage3ExplanationGenerator
from pipeline import ExplainableSarcasmPipeline

def main():
    print("=" * 80)
    print("THREE-STAGE EXPLAINABLE SARCASM DETECTION PIPELINE: FULL EXECUTION")
    print("=" * 80)
    
    # 1. Dataset Audit, Preprocessing, and Splitting
    meta = audit_and_prepare_dataset(csv_path="dataset.csv", output_dir="data/splits", seed=42)
    
    # 2. Stage 3 Distillation for Explanation Targets
    generate_distilled_dataset(input_split_dir="data/splits", output_split_dir="data/splits")
    
    # 3. Stage 1: Sarcasm Detector (Binary Classification)
    print("\n" + "=" * 80)
    print("STAGE 1 TRAINING & EVALUATION: SARCASM DETECTION")
    print("=" * 80)
    stage1 = Stage1SarcasmDetector(max_len=meta['max_seq_length_95th'])
    stage1.train(
        train_csv="data/splits/train.csv",
        val_csv="data/splits/val.csv",
        output_dir="models/stage1_detector",
        epochs=3,
        batch_size=16,
        lr=2e-5,
        class_weights=meta['binary_class_weights']
    )
    stage1_metrics = stage1.evaluate_test(test_csv="data/splits/test.csv")
    
    # 4. Stage 2: Sarcasm Type Classifier (Multi-Label Classification)
    print("\n" + "=" * 80)
    print("STAGE 2 TRAINING & EVALUATION: SARCASM TYPE CLASSIFICATION")
    print("=" * 80)
    pos_weights = [meta['type_class_weights'][c]['bce_pos_weight'] for c in TYPE_COLUMNS]
    stage2 = Stage2TypeClassifier(max_len=meta['max_seq_length_95th'])
    stage2.train(
        train_csv="data/splits/stage2_train.csv",
        val_csv="data/splits/stage2_val.csv",
        output_dir="models/stage2_classifier",
        epochs=3,
        batch_size=16,
        lr=3e-5,
        pos_weights=pos_weights
    )
    stage2_metrics = stage2.evaluate_test(test_csv="data/splits/stage2_test.csv")
    
    # 5. Stage 3: Sarcasm Explanation Generator (Seq2Seq Model)
    print("\n" + "=" * 80)
    print("STAGE 3 TRAINING & EVALUATION: SARCASM EXPLANATION GENERATION")
    print("=" * 80)
    stage3 = Stage3ExplanationGenerator(max_input_len=160, max_target_len=80)
    stage3.train(
        train_csv="data/splits/stage3_distilled_train.csv",
        val_csv="data/splits/stage3_distilled_val.csv",
        output_dir="models/stage3_generator",
        epochs=3,
        batch_size=8,
        lr=3e-5
    )
    stage3_metrics = stage3.evaluate_test(test_csv="data/splits/stage3_distilled_test.csv")
    
    # 6. Chained End-to-End Inference Verification
    print("\n" + "=" * 80)
    print("FULL INFERENCE PIPELINE: EVALUATING TEST EXAMPLES")
    print("=" * 80)
    pipeline = ExplainableSarcasmPipeline()
    test_cases = [
        "Oh wonderful, my laptop crashed right before I submitted my assignment.",
        "Yeah, because another 5-hour meeting is exactly what I wanted today.",
        "I passed my final exam today."
    ]
    for test_text in test_cases:
        res = pipeline.predict(test_text)
        print(pipeline.format_output(res))
        print("-" * 80)
        
    print("\n[SUCCESS] Pipeline execution, training, and evaluation finished successfully!")

if __name__ == "__main__":
    main()
