import os
import sys
from preprocessing import clean_text
from stage1_detector import Stage1SarcasmDetector
from stage2_classifier import Stage2TypeClassifier
from stage3_generator import Stage3ExplanationGenerator

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass


class ExplainableSarcasmPipeline:
    def __init__(
        self,
        stage1_path: str = "models/stage1_detector",
        stage2_path: str = "models/stage2_classifier",
        stage3_path: str = "models/stage3_generator",
        threshold: float = 0.50
    ):
        self.threshold = threshold
        
        print("Initializing Three-Stage Explainable Sarcasm Pipeline...")
        self.stage1 = Stage1SarcasmDetector()
        if os.path.exists(os.path.join(stage1_path, "config.json")):
            print(f"Loading Stage 1 model from '{stage1_path}'...")
            self.stage1.load_model(stage1_path)
        else:
            print("Stage 1 checkpoint not found locally. Initializing base model...")
            self.stage1.build_model(num_labels=2)
            
        self.stage2 = Stage2TypeClassifier()
        if os.path.exists(os.path.join(stage2_path, "config.json")):
            print(f"Loading Stage 2 model from '{stage2_path}'...")
            self.stage2.load_model(stage2_path)
        else:
            print("Stage 2 checkpoint not found locally. Initializing base model...")
            self.stage2.build_model()
            
        self.stage3 = Stage3ExplanationGenerator()
        if os.path.exists(os.path.join(stage3_path, "config.json")):
            print(f"Loading Stage 3 model from '{stage3_path}'...")
            self.stage3.load_model(stage3_path)
        else:
            print("Stage 3 checkpoint not found locally. Initializing base model...")
            self.stage3.build_model()

    def predict(self, text: str, mode: str = "multi_label") -> dict:
        """
        Executes the three-stage explainable pipeline on raw social media text.
        
        Parameters:
            text (str): Raw input text.
            mode (str): 'multi_label' (default) or 'single_label_priority'
            
        Returns:
            dict: Structured prediction dictionary.
        """
        # Step 0: Preprocessing & Normalization
        text_clean = clean_text(text)
        
        # Stage 1: Sarcasm Detection (Binary Classification)
        sarcasm_prob = self.stage1.predict_proba(text_clean)
        
        if sarcasm_prob < self.threshold:
            confidence = (1.0 - sarcasm_prob) * 100.0
            return {
                "raw_text": text,
                "sarcastic": False,
                "confidence": confidence,
                "types": None,
                "explanation": None
            }
            
        # Stage 2: Sarcasm Type Classification (Conditional on Stage 1 Sarcastic = True)
        confidence = sarcasm_prob * 100.0
        predicted_types = self.stage2.predict_types(text_clean, threshold=0.40, mode=mode)
        
        # Stage 3: Sarcasm Explanation Generation (Strictly conditioned on Stage 2 Type)
        explanation = self.stage3.generate_explanation(text_clean, predicted_types)
        
        return {
            "raw_text": text,
            "sarcastic": True,
            "confidence": confidence,
            "types": predicted_types,
            "explanation": explanation
        }

    def format_output(self, result: dict) -> str:
        """
        Formats pipeline prediction exactly into the required project specification.
        """
        output_lines = [f"Input: {result['raw_text']}"]
        
        if not result["sarcastic"]:
            output_lines.append(f"Sarcasm: NO — Confidence: {result['confidence']:.1f}%")
        else:
            output_lines.append(f"Sarcasm: YES — Confidence: {result['confidence']:.1f}%")
            types_str = ", ".join(result["types"]) if isinstance(result["types"], list) else str(result["types"])
            output_lines.append(f"Type: {types_str}")
            output_lines.append(f"Explanation: {result['explanation']}")
            
        return "\n".join(output_lines)

def run_test_examples():
    """Runs the 3 required proposal examples through the pipeline."""
    pipeline = ExplainableSarcasmPipeline()
    
    test_cases = [
        "Oh wonderful, my laptop crashed right before I submitted my assignment.",
        "Yeah, because another 5-hour meeting is exactly what I wanted today.",
        "I passed my final exam today."
    ]
    
    print("\n" + "=" * 80)
    print("DEMO TEST CASES: THREE-STAGE EXPLAINABLE PIPELINE OUTPUT")
    print("=" * 80)
    for test_text in test_cases:
        res = pipeline.predict(test_text)
        print(pipeline.format_output(res))
        print("-" * 80)

if __name__ == "__main__":
    run_test_examples()
