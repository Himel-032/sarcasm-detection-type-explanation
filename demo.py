import os
import sys
import argparse

# Ensure src is in python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.pipeline import ExplainableSarcasmPipeline

def main():
    parser = argparse.ArgumentParser(description="Test Custom Sentences with the Three-Stage Sarcasm Pipeline")
    parser.add_argument("text", nargs="?", type=str, default=None, help="Input sentence to analyze")
    parser.add_argument("--threshold", type=float, default=0.50, help="Sarcasm probability threshold (default: 0.50)")
    parser.add_argument("--mode", type=str, default="multi_label", choices=["multi_label", "single_label_priority"],
                        help="Type classification mode: 'multi_label' or 'single_label_priority'")
    args = parser.parse_args()

    # Initialize Pipeline (loads trained models from models/)
    pipeline = ExplainableSarcasmPipeline(threshold=args.threshold)
    print("\n" + "=" * 80)
    print("THREE-STAGE EXPLAINABLE SARCASM DETECTION PIPELINE")
    print("=" * 80)

    # 1. Single Command-Line Argument Mode
    if args.text:
        res = pipeline.predict(args.text, mode=args.mode)
        print("\n" + pipeline.format_output(res))
        print("=" * 80)
        return

    # 2. Interactive Loop Mode (if no --text argument is passed)
    print("Enter any sentence to analyze (type 'exit' or 'q' to quit):\n")
    while True:
        try:
            user_input = input("Enter text > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "q"]:
                print("Exiting pipeline demo. Goodbye!")
                break

            result = pipeline.predict(user_input, mode=args.mode)
            print("\n" + "-" * 60)
            print(pipeline.format_output(result))
            print("-" * 60 + "\n")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting pipeline demo. Goodbye!")
            break

if __name__ == "__main__":
    main()
