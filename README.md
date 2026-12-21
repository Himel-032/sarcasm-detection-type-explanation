# Three-Stage Explainable Sarcasm Detection

An end-to-end NLP project that detects sarcasm in social-media text, identifies the rhetorical type, and generates a short explanation grounded in the text and its intended meaning. The staged design makes predictions more interpretable than a standalone binary classifier.

## How it works

1. **Sarcasm detection:** a RoBERTa-based binary classifier estimates whether the input is sarcastic and returns a confidence score.
2. **Type classification:** for inputs classified as sarcastic, a multi-label classifier predicts one or more of six categories: sarcasm, irony, satire, understatement, overstatement, and rhetorical question. An optional priority-based single-label mode is available.
3. **Explanation generation:** a sequence-to-sequence model produces an explanation conditioned on the input and predicted type(s).

Text is normalized before inference, including URL and mention normalization, repeated-punctuation cleanup, and repair of common mojibake. The project includes a command-line demo, a Tkinter GUI, a training/evaluation pipeline, and a Jupyter notebook.

## Repository contents

- `dataset.csv` — labeled dataset used for training and evaluation.
- `src/` — preprocessing, data preparation, model stages, and inference pipeline.
- `run_all.py` — prepares the data, trains the three stages, and runs example predictions.
- `demo.py` — command-line inference demo with interactive mode.
- `gui_app.py` — desktop GUI for entering and reviewing predictions.
- `evaluate_all.py` — evaluates the stages and writes `evaluation_summary.json`.
- `Sarcasm_Detection_Pipeline_Notebook.ipynb` — notebook overview and exploratory workflow.
- `Explainable_Sarcasm_Detection_Full_Project_Report.docx` — project report.

Generated data splits, caches, and model checkpoints are not tracked in the repository.

## Setup

Use a Python environment with PyTorch installed for your operating system and hardware. Install the project’s Python packages:

```bash
pip install torch transformers pandas numpy scikit-learn tqdm evaluate
```

The first run downloads the pretrained Hugging Face model weights and tokenizer files, so an internet connection is needed unless the models are already cached locally. Training and inference can use CUDA when available; training all three stages can require substantial time and memory.

## Train the full pipeline

From the repository root, run:

```bash
python run_all.py
```

This audits and splits `dataset.csv`, creates explanation-training targets, trains the three stages, saves checkpoints under `models/`, and runs sample predictions. The resulting splits are written under `data/splits/`.

## Run predictions

After training, analyze one sentence from the command line:

```bash
python demo.py "Oh wonderful, my laptop crashed right before I submitted my assignment."
```

Or start an interactive session:

```bash
python demo.py
```

Optional inference settings:

```bash
python demo.py --threshold 0.6 --mode single_label_priority "Yeah, because another five-hour meeting is exactly what I wanted today."
```

`--threshold` controls the Stage 1 sarcasm decision (default `0.50`). `--mode` accepts `multi_label` (default) or `single_label_priority` for Stage 2 type output.

Launch the desktop interface with:

```bash
python gui_app.py
```

The inference pipeline loads checkpoints from `models/stage1_detector`, `models/stage2_classifier`, and `models/stage3_generator`. If these trained checkpoints are missing, it initializes the pretrained base models instead; run `python run_all.py` first for trained project predictions.

## Evaluate

After preparing the splits and training checkpoints, run:

```bash
python evaluate_all.py
```

The script prints per-stage test metrics and writes the results to `evaluation_summary.json`.

The checked-in evaluation summary reports Stage 1 accuracy of **61.1%** and macro F1 of **56.0%**, Stage 2 macro F1 of **35.7%** (micro F1 **53.7%**), and Stage 3 ROUGE-L of **53.5%** (BLEU **28.1%**). These are the recorded results in the repository, not a guarantee of performance on other data; in particular, the type labels have uneven and sometimes very small test support.

## Dataset expectations

The data-preparation code expects `dataset.csv` to include `tweet`, `rephrase`, `sarcastic`, and binary label columns for `sarcasm`, `irony`, `satire`, `understatement`, `overstatement`, and `rhetorical_question`. It creates stratified 80/10/10 train, validation, and test splits. Stage 2 and explanation training use the sarcastic subset.

## Notes and limitations

Sarcasm is context-dependent, and the classifier and generated explanations can be wrong. Predictions should be treated as model outputs, not definitive interpretations of an author's intent. The explanation targets are generated from the dataset's labels and rephrases using deterministic templates, so generated explanations reflect that supervision and are not independently verified human explanations.
