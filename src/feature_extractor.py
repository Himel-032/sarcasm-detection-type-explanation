import os
import sys
import torch
from transformers import AutoTokenizer, AutoModel
import pandas as pd
import numpy as np
from tqdm import tqdm

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

def extract_and_cache_embeddings(
    csv_file: str,
    output_npy: str,
    model_name: str = "roberta-base",
    batch_size: int = 64,
    max_len: int = 64,
    device: str = None
):
    """
    Extracts RoBERTa [CLS] pooled embeddings with torch.no_grad() and caches to disk as .npy.
    """
    if os.path.exists(output_npy):
        print(f"Embeddings cache '{output_npy}' already exists. Loading...")
        return np.load(output_npy)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting RoBERTa representations for '{csv_file}' on {device}...")
    
    df = pd.read_csv(csv_file)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    all_embeddings = []
    # Ensure all items are non-empty strings (prevent None/float/NaN)
    raw_texts = df['tweet_clean'].tolist() if 'tweet_clean' in df else df['tweet'].tolist()
    texts = [str(t) if pd.notna(t) and str(t).strip() else "none" for t in raw_texts]

    for i in tqdm(range(0, len(texts), batch_size), desc=f"Extracting [{os.path.basename(csv_file)}]"):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(
            batch_texts,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            cls_repr = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(cls_repr)

    embeddings = np.vstack(all_embeddings)
    os.makedirs(os.path.dirname(output_npy), exist_ok=True)
    np.save(output_npy, embeddings)
    print(f"Cached {embeddings.shape[0]} embeddings of dim {embeddings.shape[1]} to '{output_npy}'")
    return embeddings

if __name__ == "__main__":
    os.makedirs("data/cache", exist_ok=True)
    extract_and_cache_embeddings("data/splits/train.csv", "data/cache/train_emb.npy")
    extract_and_cache_embeddings("data/splits/val.csv", "data/cache/val_emb.npy")
    extract_and_cache_embeddings("data/splits/test.csv", "data/cache/test_emb.npy")
    extract_and_cache_embeddings("data/splits/stage2_train.csv", "data/cache/stage2_train_emb.npy")
    extract_and_cache_embeddings("data/splits/stage2_val.csv", "data/cache/stage2_val_emb.npy")
    extract_and_cache_embeddings("data/splits/stage2_test.csv", "data/cache/stage2_test_emb.npy")
