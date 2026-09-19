import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from preprocessing import repair_mojibake, clean_text

# Ensure UTF-8 output encoding for emojis on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass


TYPE_COLUMNS = ['sarcasm', 'irony', 'satire', 'understatement', 'overstatement', 'rhetorical_question']

def audit_and_prepare_dataset(csv_path: str = "dataset.csv", output_dir: str = "data/splits", seed: int = 42):
    print("=" * 80)
    print("STAGE 2.1: DATASET LOAD & AUDIT REPORT")
    print("=" * 80)
    
    # 1. Load CSV
    df = pd.read_csv(csv_path)
    if df.columns[0] == '' or 'Unnamed: 0' in df.columns:
        df = df.drop(columns=[c for c in df.columns if 'Unnamed' in c or c == ''])
    
    print(f"1. Dataset Dimensions: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\n2. Data Types and Null Counts:")
    info_df = pd.DataFrame({
        'Dtype': df.dtypes,
        'Null_Count': df.isnull().sum(),
        'Null_Percentage': (df.isnull().sum() / len(df) * 100).round(2)
    })
    print(info_df.to_string())
    
    # Clean numeric columns (ensure int)
    for col in ['sarcastic'] + TYPE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

    # 3. Class Balance for Sarcastic
    sarcastic_counts = df['sarcastic'].value_counts().sort_index()
    print("\n3. Class Balance for Binary Target ('sarcastic'):")
    for val, cnt in sarcastic_counts.items():
        label_str = "Sarcastic (1)" if val == 1 else "Non-Sarcastic (0)"
        print(f"   - {label_str}: {cnt} rows ({cnt / len(df) * 100:.2f}%)")
    
    # 4. Per-column sums for the six type columns
    print("\n4. Distribution of Sarcasm Types across the dataset:")
    type_sums = df[TYPE_COLUMNS].sum()
    for col in TYPE_COLUMNS:
        sarcastic_total = (df['sarcastic'] == 1).sum()
        pct_of_sarcastic = (type_sums[col] / sarcastic_total * 100) if sarcastic_total > 0 else 0
        print(f"   - {col.ljust(22)}: {type_sums[col]} rows ({pct_of_sarcastic:.2f}% of sarcastic subset)")
        
    # 5. Non-sarcastic consistency check: all six type columns must be 0
    non_sarcastic_mask = df['sarcastic'] == 0
    inconsistent_rows = df[non_sarcastic_mask & (df[TYPE_COLUMNS].sum(axis=1) > 0)]
    print("\n5. Consistency Check (Non-sarcastic rows should have 0 for all 6 types):")
    if len(inconsistent_rows) > 0:
        print(f"   [FLAG] Found {len(inconsistent_rows)} inconsistent non-sarcastic rows with active type labels!")
        print(inconsistent_rows[['tweet', 'sarcastic'] + TYPE_COLUMNS].head())
    else:
        print("   [PASSED] Perfect consistency verified: All non-sarcastic rows have strictly 0 for all 6 type columns.")
        
    # 6. Multi-label overlap count in sarcastic subset
    sarcastic_df = df[df['sarcastic'] == 1].copy()
    type_row_sums = sarcastic_df[TYPE_COLUMNS].sum(axis=1)
    overlap_count = (type_row_sums > 1).sum()
    zero_type_count = (type_row_sums == 0).sum()
    single_type_count = (type_row_sums == 1).sum()
    
    print("\n6. Multi-Label Overlap Analysis (Sarcastic rows only):")
    print(f"   - Total Sarcastic Rows         : {len(sarcastic_df)}")
    print(f"   - Exact Single Type (1 label)  : {single_type_count} ({single_type_count / len(sarcastic_df) * 100:.2f}%)")
    print(f"   - Multi-Label Overlap (>1 type): {overlap_count} ({overlap_count / len(sarcastic_df) * 100:.2f}%) [CRITICAL ARCHITECTURAL METRIC]")
    print(f"   - Zero Type Assigned (0 labels): {zero_type_count} ({zero_type_count / len(sarcastic_df) * 100:.2f}%)")
    
    # 7. Mojibake repair and Text Cleaning
    print("\n" + "=" * 80)
    print("STAGE 2.2: MOJIBAKE REPAIR & TEXT NORMALIZATION")
    print("=" * 80)
    df['rephrase'] = df['rephrase'].fillna('')
    
    # Apply repair
    df['tweet_repaired'] = df['tweet'].apply(repair_mojibake)
    df['rephrase_repaired'] = df['rephrase'].apply(repair_mojibake)
    
    # Apply full cleaning / normalization
    df['tweet_clean'] = df['tweet'].apply(clean_text)
    df['rephrase_clean'] = df['rephrase'].apply(clean_text)
    
    # Print sample of 20 repaired rows for manual inspection
    print("\n7. Inspection Sample: 20 Rows Post-Repair & Normalization:")
    sample_indices = np.random.RandomState(seed).choice(len(df), size=min(20, len(df)), replace=False)
    for i, idx in enumerate(sample_indices, 1):
        raw_t = str(df.loc[idx, 'tweet'])[:60].replace('\n', ' ')
        clean_t = str(df.loc[idx, 'tweet_clean'])[:60].replace('\n', ' ')
        sarc = df.loc[idx, 'sarcastic']
        print(f"   [{i:02d}] Sarc:{sarc} | RAW: {raw_t}...")
        print(f"        CLEAN: {clean_t}...")

    # 8. Tokenization sequence length analysis
    print("\n" + "=" * 80)
    print("STAGE 2.3: TOKENIZATION SEQUENCE LENGTH AUDIT")
    print("=" * 80)
    
    # Compute token lengths
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('roberta-base')
        token_lengths = [len(tokenizer.encode(t, truncation=False)) for t in df['tweet_clean']]
    except Exception as e:
        print(f"   [Note: Using whitespace approximation for length audit: {e}]")
        token_lengths = [len(t.split()) for t in df['tweet_clean']]
        
    p50 = np.percentile(token_lengths, 50)
    p90 = np.percentile(token_lengths, 90)
    p95 = int(np.percentile(token_lengths, 95))
    p99 = int(np.percentile(token_lengths, 99))
    max_len = max(token_lengths)
    
    print(f"   - 50th Percentile Length : {p50:.1f} tokens")
    print(f"   - 90th Percentile Length : {p90:.1f} tokens")
    print(f"   - 95th Percentile Length : {p95} tokens (Recommended MAX_LENGTH)")
    print(f"   - 99th Percentile Length : {p99} tokens")
    print(f"   - Maximum Sequence Length: {max_len} tokens")
    
    # 9. Stratified Splits (80% Train, 10% Val, 10% Test)
    print("\n" + "=" * 80)
    print("STAGE 2.4: STRATIFIED DATASET SPLITS (80/10/10)")
    print("=" * 80)
    
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=seed)
    train_val_idx, test_idx = next(sss_test.split(df, df['sarcastic']))
    
    # Split train_val into 80% train and 10% val (which is 1/9th of train_val)
    train_val_df = df.iloc[train_val_idx]
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=1/9, random_state=seed)
    train_sub_idx, val_sub_idx = next(sss_val.split(train_val_df, train_val_df['sarcastic']))
    
    train_idx = train_val_idx[train_sub_idx]
    val_idx = train_val_idx[val_sub_idx]
    
    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    test_df = df.iloc[test_idx].copy()
    
    print(f"   - Train Split: {len(train_df)} rows ({len(train_df)/len(df)*100:.1f}%) | Sarcastic: {train_df['sarcastic'].sum()} ({train_df['sarcastic'].mean()*100:.2f}%)")
    print(f"   - Val Split  : {len(val_df)} rows ({len(val_df)/len(df)*100:.1f}%) | Sarcastic: {val_df['sarcastic'].sum()} ({val_df['sarcastic'].mean()*100:.2f}%)")
    print(f"   - Test Split : {len(test_df)} rows ({len(test_df)/len(df)*100:.1f}%) | Sarcastic: {test_df['sarcastic'].sum()} ({test_df['sarcastic'].mean()*100:.2f}%)")
    
    # Stage 2 Splits: exact intersection with sarcastic == 1
    stage2_train_df = train_df[train_df['sarcastic'] == 1].copy()
    stage2_val_df = val_df[val_df['sarcastic'] == 1].copy()
    stage2_test_df = test_df[test_df['sarcastic'] == 1].copy()
    
    print("\n   Stage 2 (Sarcastic Only) Aligned Split Distribution:")
    print(f"   - Stage 2 Train: {len(stage2_train_df)} rows")
    print(f"   - Stage 2 Val  : {len(stage2_val_df)} rows")
    print(f"   - Stage 2 Test : {len(stage2_test_df)} rows")
    
    # 10. Inverse-Frequency Class Weights
    print("\n" + "=" * 80)
    print("STAGE 2.5: INVERSE-FREQUENCY CLASS WEIGHTS & IMBALANCE RATIOS")
    print("=" * 80)
    
    # Binary weights on training set
    n_samples = len(train_df)
    n_neg = (train_df['sarcastic'] == 0).sum()
    n_pos = (train_df['sarcastic'] == 1).sum()
    weight_neg = n_samples / (2.0 * n_neg)
    weight_pos = n_samples / (2.0 * n_pos)
    binary_imbalance_ratio = n_neg / n_pos
    
    print(f"1. Stage 1 Binary Class Imbalance:")
    print(f"   - Negative (0): {n_neg} rows | Positive (1): {n_pos} rows")
    print(f"   - Imbalance Ratio (Neg:Pos) : {binary_imbalance_ratio:.2f}:1")
    print(f"   - Inverse Class Weight [0]  : {weight_neg:.4f}")
    print(f"   - Inverse Class Weight [1]  : {weight_pos:.4f}")
    
    # Multi-label positive class weights (pos_weight for BCEWithLogitsLoss)
    print("\n2. Stage 2 Multi-Label Type Class Imbalance (on Stage 2 Train Set):")
    n_stage2_samples = len(stage2_train_df)
    type_weights = {}
    type_imbalance = {}
    for col in TYPE_COLUMNS:
        pos_cnt = stage2_train_df[col].sum()
        neg_cnt = n_stage2_samples - pos_cnt
        pos_weight = neg_cnt / max(1, pos_cnt)
        inv_freq_weight = n_stage2_samples / (2.0 * max(1, pos_cnt))
        ratio = neg_cnt / max(1, pos_cnt)
        type_weights[col] = {
            'pos_count': int(pos_cnt),
            'neg_count': int(neg_cnt),
            'imbalance_ratio': round(ratio, 2),
            'bce_pos_weight': round(pos_weight, 4),
            'inv_freq_weight': round(inv_freq_weight, 4)
        }
        print(f"   - {col.ljust(22)}: {pos_cnt:4d} pos vs {neg_cnt:4d} neg | Ratio: {ratio:5.2f}:1 | BCE pos_weight: {pos_weight:.4f}")
        
    # Save splits to disk
    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    
    stage2_train_df.to_csv(os.path.join(output_dir, "stage2_train.csv"), index=False)
    stage2_val_df.to_csv(os.path.join(output_dir, "stage2_val.csv"), index=False)
    stage2_test_df.to_csv(os.path.join(output_dir, "stage2_test.csv"), index=False)
    
    # Save metadata summary
    metadata = {
        'max_seq_length_95th': p95,
        'binary_class_weights': [float(weight_neg), float(weight_pos)],
        'binary_imbalance_ratio': float(binary_imbalance_ratio),
        'type_class_weights': type_weights,
        'overlap_count': int(overlap_count),
        'total_sarcastic': int(len(sarcastic_df)),
        'total_rows': int(len(df))
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
        
    print(f"\n[SUCCESS] Datasets saved to '{output_dir}/'")
    print("=" * 80)
    return metadata

if __name__ == "__main__":
    audit_and_prepare_dataset()
