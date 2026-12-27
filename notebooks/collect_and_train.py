# Collect Real Files + Train Universal Model  
# Uses REAL files from system for training — no synthetic data

import numpy as np
import json
import os
import math
import joblib
import gc
import sys
import glob

sys.path.append('../src')
from universal_features import extract_universal_features

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, 'data', 'ember2018')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

print("-"*25)
print("Universal Model Training v3")
print("Using REAL files + EMBER data")
print("-"*25)

# Part 1: Collect REAL benign files from system 
print("\n1. Collecting real benign files from system..!")

BENIGN_DIRS = [
    r"C:\Windows\System32",
    r"C:\Windows\SysWOW64",
    os.path.expanduser("~/Documents"),
    os.path.expanduser("~/Desktop"),
    os.path.expanduser("~/Downloads"),
    os.path.expanduser("~/Pictures"),
]

BENIGN_EXTENSIONS = [
    '.txt', '.pdf', '.jpg', '.jpeg', '.png',
    '.docx', '.xlsx', '.csv', '.log', '.xml',
    '.json', '.html', '.css', '.js', '.py',
    '.bat', '.ps1', '.ini', '.cfg', '.reg'
]

benign_files = []
for directory in BENIGN_DIRS:
    if not os.path.exists(directory):
        continue
    for ext in BENIGN_EXTENSIONS:
        pattern = os.path.join(directory, f'*{ext}')
        found   = glob.glob(pattern)
        benign_files.extend(found[:20])  # max 20 per extension per dir

# Also add Windows system files
system_files = glob.glob(r"C:\Windows\System32\*.dll")[:100]
system_exes  = glob.glob(r"C:\Windows\System32\*.exe")[:50]
benign_files.extend(system_files)
benign_files.extend(system_exes)

# Remove duplicates
benign_files = list(set(benign_files))
print(f"Found {len(benign_files)} real benign files")

# Extract features from real benign files
X_real_benign = []
for filepath in benign_files:
    try:
        if os.path.getsize(filepath) > 50 * 1024 * 1024:  # skip >50MB
            continue
        if os.path.getsize(filepath) < 10:  # skip empty files
            continue
        features = extract_universal_features(filepath)
        if features is not None and features.shape[0] == 271:
            X_real_benign.append(features)
    except:
        continue

X_real_benign = np.array(X_real_benign, dtype=np.float32)
y_real_benign = np.zeros(len(X_real_benign), dtype=np.int32)
print(f"Extracted features from {len(X_real_benign)} real benign files")

# Part 2: Load EMBER for malicious PE features
print("\n2.Loading EMBER malicious samples..!")

rows_malicious = []
rows_benign    = []

with open(os.path.join(DATA_DIR, 'train_features_0.jsonl'), 'r') as f:
    for line in f:
        row = json.loads(line)
        if row['label'] == 1 and len(rows_malicious) < 30000:
            rows_malicious.append(row)
        elif row['label'] == 0 and len(rows_benign) < 10000:
            rows_benign.append(row)
        if len(rows_malicious) >= 30000 and len(rows_benign) >= 10000:
            break

print(f"EMBER malicious: {len(rows_malicious)}, benign: {len(rows_benign)}")

def ember_to_universal(row):
    """Convert EMBER pre-extracted features to universal format"""
    try:
        histogram = row.get('histogram', [0]*256)
        total     = sum(histogram)
        if total > 0:
            histogram = [h/total for h in histogram]
        else:
            histogram = [0]*256

        entropy = 0
        for h in histogram:
            if h > 0:
                entropy -= h * math.log2(h)

        mean_byte    = sum(i * histogram[i] for i in range(256))
        variance     = sum(histogram[i] * ((i - mean_byte)**2) for i in range(256))
        std_byte     = math.sqrt(max(0, variance))
        mode_byte    = histogram.index(max(histogram)) if max(histogram) > 0 else 0
        unique_bytes = sum(1 for h in histogram if h > 0)
        general      = row.get('general', {})
        log_size     = math.log1p(general.get('size', 0))

        statistical = [
            entropy / 8.0,
            mean_byte / 255.0,
            std_byte / 127.5,
            mode_byte / 255.0,
            entropy / 8.0,
            entropy / 8.0,
            log_size / 25.0,
            unique_bytes / 256.0
        ]

        printable        = sum(histogram[i] for i in range(32, 127))
        null_ratio       = histogram[0]
        high_byte_ratio  = sum(histogram[i] for i in range(128, 256))
        low_ascii_ratio  = sum(histogram[i] for i in range(1, 32))
        alpha_ratio      = sum(histogram[i] for i in
                              list(range(48,58))+list(range(65,91))+list(range(97,123)))
        whitespace_ratio = sum(histogram[i] for i in [9, 10, 13, 32])
        symbol_ratio     = sum(histogram[i] for i in
                              list(range(33,48))+list(range(58,65))+
                              list(range(91,97))+list(range(123,127)))

        ratios = [printable, null_ratio, high_byte_ratio,
                  low_ascii_ratio, alpha_ratio, whitespace_ratio, symbol_ratio]

        return np.array(histogram + statistical + ratios, dtype=np.float32)
    except:
        return None

# Convert EMBER malicious to universal features
X_ember_mal = []
for row in rows_malicious:
    f = ember_to_universal(row)
    if f is not None:
        X_ember_mal.append(f)

X_ember_mal = np.array(X_ember_mal, dtype=np.float32)
y_ember_mal = np.ones(len(X_ember_mal), dtype=np.int32)

# Convert EMBER benign to universal features
X_ember_ben = []
for row in rows_benign:
    f = ember_to_universal(row)
    if f is not None:
        X_ember_ben.append(f)

X_ember_ben = np.array(X_ember_ben, dtype=np.float32)
y_ember_ben = np.zeros(len(X_ember_ben), dtype=np.int32)

print(f"EMBER features — malicious: {X_ember_mal.shape}, benign: {X_ember_ben.shape}")

# Part 3: Create EICAR sample from real EICAR string
print("\n3. Creating EICAR reference sample..!")

EICAR_STRING = b'X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*'

def eicar_to_features(data):
    histogram = [0] * 256
    for byte in data:
        histogram[byte] += 1
    total     = len(data)
    histogram = [h/total for h in histogram]

    entropy = 0
    for h in histogram:
        if h > 0:
            entropy -= h * math.log2(h)

    mean_byte    = sum(i * histogram[i] for i in range(256))
    variance     = sum(histogram[i] * ((i - mean_byte)**2) for i in range(256))
    std_byte     = math.sqrt(max(0, variance))
    mode_byte    = histogram.index(max(histogram)) if max(histogram) > 0 else 0
    unique_bytes = sum(1 for h in histogram if h > 0)
    log_size     = math.log1p(total)

    statistical = [
        entropy / 8.0,
        mean_byte / 255.0,
        std_byte / 127.5,
        mode_byte / 255.0,
        entropy / 8.0,
        entropy / 8.0,
        log_size / 25.0,
        unique_bytes / 256.0
    ]

    printable        = sum(histogram[i] for i in range(32, 127))
    null_ratio       = histogram[0]
    high_byte_ratio  = sum(histogram[i] for i in range(128, 256))
    low_ascii_ratio  = sum(histogram[i] for i in range(1, 32))
    alpha_ratio      = sum(histogram[i] for i in
                          list(range(48,58))+list(range(65,91))+list(range(97,123)))
    whitespace_ratio = sum(histogram[i] for i in [9, 10, 13, 32])
    symbol_ratio     = sum(histogram[i] for i in
                          list(range(33,48))+list(range(58,65))+
                          list(range(91,97))+list(range(123,127)))

    ratios = [printable, null_ratio, high_byte_ratio,
              low_ascii_ratio, alpha_ratio, whitespace_ratio, symbol_ratio]

    return np.array(histogram + statistical + ratios, dtype=np.float32)

# Create 500 EICAR variations
X_eicar = []
for _ in range(500):
    # Vary the EICAR string slightly with wrapping text
    prefix  = b'EICAR test: ' * np.random.randint(1, 5)
    suffix  = b'\nThis is a test file.\n' * np.random.randint(1, 3)
    data    = prefix + EICAR_STRING + suffix
    X_eicar.append(eicar_to_features(data))

X_eicar = np.array(X_eicar, dtype=np.float32)
y_eicar = np.ones(len(X_eicar), dtype=np.int32)
print(f"EICAR samples created: {X_eicar.shape}")

# Part 4: Combine all data
print("\n4. Combining all data..!")

X_all = np.vstack([
    X_real_benign,   # Real benign files from system
    X_ember_mal,     # EMBER malicious (PE but byte patterns apply)
    X_ember_ben,     # EMBER benign (PE but byte patterns apply)
    X_eicar,         # Real EICAR patterns
])

y_all = np.concatenate([
    y_real_benign,
    y_ember_mal,
    y_ember_ben,
    y_eicar,
])

print(f"Total dataset: {X_all.shape}")
print(f"Label distribution: {np.bincount(y_all)}")

# Part 5: Split
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("\n5. Splitting data..!")
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all,
    test_size=0.2, random_state=42, stratify=y_all
)
del X_all, y_all
gc.collect()

# Part 6: Normalize
print("\n6. Normalizing..!")
scaler_universal = StandardScaler()
X_train_sc = scaler_universal.fit_transform(X_train)
X_test_sc  = scaler_universal.transform(X_test)
del X_train, X_test
gc.collect()

# Part 7: Train
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)

print("\n7. Training universal model..!")
neg = len(y_train[y_train==0])
pos = len(y_train[y_train==1])

universal_model = XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    gamma=0.1,
    scale_pos_weight=neg/pos if pos > 0 else 1,
    random_state=42,
    eval_metric='logloss',
    tree_method='hist'
)
universal_model.fit(X_train_sc, y_train)
print("Training complete!")

# Part 8: Evaluate
y_pred    = universal_model.predict(X_test_sc)
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
cm        = confusion_matrix(y_test, y_pred)

print(f"\n{'-'*25}")
print(f"  UNIVERSAL MODEL v3 RESULTS")
print(f"{'-'*25}")
print(f"  Accuracy:  {accuracy*100:.2f}%")
print(f"  Precision: {precision*100:.2f}%")
print(f"  Recall:    {recall*100:.2f}%")
print(f"  F1-Score:  {f1*100:.2f}%")
print(f"\n  Confusion Matrix:")
print(f"  TN={cm[0][0]}  FP={cm[0][1]}")
print(f"  FN={cm[1][0]}  TP={cm[1][1]}")
print(f"{'-'*25}")

# Part 9: Save model and scaler 
print("\n9. Saving model and scaler..!")
model_path  = os.path.join(MODELS_DIR, 'universal_model.pkl')
scaler_path = os.path.join(MODELS_DIR, 'scaler_universal.pkl')
joblib.dump(universal_model,  model_path)
joblib.dump(scaler_universal, scaler_path)
print(f"Model saved:  {model_path}")
print(f"Scaler saved: {scaler_path}")

# Part 10: Real-world sanity test
print("\n10. Real-world sanity tests..!")

# Test EICAR
eicar_feat   = eicar_to_features(EICAR_STRING).reshape(1, -1)
eicar_sc     = scaler_universal.transform(eicar_feat)
eicar_pred   = universal_model.predict(eicar_sc)[0]
print(f"EICAR string:     {'MALICIOUS' if eicar_pred==1 else 'BENIGN'} (expected MALICIOUS)")

# Test notepad.exe
notepad_path = r"C:\Windows\System32\notepad.exe"
if os.path.exists(notepad_path):
    np_feat  = extract_universal_features(notepad_path).reshape(1, -1)
    np_sc    = scaler_universal.transform(np_feat)
    np_pred  = universal_model.predict(np_sc)[0]
    print(f"notepad.exe:      {'MALICIOUS' if np_pred==1 else 'BENIGN'} (expected BENIGN)")

# Test calc.exe
calc_path = r"C:\Windows\System32\calc.exe"
if os.path.exists(calc_path):
    calc_feat = extract_universal_features(calc_path).reshape(1, -1)
    calc_sc   = scaler_universal.transform(calc_feat)
    calc_pred = universal_model.predict(calc_sc)[0]
    print(f"calc.exe:         {'MALICIOUS' if calc_pred==1 else 'BENIGN'} (expected BENIGN)")

print(f"\nDone! Universal model v3 ready.")
print(f"Files saved in: {MODELS_DIR}")