# Train a universal malware detection model using EMBER dataset
# Trains a model that works for ANY file type
# Uses only byte-level features - No PE library needed
# Better synthetic data generation for realistic training

import numpy as np
import json
import os
import math
import joblib
import gc
import sys
import random

sys.path.append('../src')
from universal_features import extract_universal_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'ember2018')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Step 1: Load EMBER dataset 
print("Loading EMBER dataset..!")
rows = []
with open(os.path.join(DATA_DIR, 'train_features_0.jsonl'), 'r') as f:
    for line in f:
        row = json.loads(line)
        if row['label'] in [0, 1]:
            rows.append(row)
print(f"Loaded {len(rows)} samples")

# Step 2: Extract features
print("Extracting features..!")
X = []
y = []

for idx, row in enumerate(rows):
    if idx % 10000 == 0:
        print(f"Processing {idx}/{len(rows)} samples")
    try:
        histogram = row.get('histogram', [0]*256)
        total = sum(histogram)
        if total > 0:
            histogram = [h/total for h in histogram]
        else:
            histogram = [0]*256

        # Statistical features
        entropy = 0
        for h in histogram:
            if h > 0:
                entropy -= h * math.log2(h)

        mean_byte = sum(i * histogram[i] for i in range(256))
        variance = sum(histogram[i] * ((i - mean_byte)**2) for i in range(256))
        std_byte = math.sqrt(variance)
        mode_byte = histogram.index(max(histogram)) if max(histogram) > 0 else 0
        unique_bytes = sum(1 for h in histogram if h > 0)
        general = row.get('general', {})
        log_size = math.log1p(general.get('size', 0))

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

        printable = sum(histogram[i] for i in range(32, 127))
        null_ratio = histogram[0]
        high_byte_ratio = sum(histogram[i] for i in range(128, 256))
        low_ascii_ratio = sum(histogram[i] for i in range(1, 32))
        alpha_ratio = sum(histogram[i] for i in list(range(48,58)) +
                              list(range(65,91)) + list(range(97,123)))
        whitespace_ratio = sum(histogram[i] for i in [9, 10, 13, 32])
        symbol_ratio = sum(histogram[i] for i in list(range(33,48)) +
                              list(range(58,65)) + list(range(91,97)) +
                              list(range(123,127)))

        ratios = [printable, null_ratio, high_byte_ratio,
                    low_ascii_ratio, alpha_ratio, whitespace_ratio, symbol_ratio]
        features = np.array(histogram + statistical + ratios, dtype=np.float32)
        X.append(features)
        y.append(row['label'])
    except:
        continue

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)
print(f"EMBER features: {X.shape} | Labels: {np.bincount(y)}")

# Step 3: Generate realistic synthetic non-PE samples 
print("\nGenerating synthetic non-PE samples..!")

def add_noise(hist, noise_level=0.1):
    """Add realistic noise to histogram"""
    noisy = [max(0, h + random.uniform(-noise_level, noise_level) * h)
             for h in hist]
    total = sum(noisy)
    return [h/total if total > 0 else 0 for h in noisy]

def make_features(hist, log_size_val):
    hist = add_noise(hist)
    entropy = 0
    for h in hist:
        if h > 0: entropy -= h * math.log2(h)
    mean_byte = sum(i * hist[i] for i in range(256))
    variance = sum(hist[i] * ((i - mean_byte)**2) for i in range(256))
    std_byte = math.sqrt(variance)
    mode_byte = hist.index(max(hist)) if max(hist) > 0 else 0
    unique_bytes = sum(1 for h in hist if h > 0)

    stat = [
        entropy / 8.0,
        mean_byte / 255.0,
        std_byte / 127.5,
        mode_byte / 255.0,
        entropy / 8.0,
        entropy / 8.0,
        log_size_val / 25.0,
        unique_bytes / 256.0
    ]

    printable = sum(hist[i] for i in range(32, 127))
    null_ratio = hist[0]
    high_byte_ratio = sum(hist[i] for i in range(128, 256))
    low_ascii_ratio = sum(hist[i] for i in range(1, 32))
    alpha_ratio = sum(hist[i] for i in list(range(48,58)) +
                          list(range(65,91)) + list(range(97,123)))
    whitespace_ratio = sum(hist[i] for i in [9, 10, 13, 32])
    symbol_ratio = sum(hist[i] for i in list(range(33,48)) +
                          list(range(58,65)) + list(range(91,97)) +
                          list(range(123,127)))

    ratios = [printable, null_ratio, high_byte_ratio,
              low_ascii_ratio, alpha_ratio, whitespace_ratio, symbol_ratio]
    return np.array(hist + stat + ratios, dtype=np.float32)


# MALICIOUS non-PE samples 

def gen_eicar():
    """EICAR: printable ASCII, very specific character set"""
    hist = [0.0] * 256
    # EICAR string characters: X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*
    eicar_chars = list(b'X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*')
    for c in eicar_chars:
        hist[c] += 1
    total = sum(hist)
    hist = [h/total for h in hist]
    return make_features(hist, 2.5)

def gen_ransomware_note():
    """Ransomware note: mostly lowercase text, spaces, keywords"""
    hist = [0.0] * 256
    for i in range(97, 123): hist[i] = random.uniform(3, 8)
    for i in range(65, 91):  hist[i] = random.uniform(1, 3)
    hist[32] = random.uniform(8, 15)
    hist[10] = random.uniform(2, 5)
    hist[46] = random.uniform(1, 3)
    hist[33] = random.uniform(0.5, 2)
    total = sum(hist)
    hist = [h/total for h in hist]
    return make_features(hist, random.uniform(3.0, 5.0))

def gen_malicious_script():
    """Malicious script: mix of alpha + special chars"""
    hist = [0.0] * 256
    for i in range(97, 123): hist[i] = random.uniform(2, 5)
    for i in range(65, 91):  hist[i] = random.uniform(1, 4)
    for i in range(33, 48):  hist[i] = random.uniform(2, 5)
    for i in range(48, 58):  hist[i] = random.uniform(1, 3)
    hist[32] = random.uniform(5, 10)
    hist[10] = random.uniform(2, 5)
    hist[13] = random.uniform(1, 3)
    hist[61] = random.uniform(2, 5)  
    hist[40] = random.uniform(1, 4)  
    hist[41] = random.uniform(1, 4)  
    total = sum(hist)
    hist = [h/total for h in hist]
    return make_features(hist, random.uniform(3.5, 6.0))

def gen_encrypted_file():
    """Encrypted/ransomware-encrypted file: very high entropy, uniform distribution"""
    hist = [0.0] * 256
    for i in range(256):
        hist[i] = random.uniform(0.8, 1.2)
    total = sum(hist)
    hist = [h/total for h in hist]
    return make_features(hist, random.uniform(10.0, 15.0))

def gen_malicious_pdf():
    """Malicious PDF: mix of binary and text"""
    hist = [0.0] * 256
    # PDF header bytes
    hist[37] = 3   # %
    hist[80] = 3   # P
    hist[68] = 3   # D
    hist[70] = 3   # F
    for i in range(128, 256): hist[i] = random.uniform(0.5, 2.0)
    for i in range(32, 127):  hist[i] += random.uniform(0.2, 1.0)
    hist[0] = random.uniform(1, 3)
    total = sum(hist)
    hist = [h/total for h in hist]
    return make_features(hist, random.uniform(8.0, 12.0))


# BENIGN non-PE samples 
def gen_clean_text():
    """Clean text file: high printable, low entropy"""
    hist = [0.0] * 256
    for i in range(97, 123): hist[i] = random.uniform(5, 12)
    for i in range(65, 91):  hist[i] = random.uniform(1, 4)
    hist[32] = random.uniform(10, 20)
    hist[10] = random.uniform(3, 7)
    hist[13] = random.uniform(1, 3)
    hist[44] = random.uniform(1, 3)
    hist[46] = random.uniform(2, 5)
    total = sum(hist)
    hist = [h/total for h in hist]
    return make_features(hist, random.uniform(4.0, 8.0)), 0

def gen_clean_pdf():
    """Clean PDF: structured binary + text mix"""
    hist = [0.0] * 256
    hist[37] = 4   # % PDF header
    hist[80] = 4   # P
    hist[68] = 4   # D
    hist[70] = 4   # F
    for i in range(32, 127):  hist[i] += random.uniform(0.5, 2.0)
    for i in range(128, 256): hist[i]  = random.uniform(0.1, 0.5)
    hist[0] = random.uniform(0.5, 1.5)
    total = sum(hist)
    hist = [h/total for h in hist]
    return make_features(hist, random.uniform(10.0, 18.0)), 0

def gen_clean_image():
    """Clean image file: lots of binary data, moderate entropy"""
    hist = [0.0] * 256
    for i in range(256):
        hist[i] = random.uniform(0.1, 1.5)
    # Images tend to have more mid-range bytes
    for i in range(64, 192): hist[i] += random.uniform(0.5, 2.0)
    total = sum(hist)
    hist = [h/total for h in hist]
    return make_features(hist, random.uniform(8.0, 14.0)), 0

def gen_clean_script():
    """Clean script: readable ASCII, structured"""
    hist = [0.0] * 256
    for i in range(97, 123): hist[i] = random.uniform(3, 8)
    for i in range(65, 91):  hist[i] = random.uniform(1, 3)
    for i in range(48, 58):  hist[i] = random.uniform(1, 3)
    for i in range(33, 48):  hist[i] = random.uniform(0.5, 2.0)
    hist[32] = random.uniform(8, 15)
    hist[10] = random.uniform(3, 7)
    total = sum(hist)
    hist = [h/total for h in hist]
    return make_features(hist, random.uniform(3.0, 7.0)), 0


# Generate samples with noise for realism
random.seed(42)
np.random.seed(42)

syn_X = []
syn_y = []

# Malicious non-PE
print("Generating malicious samples..!")
for _ in range(3000): syn_X.append(gen_eicar());          syn_y.append(1)
for _ in range(3000): syn_X.append(gen_ransomware_note()); syn_y.append(1)
for _ in range(2000): syn_X.append(gen_malicious_script()); syn_y.append(1)
for _ in range(2000): syn_X.append(gen_encrypted_file());  syn_y.append(1)
for _ in range(2000): syn_X.append(gen_malicious_pdf());   syn_y.append(1)

# Benign non-PE
print("Generating benign samples..!")
for _ in range(3000):
    f, l = gen_clean_text();   syn_X.append(f); syn_y.append(l)
for _ in range(3000):
    f, l = gen_clean_pdf();    syn_X.append(f); syn_y.append(l)
for _ in range(2000):
    f, l = gen_clean_image();  syn_X.append(f); syn_y.append(l)
for _ in range(2000):
    f, l = gen_clean_script(); syn_X.append(f); syn_y.append(l)

syn_X = np.array(syn_X, dtype=np.float32)
syn_y = np.array(syn_y, dtype=np.int32)
print(f"Synthetic samples: {syn_X.shape} | Labels: {np.bincount(syn_y)}")

# Step 4: Combine real + synthetic data 
X_combined = np.vstack([X, syn_X])
y_combined = np.concatenate([y, syn_y])
print(f"\nCombined: {X_combined.shape} | Labels: {np.bincount(y_combined)}")

# Step 5: Split into train/test 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("\nSplitting data..!")
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y_combined,
    test_size=0.2, random_state=42, stratify=y_combined
)
del X_combined, y_combined
gc.collect()

# Step 6: Normalize features 
print("Normalizing..!")
scaler_universal = StandardScaler()
X_train_sc = scaler_universal.fit_transform(X_train)
X_test_sc = scaler_universal.transform(X_test)
del X_train, X_test
gc.collect()

# Step 7: Train universal model 
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

print("\nTraining universal model..!")
universal_model = XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]),
    random_state=42,
    eval_metric='logloss',
    tree_method='hist'
)
universal_model.fit(X_train_sc, y_train)
print("Training complete!")

# Step 8: Evaluate model 
y_pred = universal_model.predict(X_test_sc)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\n{'-'*30}")
print(f"Universal Model Performance:")
print(f"{'-'*30}")
print(f"Accuracy:  {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall:    {recall*100:.2f}%")
print(f"F1-Score:  {f1*100:.2f}%")
print(f"\nConfusion Matrix:")
print(f"TN={cm[0][0]}  FP={cm[0][1]}")
print(f"FN={cm[1][0]}  TP={cm[1][1]}")
print(f"{'-'*30}")

# Step 9: Save model 
print("\nSaving model...")
model_path  = os.path.join(MODELS_DIR, 'universal_model.pkl')
scaler_path = os.path.join(MODELS_DIR, 'scaler_universal.pkl')
joblib.dump(universal_model,  model_path)
joblib.dump(scaler_universal, scaler_path)
print(f"Model saved:  {model_path}")
print(f"Scaler saved: {scaler_path}")

# Step 10: Quick sanity test 
print("\nSanity test on synthetic samples..!")

# Test EICAR-like
eicar_test = gen_eicar().reshape(1, -1)
eicar_scaled = scaler_universal.transform(eicar_test)
eicar_pred = universal_model.predict(eicar_scaled)[0]
print(f"EICAR-like: {'MALICIOUS' if eicar_pred == 1 else 'BENIGN'} (expected: MALICIOUS)")

# Test clean text
text_test, _ = gen_clean_text()
text_scaled = scaler_universal.transform(text_test.reshape(1, -1))
text_pred = universal_model.predict(text_scaled)[0]
print(f"Clean text: {'MALICIOUS' if text_pred == 1 else 'BENIGN'} (expected: BENIGN)")

# Test encrypted file
enc_test = gen_encrypted_file().reshape(1, -1)
enc_scaled = scaler_universal.transform(enc_test)
enc_pred = universal_model.predict(enc_scaled)[0]
print(f"Encrypted file: {'MALICIOUS' if enc_pred == 1 else 'BENIGN'} (expected: MALICIOUS)")

# Test clean image
img_test, _ = gen_clean_image()
img_scaled = scaler_universal.transform(img_test.reshape(1, -1))
img_pred = universal_model.predict(img_scaled)[0]
print(f"Clean image: {'MALICIOUS' if img_pred == 1 else 'BENIGN'} (expected: BENIGN)")

print(f"\nUniversal model training complete!")
print(f"Files saved in: {MODELS_DIR}")