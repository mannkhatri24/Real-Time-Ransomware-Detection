# Ransomware Analysis and Threat Detection System
from flask import Flask, request, jsonify, render_template_string, send_file
import numpy as np
import joblib
import onnxruntime as rt
import lief
import math
import time
import os   
import shutil
import json
import warnings
import sys
import hashlib
import psutil
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, HRFlowable
from reportlab.lib.enums import TA_CENTER
import io
from shap_explainer import explain_prediction
from notifier import notify_threat_detected, notify_scan_complete
from virustotal import scan_file_virustotal
from dotenv import load_dotenv

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, '.env'))

MODELS_DIR = os.path.join(BASE_DIR, 'models')
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
QUARANTINE_DIR = os.path.join(BASE_DIR, 'quarantine')
HISTORY_FILE = os.path.join(BASE_DIR, 'scan_history.json')
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(QUARANTINE_DIR, exist_ok=True)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print(f"Loading models from: {MODELS_DIR}")
scaler_r = joblib.load(os.path.join(MODELS_DIR, 'scaler_reduced.pkl'))
top_50_indices = np.load(os.path.join(MODELS_DIR, 'top_50_indices.npy'))
sess = rt.InferenceSession(os.path.join(MODELS_DIR, 'xgboost_final.onnx'))
input_name = sess.get_inputs()[0].name
print("All models loaded successfully!")

# History Management
def load_history():
    try:
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, 'r') as f:
                return json.load(f)
        return []
    except Exception:
        return []


def save_history(entry):
    try:
        history = load_history()
        history.insert(0, entry)
        history = history[:100]
        with open(HISTORY_FILE, 'w') as f:
            json.dump(history, f, indent=2)
    except Exception as e:
        print(f"History save error: {e}")


def get_file_hashes(filepath):
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    try:
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b''):
                md5.update(chunk)
                sha256.update(chunk)
        return md5.hexdigest(), sha256.hexdigest()
    except Exception:
        return 'N/A', 'N/A'

def get_confidence_score(features_scaled):
    try:
        prob_output = sess.run(None, {input_name: features_scaled})
        if len(prob_output) > 1:
            probs = prob_output[1]
            if hasattr(probs, '__len__') and len(probs[0]) >= 2:
                mal_prob = float(probs[0][1])
                return round(mal_prob * 100, 2)
        return None
    except Exception:
        return None

# Feature Extraction
def extract_features_from_file(filepath):
    try:
        with open(filepath, 'rb') as f:
            data = f.read()

        # 1. Byte histogram (256 features)
        histogram = [0] * 256
        for byte in data:
            histogram[byte] += 1
        total = len(data)
        histogram = [h / total if total > 0 else 0 for h in histogram]

        # 2. Byte entropy (256 features)
        byteentropy = []
        window_size = 2048
        for i in range(256):
            entropy = 0
            for j in range(0, len(data), window_size):
                window = data[j:j + window_size]
                if not window:
                    continue
                prob = window.count(i) / len(window)
                if prob > 0:
                    entropy -= prob * math.log2(prob)
            byteentropy.append(entropy)

        # 3. PE features via lief (10 features)
        try:
            binary = lief.parse(filepath)
        except Exception:
            binary = None

        try: vsize = binary.virtual_size if binary else 0
        except: vsize = 0
        try: has_debug = 1 if binary and binary.has_debug else 0
        except: has_debug = 0
        try: exports = len(binary.exported_functions) if binary and binary.has_exports else 0
        except: exports = 0
        try:
            imports = len(binary.imports) if binary and binary.has_imports else 0
        except:
            try: imports = len(binary.imported_libraries) if binary else 0
            except: imports = 0
        try: has_reloc = 1 if binary and binary.has_relocations else 0
        except: has_reloc = 0
        try: has_res = 1 if binary and binary.has_resources else 0
        except: has_res = 0
        try: has_sig = 1 if binary and binary.has_signature else 0
        except: has_sig = 0
        try: has_tls = 1 if binary and binary.has_tls else 0
        except: has_tls = 0
        try: symbols = len(binary.symbols) if binary else 0
        except: symbols = 0

        general = [
            math.log1p(len(data)),
            math.log1p(vsize),
            has_debug, exports, imports,
            has_reloc, has_res, has_sig, has_tls, symbols
        ]

        features = np.array(histogram + byteentropy + general)
        print(f"Features extracted: {features.shape}")
        return features

    except Exception as e:
        print(f"Feature extraction error: {e}")
        return None


# Html Template
HTML = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAXEN | Threat Detection System</title>
    <link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;500;600;700&family=Orbitron:wght@400;700;900&display=swap" rel="stylesheet">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
    <style>
        :root {
            --bg-primary: #020408;
            --bg-card: #080f18;
            --accent-green: #00ff88;
            --accent-red: #ff2244;
            --accent-blue: #00aaff;
            --accent-yellow: #ffcc00;
            --text-primary: #c8d8e8;
            --text-dim: #4a6070;
            --border: #0a2030;
            --border-bright: #0f3050;
            --glow-green: 0 0 20px rgba(0,255,136,0.3);
            --glow-red: 0 0 20px rgba(255,34,68,0.3);
            --glow-blue: 0 0 20px rgba(0,170,255,0.3);
        }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Rajdhani', sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            overflow-x: hidden;
            display: flex;
            flex-direction: column;
        }
        body::before {
            content: '';
            position: fixed; top: 0; left: 0; width: 100%; height: 100%;
            background-image:
                linear-gradient(rgba(0,170,255,0.03) 1px, transparent 1px),
                linear-gradient(90deg, rgba(0,170,255,0.03) 1px, transparent 1px);
            background-size: 40px 40px;
            pointer-events: none;
            z-index: 0;
        }
        body::after {
            content: '';
            position: fixed; top: 0; left: 0; width: 100%; height: 100%;
            background: repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,0,0,0.08) 2px, rgba(0,0,0,0.08) 4px);
            pointer-events: none;
            z-index: 1;
        }
        .wrapper {
            position: relative;
            z-index: 2;
            flex: 1;
            display: flex;
            flex-direction: column;
        }

        /* Header */
        .header {
            background: linear-gradient(180deg, #030810 0%, transparent 100%);
            border-bottom: 1px solid var(--border-bright);
            padding: 0 40px;
            display: flex;
            align-items: center;
            height: 70px;
            position: sticky;
            top: 0;
            z-index: 100;
            backdrop-filter: blur(20px);
        }
        .header::after {
            content: '';
            position: absolute;
            bottom: 0; left: 0;
            width: 100%; height: 1px;
            background: linear-gradient(90deg, transparent, var(--accent-blue), transparent);
        }
        .logo {
            font-family: 'Orbitron', monospace;
            font-size: 18px;
            font-weight: 900;
            color: var(--accent-blue);
            letter-spacing: 3px;
            text-shadow: var(--glow-blue);
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .logo-icon {
            width: 36px; height: 36px;
            border: 2px solid var(--accent-blue);
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 11px;
            font-weight: 900;
            font-family: 'Orbitron', monospace;
            color: var(--accent-blue);
            box-shadow: var(--glow-blue), inset 0 0 10px rgba(0,170,255,0.1);
            animation: pulse-blue 2s ease-in-out infinite;
            flex-shrink: 0;
        }

        @keyframes pulse-blue {
            0%, 100% { box-shadow: var(--glow-blue), inset 0 0 10px rgba(0,170,255,0.1); }
            50% { box-shadow: 0 0 30px rgba(0,170,255,0.5), inset 0 0 15px rgba(0,170,255,0.2); }
        }
        .logo-sub { font-family: 'Share Tech Mono', monospace; font-size: 10px; color: var(--text-dim); letter-spacing: 2px; margin-top: 2px; }
        .header-right {
            margin-left: auto;
            display: flex;
            align-items: center;
            gap: 20px;
        }
        .status-indicator {
            display: flex;
            align-items: center;
            gap: 8px;
            font-family: 'Share Tech Mono', monospace;
            font-size: 11px;
            color: var(--accent-green);
        }
        .status-dot {
            width: 8px; height: 8px;
            border-radius: 50%;
            background: var(--accent-green);
            box-shadow: 0 0 10px var(--accent-green);
            animation: blink 1.5s ease-in-out infinite;
            flex-shrink: 0;
        }
        @keyframes blink {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.3; }
        }
        .header-time {
            font-family: 'Share Tech Mono', monospace;
            font-size: 11px;
            color: var(--text-dim);
        }

        /* Container */
        .container {
            max-width: 1100px;
            margin: 0 auto;
            padding: 32px 24px;
            flex: 1;
            width: 100%;
        }

        /* Sectio Label */
        .section-label {
            font-family: 'Share Tech Mono', monospace;
            font-size: 10px;
            color: var(--accent-blue);
            letter-spacing: 4px;
            text-transform: uppercase;
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .section-label::after {
            content: '';
            flex: 1;
            height: 1px;
            background: linear-gradient(90deg, var(--border-bright), transparent);
        }

        /* Stats */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 12px;
            margin-bottom: 28px;
        }
        .stat-card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 4px;
            padding: 20px 16px;
            position: relative;
            overflow: hidden;
            transition: all 0.3s;
        }
        .stat-card::before {
            content: '';
            position: absolute;
            top: 0; left: 0;
            width: 3px; height: 100%;
            background: var(--accent-blue);
            box-shadow: var(--glow-blue);
        }
        .stat-card:hover {
            border-color: var(--border-bright);
            transform: translateY(-2px);
        }
        .stat-label {
            font-family: 'Share Tech Mono', monospace;
            font-size: 9px;
            color: var(--text-dim);
            letter-spacing: 2px;
            text-transform: uppercase;
            margin-bottom: 8px;
        }
        .stat-value {
            font-family: 'Orbitron', monospace;
            font-size: 26px;
            font-weight: 700;
            color: var(--accent-blue);
            text-shadow: var(--glow-blue);
            line-height: 1;
        }
        .stat-unit {
            font-family: 'Share Tech Mono', monospace;
            font-size: 10px;
            color: var(--text-dim);
            margin-top: 4px;
        }

        /* Scan Card */
        .scan-card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 4px;
            padding: 28px;
            margin-bottom: 20px;
            position: relative;
            overflow: hidden;
        }
        .scan-card::before {
            content: '';
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 2px;
            background: linear-gradient(90deg, transparent, var(--accent-blue), transparent);
        }
        .scan-title {
            font-family: 'Orbitron', monospace;
            font-size: 13px;
            font-weight: 700;
            color: var(--accent-blue);
            letter-spacing: 2px;
            margin-bottom: 24px;
        }

        /* Upload Area */
        .upload-area {
            border: 1px dashed var(--border-bright);
            border-radius: 4px;
            padding: 48px 32px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s;
            margin-bottom: 20px;
            background: rgba(0,170,255,0.02);
            position: relative;
            overflow: hidden;
        }
        .upload-area::before {
            content: '';
            position: absolute;
            inset: 0;
            background: radial-gradient(ellipse at center, rgba(0,170,255,0.05) 0%, transparent 70%);
            opacity: 0;
            transition: opacity 0.3s;
        }
        .upload-area:hover {
            border-color: var(--accent-blue);
            background: rgba(0,170,255,0.05);
        }
        .upload-area:hover::before { opacity: 1; }
        .upload-icon {
            font-size: 36px;
            margin-bottom: 12px;
            display: block;
        }
        .upload-text {
            font-family: 'Rajdhani', sans-serif;
            font-size: 16px;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 6px;
        }
        .upload-sub {
            font-family: 'Share Tech Mono', monospace;
            font-size: 11px;
            color: var(--text-dim);
            letter-spacing: 1px;
        }
        .file-selected {
            margin-top: 12px;
            font-family: 'Share Tech Mono', monospace;
            font-size: 12px;
            color: var(--accent-blue);
            display: none;
            word-break: break-all;
        }

        input[type="file"] { display: none; }

        /* Scan Button */
        .scan-btn {
            width: 100%;
            padding: 16px;
            background: transparent;
            border: 1px solid var(--accent-blue);
            border-radius: 4px;
            color: var(--accent-blue);
            font-family: 'Orbitron', monospace;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 3px;
            cursor: pointer;
            transition: all 0.3s;
            position: relative;
            overflow: hidden;
            text-transform: uppercase;
        }
        .scan-btn::before {
            content: '';
            position: absolute;
            inset: 0;
            background: var(--accent-blue);
            transform: translateX(-100%);
            transition: transform 0.3s;
            z-index: -1;
        }
        .scan-btn:hover:not(:disabled) {
            color: var(--bg-primary);
            box-shadow: var(--glow-blue);
        }
        .scan-btn:hover:not(:disabled)::before { transform: translateX(0); }
        .scan-btn:disabled {
            opacity: 0.3;
            cursor: not-allowed;
            border-color: var(--text-dim);
            color: var(--text-dim);
        }

        /* Loading */
        .loading {
            display: none;
            text-align: center;
            padding: 32px;
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 4px;
            margin-bottom: 20px;
            position: relative;
            overflow: hidden;
        }
        .loading::before {
            content: '';
            position: absolute;
            top: 0; left: -100%;
            width: 100%; height: 2px;
            background: linear-gradient(90deg, transparent, var(--accent-blue), transparent);
            animation: scan-line 1.5s linear infinite;
        }
        @keyframes scan-line {
            0% { left: -100%; }
            100% { left: 100%; }
        }
        .loading-text {
            font-family: 'Share Tech Mono', monospace;
            font-size: 12px;
            color: var(--text-dim);
            letter-spacing: 3px;
            margin-bottom: 16px;
            animation: type-pulse 1s ease-in-out infinite;
        }
        @keyframes type-pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        .live-timer {
            font-family: 'Orbitron', monospace;
            font-size: 42px;
            font-weight: 900;
            color: var(--accent-blue);
            text-shadow: var(--glow-blue);
            letter-spacing: 4px;
        }
        .loading-bar {
            width: 200px;
            height: 2px;
            background: var(--border);
            margin: 16px auto 0;
            border-radius: 2px;
            overflow: hidden;
        }
        .loading-bar-fill {
            height: 100%;
            width: 30%;
            background: var(--accent-blue);
            box-shadow: var(--glow-blue);
            animation: loading-slide 1s ease-in-out infinite alternate;
        }
        @keyframes loading-slide {
            0% { transform: translateX(0); }
            100% { transform: translateX(233%); }
        }

        /* Result Card */
        .result-card {
            display: none;
            border-radius: 4px;
            padding: 28px;
            margin-bottom: 20px;
            position: relative;
            overflow: hidden;
            animation: result-appear 0.4s ease;
        }
        @keyframes result-appear {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .result-safe {
            background: rgba(0,255,136,0.04);
            border: 1px solid rgba(0,255,136,0.3);
        }
        .result-safe::before {
            content: '';
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 2px;
            background: linear-gradient(90deg, transparent, var(--accent-green), transparent);
        }
        .result-danger {
            background: rgba(255,34,68,0.04);
            border: 1px solid rgba(255,34,68,0.3);
        }
        .result-danger::before {
            content: '';
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 2px;
            background: linear-gradient(90deg, transparent, var(--accent-red), transparent);
            animation: danger-pulse 0.5s ease-in-out infinite alternate;
        }
        @keyframes danger-pulse {
            0% { opacity: 0.5; }
            100% { opacity: 1; }
        }
        .result-header {
            display: flex;
            align-items: center;
            gap: 16px;
            margin-bottom: 20px;
        }
        .result-icon {
            width: 56px; height: 56px;
            border-radius: 4px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 24px;
            flex-shrink: 0;
        }
        .result-safe .result-icon {
            background: rgba(0,255,136,0.1);
            border: 1px solid rgba(0,255,136,0.3);
            box-shadow: var(--glow-green);
        }
        .result-danger .result-icon {
            background: rgba(255,34,68,0.1);
            border: 1px solid rgba(255,34,68,0.3);
            box-shadow: var(--glow-red);
            animation: shake 0.5s ease-in-out infinite;
        }
        @keyframes shake {
            0%, 100% { transform: translateX(0); }
            25% { transform: translateX(-2px); }
            75% { transform: translateX(2px); }
        }
        .result-title {
            font-family: 'Orbitron', monospace;
            font-size: 20px;
            font-weight: 900;
            letter-spacing: 2px;
        }
        .result-safe .result-title { color: var(--accent-green); text-shadow: var(--glow-green); }
        .result-danger .result-title { color: var(--accent-red); text-shadow: var(--glow-red); }
        .result-subtitle {
            font-family: 'Share Tech Mono', monospace;
            font-size: 11px;
            color: var(--text-dim);
            margin-top: 4px;
            letter-spacing: 1px;
            word-break: break-word;
        }
        .result-metrics {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
            margin-top: 20px;
        }
        .metric-item {
            background: rgba(255,255,255,0.02);
            border: 1px solid var(--border);
            border-radius: 4px;
            padding: 14px;
            text-align: center;
        }
        .metric-value {
            font-family: 'Orbitron', monospace;
            font-size: 20px;
            font-weight: 700;
            color: var(--accent-blue);
            margin-bottom: 4px;
        }
        .result-safe .metric-value { color: var(--accent-green); }
        .result-danger .metric-value { color: var(--accent-red); }
        .metric-label {
            font-family: 'Share Tech Mono', monospace;
            font-size: 9px;
            color: var(--text-dim);
            letter-spacing: 2px;
            text-transform: uppercase;
        }

        /* VirusTotal Part */
        .vt-detail-box { margin-top: 16px; padding: 14px; background: rgba(0,170,255,0.04); border: 1px solid rgba(0,170,255,0.2); border-radius: 4px; }
        .vt-detail-title { font-family: 'Share Tech Mono', monospace; font-size: 9px; color: var(--accent-blue); letter-spacing: 2px; margin-bottom: 10px; }
        .vt-engine-row { display: flex; justify-content: space-between; font-family: 'Share Tech Mono', monospace; font-size: 11px; color: var(--text-dim); margin-bottom: 4px; }
        .vt-engine-row span { color: var(--text-primary); }

        /* Action Section */
        .action-section {
            display: none;
            margin-top: 20px;
            padding: 20px;
            background: rgba(255,34,68,0.04);
            border: 1px solid rgba(255,34,68,0.2);
            border-radius: 4px;
        }
        .action-label {
            font-family: 'Share Tech Mono', monospace;
            font-size: 10px;
            color: var(--accent-red);
            letter-spacing: 3px;
            margin-bottom: 14px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .action-label::before { content: '>>'; font-size: 8px; }
        .action-buttons {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
        }
        .action-btn {
            padding: 12px 8px;
            border: 1px solid;
            border-radius: 4px;
            font-family: 'Rajdhani', sans-serif;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 1px;
            cursor: pointer;
            transition: all 0.2s;
            background: transparent;
            text-transform: uppercase;
        }
        .btn-delete { border-color: var(--accent-red);    color: var(--accent-red); }
        .btn-delete:hover { background: var(--accent-red); color: var(--bg-primary); box-shadow: var(--glow-red); }
        .btn-quarantine { border-color: var(--accent-yellow); color: var(--accent-yellow); }
        .btn-quarantine:hover { background: var(--accent-yellow); color: var(--bg-primary); }
        .btn-keep { border-color: var(--text-dim);      color: var(--text-dim); }
        .btn-keep:hover { background: var(--text-dim); color: var(--bg-primary); }
        .action-result {
            display: none;
            margin-top: 12px;
            padding: 10px 14px;
            border-radius: 4px;
            font-family: 'Share Tech Mono', monospace;
            font-size: 12px;
            letter-spacing: 1px;
        }
        .action-success { background: rgba(0,255,136,0.08); border: 1px solid rgba(0,255,136,0.3); color: var(--accent-green); }
        .action-warning { background: rgba(255,204,0,0.08);  border: 1px solid rgba(255,204,0,0.3); color: var(--accent-yellow); }
        .action-error   { background: rgba(255,34,68,0.08);  border: 1px solid rgba(255,34,68,0.3); color: var(--accent-red); }

        /* Error */
        .error-msg {
            display: none;
            margin-top: 12px;
            padding: 12px 16px;
            background: rgba(255,34,68,0.08);
            border: 1px solid rgba(255,34,68,0.3);
            border-radius: 4px;
            font-family: 'Share Tech Mono', monospace;
            font-size: 12px;
            color: var(--accent-red);
        }

        /* History Section */
        .history-section { margin-top: 28px; }
        .history-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 16px;
            flex-wrap: wrap;
            gap: 10px;
        }
        .history-wrap {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 4px;
            overflow: hidden;
        }

        /* Table wrapper for horizontal scroll on small screens */
        .table-scroll-wrap {
            overflow-x: auto;
            -webkit-overflow-scrolling: touch;
        }
        .history-table { width: 100%; border-collapse: collapse; min-width: 500px; }
        .history-table th {
            padding: 10px 16px;
            text-align: left;
            font-family: 'Share Tech Mono', monospace;
            font-size: 9px;
            color: var(--text-dim);
            letter-spacing: 2px;
            text-transform: uppercase;
            background: rgba(255,255,255,0.02);
            border-bottom: 1px solid var(--border);
            white-space: nowrap;
        }
        .history-table td {
            padding: 12px 16px;
            font-size: 13px;
            border-bottom: 1px solid var(--border);
            font-family: 'Rajdhani', sans-serif;
            font-weight: 500;
        }
        .history-table tr:last-child td { border-bottom: none; }
        .history-table tr:hover td { background: rgba(255,255,255,0.02); }
        .tag-safe {
            font-family: 'Share Tech Mono', monospace;
            font-size: 11px;
            color: var(--accent-green);
            background: rgba(0,255,136,0.08);
            border: 1px solid rgba(0,255,136,0.2);
            padding: 2px 8px;
            border-radius: 2px;
            white-space: nowrap;
        }
        .tag-danger {
            font-family: 'Share Tech Mono', monospace;
            font-size: 11px;
            color: var(--accent-red);
            background: rgba(255,34,68,0.08);
            border: 1px solid rgba(255,34,68,0.2);
            padding: 2px 8px;
            border-radius: 2px;
            white-space: nowrap;
        }
        .history-summary {
            padding: 10px 16px;
            background: rgba(255,255,255,0.02);
            border-top: 1px solid var(--border);
            font-family: 'Share Tech Mono', monospace;
            font-size: 11px;
            color: var(--text-dim);
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
        }
        .summary-item span { color: var(--text-primary); }
        .summary-safe span { color: var(--accent-green); }
        .summary-threat span { color: var(--accent-red); }
        .empty-history {
            padding: 32px;
            text-align: center;
            font-family: 'Share Tech Mono', monospace;
            font-size: 12px;
            color: var(--text-dim);
            letter-spacing: 2px;
        }
        .btn-clear {
            padding: 6px 16px;
            background: transparent;
            border: 1px solid var(--border-bright);
            border-radius: 4px;
            color: var(--text-dim);
            font-family: 'Share Tech Mono', monospace;
            font-size: 10px;
            letter-spacing: 2px;
            cursor: pointer;
            transition: all 0.2s;
            white-space: nowrap;
        }
        .btn-clear:hover { border-color: var(--accent-red); color: var(--accent-red); }

        /* Corner Decorations */
        .corner-decoration {
            position: absolute;
            width: 12px; height: 12px;
            border-color: var(--accent-blue);
            border-style: solid;
            opacity: 0.5;
        }
        .corner-tl { top: 0; left: 0;  border-width: 2px 0 0 2px; }
        .corner-tr { top: 0; right: 0; border-width: 2px 2px 0 0; }
        .corner-bl { bottom: 0; left: 0;  border-width: 0 0 2px 2px; }
        .corner-br { bottom: 0; right: 0; border-width: 0 2px 2px 0; }

        /* Behavioral Monitor */
        .monitor-stats {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1px;
            background: var(--border);
            border-bottom: 1px solid var(--border);
        }
        .monitor-stat {
            background: var(--bg-card);
            padding: 16px;
            text-align: center;
        }
        .monitor-stat-value {
            font-family: 'Orbitron', monospace;
            font-size: 22px;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .monitor-stat-label {
            font-family: 'Share Tech Mono', monospace;
            font-size: 9px;
            color: var(--text-dim);
            letter-spacing: 1px;
        }

        /* Scan Stat Section - Explicit display control ids */
        #statsGrid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 12px;
            margin-bottom: 16px;
        }
        #statsChartRow {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
            margin-bottom: 16px;
        }
        #statsMethodRow {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 4px;
            padding: 16px;
        }

        /* Footer*/
        .footer {
            position: relative;
            z-index: 2;
            margin-top: 60px;
            background: linear-gradient(180deg, #030810 0%, #020408 100%);
            border-top: 1px solid var(--border-bright);
        }
        .footer::before {
            content: '';
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 1px;
            background: linear-gradient(90deg, transparent, var(--accent-blue), var(--accent-green), var(--accent-blue), transparent);
            animation: footer-glow 4s linear infinite;
        }
        # @keyframes footer-glow {
        #     0%   { background-position: -200% center; }
        #     100% { background-position: 200% center; }
        # }
        .footer-top {
            max-width: 1100px;
            margin: 0 auto;
            padding: 40px 24px 28px;
            display: grid;
            grid-template-columns: 2fr 1fr 1fr;
            gap: 40px;
        }
        .footer-brand .footer-logo {
            font-family: 'Orbitron', monospace;
            font-size: 20px;
            font-weight: 900;
            color: var(--accent-blue);
            letter-spacing: 3px;
            text-shadow: var(--glow-blue);
            margin-bottom: 8px;
        }
        .footer-brand .footer-tagline {
            font-family: 'Share Tech Mono', monospace;
            font-size: 10px;
            color: var(--text-dim);
            letter-spacing: 2px;
            margin-bottom: 16px;
            line-height: 1.6;
        }
        .footer-brand .footer-desc {
            font-family: 'Rajdhani', sans-serif;
            font-size: 13px;
            color: var(--text-dim);
            line-height: 1.7;
            max-width: 320px;
        }
        .footer-section-title {
            font-family: 'Share Tech Mono', monospace;
            font-size: 10px;
            color: var(--accent-blue);
            letter-spacing: 3px;
            text-transform: uppercase;
            margin-bottom: 16px;
            padding-bottom: 8px;
            border-bottom: 1px solid var(--border-bright);
        }
        .footer-info-item {
            display: flex;
            flex-direction: column;
            gap: 2px;
            margin-bottom: 14px;
        }
        .footer-info-label {
            font-family: 'Share Tech Mono', monospace;
            font-size: 9px;
            color: var(--text-dim);
            letter-spacing: 2px;
            text-transform: uppercase;
        }
        .footer-info-value {
            font-family: 'Rajdhani', sans-serif;
            font-size: 13px;
            font-weight: 600;
            color: var(--text-primary);
        }
        .footer-info-value.highlight { color: var(--accent-blue); }
        .footer-tech-item {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 10px;
            font-family: 'Share Tech Mono', monospace;
            font-size: 11px;
            color: var(--text-dim);
        }
        .footer-tech-dot {
            width: 6px; height: 6px;
            border-radius: 50%;
            background: var(--accent-green);
            box-shadow: 0 0 6px var(--accent-green);
            flex-shrink: 0;
        }
        .footer-tech-dot.red   { background: var(--accent-red);    box-shadow: 0 0 6px var(--accent-red); }
        .footer-tech-dot.blue  { background: var(--accent-blue);   box-shadow: 0 0 6px var(--accent-blue); }
        .footer-tech-dot.yellow{ background: var(--accent-yellow); box-shadow: 0 0 6px var(--accent-yellow); }
        .footer-divider {
            max-width: 1100px;
            margin: 0 auto;
            height: 1px;
            background: linear-gradient(90deg, transparent, var(--border-bright), transparent);
        }
        .footer-bottom {
            max-width: 1100px;
            margin: 0 auto;
            padding: 16px 24px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
        }
        .footer-bottom-left {
            font-family: 'Share Tech Mono', monospace;
            font-size: 10px;
            color: var(--text-dim);
            letter-spacing: 1px;
        }
        .footer-bottom-left span { color: var(--accent-blue); }
        .footer-badge { font-family: 'Share Tech Mono', monospace; font-size: 9px; letter-spacing: 2px; padding: 4px 10px; border-radius: 2px; }
        .footer-badge.green { color: var(--accent-green); border: 1px solid rgba(0,255,136,0.3); background: rgba(0,255,136,0.05); }
        .footer-badge.blue { color: var(--accent-blue); border: 1px solid rgba(0,170,255,0.3); background: rgba(0,170,255,0.05); }
        .footer-badge.yellow { color: var(--accent-yellow); border: 1px solid rgba(255,204,0,0.3); background: rgba(255,204,0,0.05); }

        @media (max-width: 900px) {
            .header { padding: 0 20px; height: 60px; }
            .logo { font-size: 14px; letter-spacing: 2px; }
            .logo-sub { display: none; }
            .header-time { display: none; }
            .container { padding: 20px 16px; }
            .stats-grid { grid-template-columns: repeat(2, 1fr); }
            .result-metrics { grid-template-columns: repeat(2, 1fr); }
            #statsGrid { grid-template-columns: repeat(2, 1fr) !important; }
            #statsChartRow { grid-template-columns: 1fr !important; }
            .footer-top { grid-template-columns: 1fr 1fr; gap: 24px; }
            .footer-brand { grid-column: 1 / -1; }
            .monitor-stats { grid-template-columns: repeat(2, 1fr); }
            .upload-area { padding: 32px 20px; }
        }

        @media (max-width: 600px) {
            .header { padding: 0 14px; height: 56px; }
            .logo { font-size: 13px; letter-spacing: 1px; gap: 8px; }
            .logo-icon { width: 30px; height: 30px; font-size: 9px; }
            .status-indicator { font-size: 10px; }
            .container { padding: 16px 12px; }
            .stats-grid { grid-template-columns: 1fr 1fr; gap: 8px; }
            .stat-value { font-size: 22px; }
            .result-metrics { grid-template-columns: 1fr; }
            .result-title { font-size: 16px; }
            .metric-value { font-size: 18px; }
            .action-buttons { grid-template-columns: 1fr; }
            #statsGrid { grid-template-columns: 1fr 1fr !important; }
            #statsChartRow { grid-template-columns: 1fr !important; }
            .footer-top { grid-template-columns: 1fr; gap: 20px; padding: 24px 16px 16px; }
            .footer-brand { grid-column: auto; }
            .footer-brand .footer-desc { max-width: 100%; }
            .footer-bottom { padding: 12px 16px; font-size: 9px; }
            .monitor-stats { grid-template-columns: repeat(2, 1fr); }
            .monitor-stat-value { font-size: 18px; }
            .upload-area { padding: 24px 14px; }
            .upload-text { font-size: 14px; }
            .upload-sub { font-size: 10px; letter-spacing: 0; }
            .scan-card { padding: 18px 14px; }
            .scan-title { font-size: 11px; letter-spacing: 1px; margin-bottom: 16px; }
            .scan-btn { font-size: 11px; letter-spacing: 2px; padding: 14px; }
            .live-timer { font-size: 30px; }
            .loading-text { font-size: 10px; letter-spacing: 2px; }
            .result-header { flex-direction: column; align-items: flex-start; gap: 10px; }
            .section-label { font-size: 9px; letter-spacing: 2px; }
            .history-header { flex-direction: column; align-items: flex-start; }
            .btn-clear { font-size: 9px; padding: 5px 12px; }
        }

        @media (max-width: 380px) {
            .stats-grid { grid-template-columns: 1fr; }
            #statsGrid  { grid-template-columns: 1fr !important; }
            .stat-value { font-size: 20px; }
            .live-timer { font-size: 24px; }
            .result-title { font-size: 14px; }
        }

        /* Confidence Score */
        .confidence-wrap {
            display: none;
            margin-top: 14px;
            padding: 14px 16px;
            background: rgba(0,170,255,0.04);
            border: 1px solid rgba(0,170,255,0.15);
            border-radius: 4px;
        }
        .confidence-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }
        .confidence-label {
            font-family: 'Share Tech Mono', monospace;
            font-size: 9px;
            color: var(--text-dim);
            letter-spacing: 2px;
            text-transform: uppercase;
        }
        .confidence-pct {
            font-family: 'Orbitron', monospace;
            font-size: 16px;
            font-weight: 700;
        }
        .confidence-track {
            height: 6px;
            background: var(--border);
            border-radius: 3px;
            overflow: hidden;
        }
        .confidence-fill {
            height: 100%;
            border-radius: 3px;
            transition: width 0.6s ease;
        }

        /* File Hash */
        .hash-wrap {
            display: none;
            margin-top: 14px;
            padding: 14px 16px;
            background: rgba(255,255,255,0.02);
            border: 1px solid var(--border);
            border-radius: 4px;
        }
        .hash-title {
            font-family: 'Share Tech Mono', monospace;
            font-size: 9px;
            color: var(--text-dim);
            letter-spacing: 2px;
            text-transform: uppercase;
            margin-bottom: 10px;
        }
        .hash-row {
            display: flex;
            align-items: flex-start;
            gap: 10px;
            margin-bottom: 6px;
        }
        .hash-row:last-child { margin-bottom: 0; }
        .hash-type {
            font-family: 'Share Tech Mono', monospace;
            font-size: 9px;
            color: var(--accent-blue);
            background: rgba(0,170,255,0.1);
            padding: 2px 6px;
            border-radius: 2px;
            min-width: 54px;
            text-align: center;
            flex-shrink: 0;
            margin-top: 1px;
        }
        .hash-value {
            font-family: 'Share Tech Mono', monospace;
            font-size: 11px;
            color: var(--text-dim);
            word-break: break-all;
            line-height: 1.4;
        }

        /* System Performance */
        .perf-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
            margin-bottom: 28px;
        }
        .perf-card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 4px;
            padding: 18px 16px;
            position: relative;
            overflow: hidden;
        }
        .perf-card::before {
            content: '';
            position: absolute;
            top: 0; left: 0;
            width: 3px; height: 100%;
            background: var(--accent-blue);
            box-shadow: var(--glow-blue);
        }
        .perf-label {
            font-family: 'Share Tech Mono', monospace;
            font-size: 9px;
            color: var(--text-dim);
            letter-spacing: 2px;
            text-transform: uppercase;
            margin-bottom: 6px;
        }
        .perf-value {
            font-family: 'Orbitron', monospace;
            font-size: 22px;
            font-weight: 700;
            color: var(--accent-blue);
            text-shadow: var(--glow-blue);
            line-height: 1;
            margin-bottom: 8px;
        }
        .perf-bar-track {
            height: 4px;
            background: var(--border);
            border-radius: 2px;
            overflow: hidden;
        }
        .perf-bar-fill {
            height: 100%;
            border-radius: 2px;
            transition: width 0.5s ease;
        }

        /* Theme Toggle */
        .theme-toggle-btn {
            padding: 5px 12px;
            background: transparent;
            border: 1px solid var(--border-bright);
            border-radius: 4px;
            color: var(--text-dim);
            font-family: 'Share Tech Mono', monospace;
            font-size: 10px;
            letter-spacing: 2px;
            cursor: pointer;
            transition: all 0.2s;
        }
        .theme-toggle-btn:hover {
            border-color: var(--accent-blue);
            color: var(--accent-blue);
        }

        /* Light theme overrides */
        html[data-theme="light"] {
            --bg-primary: #f0f4f8;
            --bg-card: #ffffff;
            --text-primary: #1a2535;
            --text-dim: #64748b;
            --border: #cbd5e1;
            --border-bright: #94a3b8;
        }
        html[data-theme="light"] body::before { display: none; }
        html[data-theme="light"] body::after  { display: none; }
        html[data-theme="light"] .header {
            background: #ffffff;
        }
        html[data-theme="light"] .stat-card,
        html[data-theme="light"] .scan-card,
        html[data-theme="light"] .loading,
        html[data-theme="light"] .result-card,
        html[data-theme="light"] .history-wrap,
        html[data-theme="light"] .perf-card {
            background: #ffffff;
            box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        }
        html[data-theme="light"] .footer {
            background: #ffffff;
        }

        /* SHAP Chart container */
        .shap-chart-container {
            margin-bottom: 16px;
        }

        /* Timeline chart container */
        .timeline-chart-container {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 4px;
            padding: 16px;
            margin-bottom: 16px;
        }
        .timeline-chart-title {
            font-family: 'Share Tech Mono', monospace;
            font-size: 9px;
            color: var(--text-dim);
            letter-spacing: 2px;
            margin-bottom: 12px;
        }
    </style>
</head>
<body>
<div class="wrapper">

    <!-- Header -->
    <header class="header">
        <div class="logo">
            <div class="logo-icon">RX</div>
            <div>
                <div>RAXEN</div>
                <div class="logo-sub">Ransomware AI eXecution Engine & Neutralizer</div>
            </div>
        </div>
        <div class="header-right">
            <div class="status-indicator">
                <div class="status-dot"></div>
                SYSTEM ONLINE
            </div>
            <div class="header-time" id="headerTime"></div>
            <button class="theme-toggle-btn" onclick="toggleTheme()" id="themeBtn">DARK MODE</button>
        </div>
    </header>

    <div class="container">
        <!-- System Metrics -->
        <div class="section-label">// SYSTEM METRICS</div>
        <div class="stats-grid">
            <div class="stat-card">
                <div class="corner-decoration corner-tl"></div>
                <div class="corner-decoration corner-br"></div>
                <div class="stat-label">Detection Accuracy</div>
                <div class="stat-value">93.29</div>
                <div class="stat-unit">PERCENT</div>
            </div>
            <div class="stat-card">
                <div class="corner-decoration corner-tl"></div>
                <div class="corner-decoration corner-br"></div>
                <div class="stat-label">Inference Speed</div>
                <div class="stat-value">0.04</div>
                <div class="stat-unit">MILLISECONDS</div>
            </div>
            <div class="stat-card">
                <div class="corner-decoration corner-tl"></div>
                <div class="corner-decoration corner-br"></div>
                <div class="stat-label">Feature Vectors</div>
                <div class="stat-value">50</div>
                <div class="stat-unit">DIMENSIONS</div>
            </div>
            <div class="stat-card">
                <div class="corner-decoration corner-tl"></div>
                <div class="corner-decoration corner-br"></div>
                <div class="stat-label">Model Footprint</div>
                <div class="stat-value">649</div>
                <div class="stat-unit">KILOBYTES</div>
            </div>
        </div>

        <!-- System Performance -->
        <div class="section-label">// SYSTEM PERFORMANCE</div>
        <div class="perf-grid">
            <div class="perf-card">
                <div class="corner-decoration corner-tl"></div>
                <div class="corner-decoration corner-br"></div>
                <div class="perf-label">CPU Usage</div>
                <div class="perf-value" id="cpuVal">--%</div>
                <div class="perf-bar-track">
                    <div class="perf-bar-fill" id="cpuBar" style="width:0%; background:var(--accent-blue);"></div>
                </div>
            </div>
            <div class="perf-card">
                <div class="corner-decoration corner-tl"></div>
                <div class="corner-decoration corner-br"></div>
                <div class="perf-label">Memory Usage</div>
                <div class="perf-value" id="memVal">--%</div>
                <div class="perf-bar-track">
                    <div class="perf-bar-fill" id="memBar" style="width:0%; background:var(--accent-green);"></div>
                </div>
            </div>
        </div>
        
        <!-- Scan Card -->
        <div class="scan-card">
            <div class="corner-decoration corner-tl"></div>
            <div class="corner-decoration corner-tr"></div>
            <div class="corner-decoration corner-bl"></div>
            <div class="corner-decoration corner-br"></div>
            <div class="scan-title">>> THREAT ANALYSIS MODULE</div>
            <div class="upload-area" onclick="document.getElementById('fileInput').click()">
                <span class="upload-icon">[+]</span>
                <div class="upload-text">DROP TARGET FILE HERE</div>
                <div class="upload-sub">[ CLICK TO SELECT ] - ALL FILE TYPES SUPPORTED</div>
                <div class="file-selected" id="fileName"></div>
            </div>
            <input type="file" id="fileInput" onchange="fileSelected(this)">
            <button class="scan-btn" id="scanBtn" onclick="scanFile()" disabled>
                INITIATE SCAN
            </button>
            <div class="error-msg" id="errorMsg"></div>
        </div>

        <!-- Loading -->
        <div class="loading" id="loading">
            <div class="loading-text">[ ANALYZING THREAT SIGNATURE... ]</div>
            <div class="live-timer" id="liveTimer">0.00s</div>
            <div class="loading-bar"><div class="loading-bar-fill"></div></div>
        </div>

        <!-- Result -->
        <div class="result-card" id="resultCard">
            <div class="corner-decoration corner-tl"></div>
            <div class="corner-decoration corner-tr"></div>
            <div class="corner-decoration corner-bl"></div>
            <div class="corner-decoration corner-br"></div>
            <div class="result-header">
                <div class="result-icon" id="resultIcon"></div>
                <div style="flex:1; min-width:0;">
                    <div class="result-title" id="resultTitle"></div>
                    <div class="result-subtitle" id="resultMessage"></div>
                </div>
            </div>
            <div class="result-metrics">
                <div class="metric-item">
                    <div class="metric-value" id="resultStatus">-</div>
                    <div class="metric-label">Threat Status</div>
                </div>
                <div class="metric-item">
                    <div class="metric-value" id="resultTime">-</div>
                    <div class="metric-label">Scan Duration</div>
                </div>
                <div class="metric-item">
                    <div class="metric-value" id="resultFile">-</div>
                    <div class="metric-label">File Size</div>
                </div>
            </div>

            <!-- Confidence Score -->
            <div class="confidence-wrap" id="confidenceWrap">
                <div class="confidence-header">
                    <div class="confidence-label">Detection Confidence</div>
                    <div class="confidence-pct" id="confidencePct">0%</div>
                </div>
                <div class="confidence-track">
                    <div class="confidence-fill" id="confidenceFill" style="width:0%;"></div>
                </div>
            </div>

            <!-- File Hash -->
            <div class="hash-wrap" id="hashWrap">
                <div class="hash-title">File Integrity Hashes</div>
                <div class="hash-row">
                    <span class="hash-type">MD5</span>
                    <span class="hash-value" id="hashMd5">-</span>
                </div>
                <div class="hash-row">
                    <span class="hash-type">SHA-256</span>
                    <span class="hash-value" id="hashSha256">-</span>
                </div>
            </div>

            <div id="vtDetailBox" class="vt-detail-box" style="display:none;">
                <div class="vt-detail-title">VIRUSTOTAL SCAN DETAILS</div>
                <div class="vt-engine-row">Engines Detected <span id="vtEnginesDetected">-</span></div>
                <div class="vt-engine-row">Total Engines <span id="vtEnginesTotal">-</span></div>
                <div class="vt-engine-row">Confidence <span id="vtConfidence">-</span></div>
                <div class="vt-engine-row">Scan Type <span id="vtCached">-</span></div>
                <div id="vtDetectionsList" style="margin-top:8px; font-family:'Share Tech Mono',monospace; font-size:10px; color:var(--accent-red);"></div>
            </div>

            <!-- SHAP explaination section -->
            <div id="shapSection" style="display:none; margin-top:20px;">
                <div style="background:rgba(0,170,255,0.04); border:1px solid rgba(0,170,255,0.2); border-radius:4px; padding:20px;">
                    <div id="shapTitle" style="font-family:'Share Tech Mono',monospace; font-size:10px; color:var(--accent-blue); letter-spacing:3px; margin-bottom:16px;">
                        >> XAI - WHY WAS THIS FILE FLAGGED?
                    </div>
                    <div id="shapLoading" style="text-align:center; padding:16px; font-family:'Share Tech Mono',monospace; font-size:11px; color:var(--text-dim);">
                        [ COMPUTING SHAP VALUES... ]
                    </div>
                    <div id="shapContent" style="display:none;">
                        <div class="shap-chart-container">
                            <canvas id="shapBarChart" height="300"></canvas>
                        </div>
                        <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:16px;">
                            <div style="background:rgba(255,34,68,0.06); border:1px solid rgba(255,34,68,0.2); border-radius:4px; padding:12px; text-align:center;">
                                <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); margin-bottom:6px;">RISK CONTRIBUTION</div>
                                <div style="font-family:'Orbitron',monospace; font-size:18px; font-weight:700; color:var(--accent-red);" id="shapPositive">0</div>
                            </div>
                            <div style="background:rgba(0,255,136,0.06); border:1px solid rgba(0,255,136,0.2); border-radius:4px; padding:12px; text-align:center;">
                                <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); margin-bottom:6px;">SAFETY CONTRIBUTION</div>
                                <div style="font-family:'Orbitron',monospace; font-size:18px; font-weight:700; color:var(--accent-green);" id="shapNegative">0</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            <div class="action-section" id="actionSection">
                <div class="action-label">THREAT RESPONSE - SELECT ACTION</div>
                <div class="action-buttons">
                    <button class="action-btn btn-delete" onclick="fileAction('delete')">TERMINATE FILE</button>
                    <button class="action-btn btn-quarantine" onclick="fileAction('quarantine')">QUARANTINE</button>
                    <button class="action-btn btn-keep" onclick="fileAction('keep')">IGNORE THREAT</button>
                </div>
                <div class="action-result" id="actionResult"></div>
            </div>
        </div>

        <!-- Scan History -->
        <div class="history-section">
            <div class="history-header">
                <div class="section-label" style="margin:0; flex:1;">// SCAN HISTORY LOG</div>
                <div style="display:flex; gap:10px; flex-wrap:wrap;">
                    <button class="btn-clear" onclick="exportCSV()"
                        style="border-color:var(--accent-green); color:var(--accent-green);">
                        EXPORT CSV
                    </button>
                    <button class="btn-clear" onclick="generateReport()"
                        style="border-color:var(--accent-blue); color:var(--accent-blue);">
                        GENERATE REPORT
                    </button>
                    <button class="btn-clear" onclick="clearHistory()">CLEAR LOG</button>
                </div>
            </div>
            <div class="history-wrap">
                <div class="table-scroll-wrap">
                    <table class="history-table">
                        <thead>
                            <tr>
                                <th>Target File</th>
                                <th>Threat Status</th>
                                <th>Duration</th>
                                <th>File Size</th>
                                <th>Timestamp</th>
                            </tr>
                        </thead>
                        <tbody id="historyBody">
                            <tr><td colspan="5" class="empty-history">[ NO SCAN RECORDS FOUND ]</td></tr>
                        </tbody>
                    </table>
                </div>
                <div class="history-summary" id="historySummary" style="display:none;">
                    <div class="summary-item">TOTAL SCANS: <span id="sumTotal">0</span></div>
                    <div class="summary-safe">CLEAN: <span id="sumSafe">0</span></div>
                    <div class="summary-threat">THREATS: <span id="sumThreats">0</span></div>
                </div>
            </div>
        </div>

        <!-- Scan Statistics -->
        <div class="history-section" style="margin-top: 28px;">
            <div class="history-header">
                <div class="section-label" style="margin:0; flex:1;">// SCAN STATISTICS</div>
                <button class="btn-clear" onclick="loadStats()"
                    style="border-color:var(--accent-blue); color:var(--accent-blue);">
                    REFRESH
                </button>
            </div>
            <div id="statsContainer">
                <div id="statsGrid">
                    <div style="background:var(--bg-card); border:1px solid var(--border); border-radius:4px; padding:20px 16px; position:relative; overflow:hidden;">
                        <div style="position:absolute; top:0; left:0; width:3px; height:100%; background:var(--accent-blue); box-shadow:var(--glow-blue);"></div>
                        <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); letter-spacing:2px; margin-bottom:8px;">TOTAL SCANS</div>
                        <div style="font-family:'Orbitron',monospace; font-size:28px; font-weight:700; color:var(--accent-blue); text-shadow:var(--glow-blue);" id="statsTotalScans">0</div>
                    </div>
                    <div style="background:var(--bg-card); border:1px solid var(--border); border-radius:4px; padding:20px 16px; position:relative; overflow:hidden;">
                        <div style="position:absolute; top:0; left:0; width:3px; height:100%; background:var(--accent-green); box-shadow:var(--glow-green);"></div>
                        <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); letter-spacing:2px; margin-bottom:8px;">CLEAN FILES</div>
                        <div style="font-family:'Orbitron',monospace; font-size:28px; font-weight:700; color:var(--accent-green); text-shadow:var(--glow-green);" id="statsClean">0</div>
                    </div>
                    <div style="background:var(--bg-card); border:1px solid var(--border); border-radius:4px; padding:20px 16px; position:relative; overflow:hidden;">
                        <div style="position:absolute; top:0; left:0; width:3px; height:100%; background:var(--accent-red); box-shadow:var(--glow-red);"></div>
                        <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); letter-spacing:2px; margin-bottom:8px;">THREATS FOUND</div>
                        <div style="font-family:'Orbitron',monospace; font-size:28px; font-weight:700; color:var(--accent-red); text-shadow:var(--glow-red);" id="statsThreats">0</div>
                    </div>
                    <div style="background:var(--bg-card); border:1px solid var(--border); border-radius:4px; padding:20px 16px; position:relative; overflow:hidden;">
                        <div style="position:absolute; top:0; left:0; width:3px; height:100%; background:var(--accent-yellow);"></div>
                        <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); letter-spacing:2px; margin-bottom:8px;">AVG SCAN TIME</div>
                        <div style="font-family:'Orbitron',monospace; font-size:28px; font-weight:700; color:var(--accent-yellow);" id="statsAvgTime">0ms</div>
                    </div>
                </div>
                <div id="statsChartRow">
                    <div style="background:var(--bg-card); border:1px solid var(--border); border-radius:4px; padding:20px;">
                        <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); letter-spacing:2px; margin-bottom:16px;">THREAT DISTRIBUTION</div>
                        <canvas id="threatPieChart" height="200"></canvas>
                    </div>
                    <div style="background:var(--bg-card); border:1px solid var(--border); border-radius:4px; padding:20px;">
                        <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); letter-spacing:2px; margin-bottom:16px;">SCAN METHOD BREAKDOWN</div>
                        <canvas id="methodBarChart" height="200"></canvas>
                    </div>
                </div>

                <div class="timeline-chart-container" id="timelineContainer" style="display:none;">
                    <div class="timeline-chart-title">SCAN ACTIVITY TIMELINE</div>
                    <canvas id="timelineChart" height="120"></canvas>
                </div>

                <div id="statsMethodRow">
                    <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:16px;">
                        <div style="text-align:center;">
                            <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); letter-spacing:2px; margin-bottom:8px;">ONNX SCANS</div>
                            <div style="font-family:'Orbitron',monospace; font-size:20px; font-weight:700; color:var(--accent-blue);" id="statsOnnx">0</div>
                        </div>
                        <div style="text-align:center;">
                            <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); letter-spacing:2px; margin-bottom:8px;">VIRUSTOTAL SCANS</div>
                            <div style="font-family:'Orbitron',monospace; font-size:20px; font-weight:700; color:var(--accent-green);" id="statsVT">0</div>
                        </div>
                        <div style="text-align:center;">
                            <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); letter-spacing:2px; margin-bottom:8px;">LAST SCAN</div>
                            <div style="font-family:'Share Tech Mono',monospace; font-size:13px; color:var(--text-primary);" id="statsLastScan">N/A</div>
                        </div>
                    </div>
                </div>
                <div id="statsEmpty" style="background:var(--bg-card); border:1px solid var(--border); border-radius:4px; padding:32px; text-align:center;">    
                    <div style="font-family:'Share Tech Mono',monospace; font-size:12px; color:var(--text-dim); letter-spacing:2px;">
                        [ NO SCAN DATA AVAILABLE - SCAN FILES TO SEE STATISTICS ]
                    </div>
                </div>
            </div>
        </div>

        <!-- Behavioral Monitor -->
        <div class="history-section" style="margin-top: 28px;">
            <div class="history-header">
                <div class="section-label" style="margin:0; flex:1;">// BEHAVIORAL MONITOR</div>
                <div style="display:flex; gap:10px;">
                    <button class="btn-clear" id="startMonitorBtn" onclick="startMonitor()"
                        style="border-color:var(--accent-green); color:var(--accent-green);">
                        START MONITOR
                    </button>
                    <button class="btn-clear" id="stopMonitorBtn" onclick="stopMonitor()"
                        style="display:none; border-color:var(--accent-red); color:var(--accent-red);">
                        STOP MONITOR
                    </button>
                </div>
            </div>
            <div class="history-wrap" id="monitorCard" style="display:none;">
                <div style="padding:20px; border-bottom:1px solid var(--border);">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; flex-wrap:wrap; gap:8px;">
                        <div style="font-family:'Share Tech Mono',monospace; font-size:10px; color:var(--text-dim); letter-spacing:2px;">SYSTEM THREAT LEVEL</div>
                        <div style="font-family:'Orbitron',monospace; font-size:18px; font-weight:900;" id="threatLevel">SAFE</div>
                    </div>
                    <div style="background:var(--border); height:6px; border-radius:3px; overflow:hidden;">
                        <div id="riskBar" style="height:100%; width:0%; background:var(--accent-green); transition:all 0.5s; border-radius:3px;"></div>
                    </div>
                    <div style="display:flex; justify-content:space-between; margin-top:4px;">
                        <span style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim);">SAFE</span>
                        <span style="font-family:'Orbitron',monospace; font-size:12px; color:var(--accent-blue);" id="riskScore">0%</span>
                        <span style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim);">CRITICAL</span>
                    </div>
                </div>
                <div class="monitor-stats">
                    <div class="monitor-stat">
                        <div class="monitor-stat-value" style="color:var(--accent-blue);" id="statTotalEvents">0</div>
                        <div class="monitor-stat-label">TOTAL EVENTS</div>
                    </div>
                    <div class="monitor-stat">
                        <div class="monitor-stat-value" style="color:var(--accent-yellow);" id="statRecentEvents">0</div>
                        <div class="monitor-stat-label">RECENT EVENTS</div>
                    </div>
                    <div class="monitor-stat">
                        <div class="monitor-stat-value" style="color:var(--accent-red);" id="statEncrypted">0</div>
                        <div class="monitor-stat-label">ENCRYPTED FILES</div>
                    </div>
                    <div class="monitor-stat">
                        <div class="monitor-stat-value" style="color:var(--accent-yellow);" id="statRenamed">0</div>
                        <div class="monitor-stat-label">RENAMED FILES</div>
                    </div>
                    <div class="monitor-stat">
                        <div class="monitor-stat-value" style="color:var(--accent-red);" id="statDeleted">0</div>
                        <div class="monitor-stat-label">DELETED FILES</div>
                    </div>
                    <div class="monitor-stat">
                        <div class="monitor-stat-value" style="color:var(--accent-red);" id="statSuspProc">0</div>
                        <div class="monitor-stat-label">SUSP PROCESSES</div>
                    </div>
                </div>
                <div style="padding:16px;">
                    <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); letter-spacing:2px; margin-bottom:12px;">LIVE ALERTS</div>
                    <div id="alertsList">
                        <div style="font-family:'Share Tech Mono',monospace; font-size:11px; color:var(--text-dim); text-align:center; padding:16px;">
                            [ NO ALERTS - SYSTEM CLEAN ]
                        </div>
                    </div>
                </div>
                <div style="padding:12px 16px; background:rgba(255,255,255,0.02); border-top:1px solid var(--border);">
                    <div style="font-family:'Share Tech Mono',monospace; font-size:9px; color:var(--text-dim); letter-spacing:2px; margin-bottom:8px;">MONITORED PATHS</div>
                    <div id="monitoredPaths" style="font-family:'Share Tech Mono',monospace; font-size:11px; color:var(--accent-blue); word-break:break-all;"></div>
                </div>
            </div>
        </div>
    </div>

    <!-- Footer -->
    <footer class="footer">
        <div class="footer-top">
            <div class="footer-brand">
                <div class="footer-logo">RAXEN</div>
                <div class="footer-tagline">Ransomware AI eXecution Engine & Neutralizer</div>
                <div class="footer-desc">
                    An AI-powered endpoint security solution built to detect ransomware
                    in real time using machine learning, behavioral analysis and
                    multi-engine threat intelligence before damage occurs.
                </div>
            </div>
            <div>
                <div class="footer-section-title">DEVELOPER</div>
                <div class="footer-info-item">
                    <div class="footer-info-label">Name</div>
                    <div class="footer-info-value highlight">Khatri Mann Jatinkumar</div>
                </div>
                <div class="footer-info-item">
                    <div class="footer-info-label">Program</div>
                    <div class="footer-info-value">MSc Artificial Intelligence & Cyber Security</div>
                </div>
                <div class="footer-info-item">
                    <div class="footer-info-label">Institution</div>
                    <div class="footer-info-value">CHRIST University, Bangalore</div>
                </div>
                <div class="footer-info-item">
                    <div class="footer-info-label">Internship</div>
                    <div class="footer-info-value highlight">PurpleSynapz, Bangalore</div>
                </div>
            </div>
            <div>
                <div class="footer-section-title">TECH STACK</div>
                <div class="footer-tech-item"><div class="footer-tech-dot blue"></div> XGBoost + ONNX Runtime</div>
                <div class="footer-tech-item"><div class="footer-tech-dot green"></div> VirusTotal API v3</div>
                <div class="footer-tech-item"><div class="footer-tech-dot yellow"></div> Flask + Python 3.12</div>
                <div class="footer-tech-item"><div class="footer-tech-dot blue"></div> EMBER 2018 Dataset</div>
                <div class="footer-tech-item"><div class="footer-tech-dot green"></div> SHAP Explainability</div>
                <div class="footer-tech-item"><div class="footer-tech-dot yellow"></div> Behavioral Monitor</div>
                <div class="footer-tech-item"><div class="footer-tech-dot red"></div> ReportLab PDF Engine</div>
                <div class="footer-tech-item"><div class="footer-tech-dot blue"></div> Chart.js Visualization</div>
            </div>
        </div>
        <div class="footer-divider"></div>
        <div class="footer-bottom">
            <div class="footer-bottom-left">
                RAXEN v2.0 &nbsp;|&nbsp;
                Developed by <span>Khatri Mann Jatinkumar</span> &nbsp;|&nbsp;
                Christ University Bangalore Yeshwanthpur Campus &nbsp;|&nbsp;
                Cyber Security Research Intern @<a href="https://purplesynapz.com" target="_blank" style="color:var(--accent-blue); text-decoration:none;">PurpleSynapz</a>
            </div>
        </div>
    </footer>
</div>

<script>
    let selectedFile = null;
    let maliciousFilePath = '';
    let timerInterval = null;
    let timerStart = null;
    let monitorInterval = null;
    let threatChart = null;
    let methodChart = null;
    let timelineChart = null;
    let shapBarChart = null;
    let isDark = true;

    // Live Clock
    function updateClock() {
        document.getElementById('headerTime').textContent =
            new Date().toLocaleTimeString('en-US', { hour12: false }) + ' UTC';
    }
    updateClock();
    setInterval(updateClock, 1000);

    // Theme toggle
    function toggleTheme() {
        isDark = !isDark;
        document.documentElement.setAttribute('data-theme', isDark ? 'dark' : 'light');
        document.getElementById('themeBtn').textContent = isDark ? 'DARK MODE' : 'LIGHT MODE';
    }

    // Performance metrics
    async function updatePerf() {
        try {
            const r   = await fetch('/perf');
            const d   = await r.json();
            const cpu = d.cpu   || 0;
            const mem = d.memory || 0;

            document.getElementById('cpuVal').textContent = cpu + '%';
            document.getElementById('memVal').textContent = mem + '%';
            document.getElementById('cpuBar').style.width = cpu + '%';
            document.getElementById('memBar').style.width = mem + '%';

            document.getElementById('cpuBar').style.background =
                cpu > 80 ? 'var(--accent-red)' :
                cpu > 60 ? 'var(--accent-yellow)' : 'var(--accent-blue)';
            document.getElementById('memBar').style.background =
                mem > 80 ? 'var(--accent-red)' :
                mem > 60 ? 'var(--accent-yellow)' : 'var(--accent-green)';
        } catch(e) {}
    }
    updatePerf();
    setInterval(updatePerf, 5000);

    window.onload = function() {
        loadHistory();
        loadStats();
    }

    // File selection
    function fileSelected(input) {
        if (input.files.length > 0) {
            selectedFile = input.files[0];
            const fn = document.getElementById('fileName');
            fn.textContent = '[ ' + selectedFile.name + ' ]';
            fn.style.display = 'block';
            document.getElementById('scanBtn').disabled = false;
            document.getElementById('errorMsg').style.display = 'none';
            document.getElementById('resultCard').style.display = 'none';
            document.getElementById('actionSection').style.display = 'none';
            document.getElementById('actionResult').style.display = 'none';
            document.getElementById('shapSection').style.display = 'none';
            document.getElementById('vtDetailBox').style.display = 'none';
            document.getElementById('confidenceWrap').style.display = 'none';
            document.getElementById('hashWrap').style.display = 'none';
        }
    }

    // Timer
    function startTimer() {
        timerStart = Date.now();
        document.getElementById('liveTimer').textContent = '0.00s';
        timerInterval = setInterval(() => { 
            const elapsed = (Date.now() - timerStart) / 1000;
            document.getElementById('liveTimer').textContent = elapsed.toFixed(2) + 's';
        }, 10);
    }

    function stopTimer() {
        clearInterval(timerInterval);
        return ((Date.now() - timerStart) / 1000).toFixed(2) + 's';
    }

    // Scan
    async function scanFile() {
        if (!selectedFile) return;

        document.getElementById('loading').style.display = 'block';
        document.getElementById('resultCard').style.display = 'none';
        document.getElementById('errorMsg').style.display = 'none';
        document.getElementById('actionSection').style.display = 'none';
        document.getElementById('shapSection').style.display = 'none';
        document.getElementById('vtDetailBox').style.display = 'none';
        document.getElementById('confidenceWrap').style.display = 'none';
        document.getElementById('hashWrap').style.display = 'none';
        document.getElementById('scanBtn').disabled = true;

        startTimer();

        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            const response = await fetch('/scan', { method: 'POST', body: formData });
            const result   = await response.json();
            const elapsed  = stopTimer();

            document.getElementById('loading').style.display = 'none';
            document.getElementById('scanBtn').disabled = false;

            if (result.error) {
                document.getElementById('errorMsg').textContent = '[ ERROR ] ' + result.error;
                document.getElementById('errorMsg').style.display = 'block';
                return;
            }

            const card = document.getElementById('resultCard');
            card.style.display = 'block';

            if (result.prediction === 'MALICIOUS') {
                card.className = 'result-card result-danger';
                document.getElementById('resultIcon').textContent = '!';
                document.getElementById('resultTitle').textContent = 'THREAT DETECTED';
                let msg = 'RANSOMWARE SIGNATURE IDENTIFIED - IMMEDIATE ACTION REQUIRED';
                if (result.vt_data) {
                    msg += ' | ' + result.vt_data.malicious + '/' + result.vt_data.total + ' ENGINES DETECTED';
                }
                msg += ' | METHOD: ' + result.method;
                document.getElementById('resultMessage').textContent = msg;
                document.getElementById('resultStatus').textContent = 'DANGER';
                maliciousFilePath = result.filepath;
                document.getElementById('actionSection').style.display = 'block';
                document.getElementById('actionResult').style.display = 'none';
            } else {
                card.className = 'result-card result-safe';
                document.getElementById('resultIcon').textContent = 'OK';
                document.getElementById('resultTitle').textContent = 'TARGET CLEAN';
                let safeMsg = 'NO RANSOMWARE SIGNATURE DETECTED - FILE APPEARS LEGITIMATE';
                if (result.vt_data) {
                    safeMsg += ' | 0/' + result.vt_data.total + ' ENGINES DETECTED';
                }
                safeMsg += ' | METHOD: ' + result.method;
                document.getElementById('resultMessage').textContent = safeMsg;
                document.getElementById('resultStatus').textContent = 'SAFE';
                document.getElementById('actionSection').style.display = 'none';
            }

            document.getElementById('resultTime').textContent = elapsed;
            document.getElementById('resultFile').textContent = result.file_size;
            
            // Confidence Score
            if (result.confidence !== null && result.confidence !== undefined) {
                const conf  = result.confidence;
                const isMal = result.prediction === 'MALICIOUS';
                document.getElementById('confidenceWrap').style.display = 'block';
                document.getElementById('confidencePct').textContent = conf + '%';
                document.getElementById('confidencePct').style.color = isMal ? 'var(--accent-red)' : 'var(--accent-green)';
                document.getElementById('confidenceFill').style.width = conf + '%';
                document.getElementById('confidenceFill').style.background = isMal ? 'var(--accent-red)' : 'var(--accent-green)';
            }

            // File Hashes
            if (result.md5 && result.md5 !== 'N/A') {
                document.getElementById('hashWrap').style.display = 'block';
                document.getElementById('hashMd5').textContent = result.md5;
                document.getElementById('hashSha256').textContent = result.sha256;
            }

            if (result.vt_data) {
                const vd = result.vt_data;
                document.getElementById('vtDetailBox').style.display = 'block';
                document.getElementById('vtEnginesDetected').textContent = vd.malicious || 0;
                document.getElementById('vtEnginesTotal').textContent = vd.total || 0;
                document.getElementById('vtConfidence').textContent = (vd.confidence || 0) + '%';
                document.getElementById('vtCached').textContent = vd.cached ? 'Cached Report' : 'Fresh Scan';
                const detList = document.getElementById('vtDetectionsList');
                if (vd.detections && vd.detections.length > 0) {
                    detList.textContent = 'Detected by: ' + vd.detections.join(', ');
                } else {
                    detList.textContent = '';
                }
            } else {
                document.getElementById('vtDetailBox').style.display = 'none';
            }

            loadHistory();
            loadStats();
            
            // Load SHAP explanation
            if (result.is_pe) {
                loadShapExplanation(result.filepath, result.prediction);
            } else {
                document.getElementById('shapSection').style.display = 'none';
            }

        } catch (err) {
            stopTimer();
            document.getElementById('loading').style.display = 'none';
            document.getElementById('scanBtn').disabled = false;
            document.getElementById('errorMsg').textContent = '[ ERROR ] ' + err.message;
            document.getElementById('errorMsg').style.display = 'block';
        }
    }

    // File actions
    async function fileAction(action) {
        const actionResult = document.getElementById('actionResult');
        actionResult.style.display = 'block';
        actionResult.className = 'action-result';
        actionResult.textContent = '[ PROCESSING... ]';

        if (action === 'keep') {
            actionResult.className = 'action-result action-warning';
            actionResult.textContent = '[ WARNING ] THREAT RETAINED ON SYSTEM - SYSTEM INTEGRITY AT RISK.';
            return;
        }

        try {
            const response = await fetch('/file-action', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ action: action, filepath: maliciousFilePath })
            });
            const result = await response.json();

            if (result.success) {
                actionResult.className = 'action-result action-success';
                actionResult.textContent = action === 'delete'
                    ? '[ SUCCESS ] THREAT TERMINATED -- SYSTEM SECURE'
                    : '[ SUCCESS ] THREAT QUARANTINED -- ' + result.quarantine_path;
                document.getElementById('actionSection').querySelector('.action-buttons').style.display = 'none';
                maliciousFilePath = '';
            } else {
                actionResult.className = 'action-result action-error';
                actionResult.textContent = '[ FAILED ] ' + result.error;
            }
        } catch (err) {
            actionResult.className = 'action-result action-error';
            actionResult.textContent = '[ ERROR ] ' + err.message;
        }
    }

    // History
    async function loadHistory() {
        try {
            const response = await fetch('/history');
            const history  = await response.json();
            displayHistory(history);
        } catch (err) {
            console.log('History load error:', err);
        }
    }

    function displayHistory(history) {
        const tbody   = document.getElementById('historyBody');
        const summary = document.getElementById('historySummary');

        if (history.length === 0) {
            tbody.innerHTML = '<tr><td colspan="5" class="empty-history">[ NO SCAN RECORDS FOUND ]</td></tr>';
            summary.style.display = 'none';
            return;
        }

        tbody.innerHTML = history.map(entry => `
            <tr>
                <td style="color:var(--text-primary); font-family:'Share Tech Mono',monospace; font-size:12px; max-width:180px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="${entry.filename}">${entry.filename}</td>
                <td>${entry.prediction === 'MALICIOUS'
                    ? '<span class="tag-danger">MALICIOUS</span>'
                    : '<span class="tag-safe">CLEAN</span>'}</td>
                <td style="color:var(--accent-blue); font-family:'Share Tech Mono',monospace; font-size:12px;">${entry.scan_time}</td>
                <td style="color:var(--text-dim); font-family:'Share Tech Mono',monospace; font-size:12px;">${entry.file_size}</td>
                <td style="color:var(--text-dim); font-family:'Share Tech Mono',monospace; font-size:11px; white-space:nowrap;">${entry.timestamp}</td>
            </tr>
        `).join('');

        const total = history.length;
        const threats = history.filter(e => e.prediction === 'MALICIOUS').length;
        document.getElementById('sumTotal').textContent = total;
        document.getElementById('sumSafe').textContent = total - threats;
        document.getElementById('sumThreats').textContent = threats;
        summary.style.display = 'flex';
    }

    async function clearHistory() {
        if (!confirm('Clear all scan records?')) return;
        try {
            await fetch('/clear-history', { method: 'POST' });
            displayHistory([]);
            loadStats();
        } catch (err) {
            alert('Error: ' + err);
        }
    }

    async function loadStats() {
        try {
            const response = await fetch('/stats');
            const stats = await response.json();

            const elGrid = document.getElementById('statsGrid');
            const elChartRow = document.getElementById('statsChartRow');
            const elMethodRow = document.getElementById('statsMethodRow');
            const elEmpty = document.getElementById('statsEmpty');

            if (stats.error || stats.total === 0) {
                elGrid.style.display = 'none';
                elChartRow.style.display = 'none';
                elMethodRow.style.display = 'none';
                elEmpty.style.display = 'block';
                return;
            }

            elGrid.style.display = 'grid';
            elChartRow.style.display = 'grid';
            elMethodRow.style.display = 'block';
            elEmpty.style.display = 'none';

            // Timeline chart
            const timeline = stats.timeline || [];
            const tlCanvas = document.getElementById('timelineChart');
            const tlCont   = document.getElementById('timelineContainer');

            if (timeline.length > 0) {
                tlCont.style.display = 'block';
                if (timelineChart) { timelineChart.destroy(); timelineChart = null; }
                tlCanvas.width = tlCanvas.width;

                const tlLabels = timeline.map(t => t.timestamp.substring(11, 16));
                const tlMal    = timeline.map(t => t.prediction === 'MALICIOUS' ? 1 : 0);
                const tlClean  = timeline.map(t => t.prediction === 'BENIGN'    ? 1 : 0);

                timelineChart = new Chart(tlCanvas.getContext('2d'), {
                    type: 'line',
                    data: {
                        labels: tlLabels,
                        datasets: [
                            {
                                label: 'Threats',
                                data: tlMal,
                                borderColor: 'rgba(255,34,68,0.8)',
                                backgroundColor: 'rgba(255,34,68,0.08)',
                                fill: true,
                                tension: 0.4,
                                pointRadius: 4,
                                pointBackgroundColor: 'rgba(255,34,68,1)',
                            },
                            {
                                label: 'Clean',
                                data: tlClean,
                                borderColor: 'rgba(0,255,136,0.8)',
                                backgroundColor: 'rgba(0,255,136,0.08)',
                                fill: true,
                                tension: 0.4,
                                pointRadius: 4,
                                pointBackgroundColor: 'rgba(0,255,136,1)',
                            }
                        ]
                    },
                    options: {
                        responsive: true,
                        plugins: {
                            legend: {
                                labels: { color: '#c8d8e8', font: { family: 'Share Tech Mono', size: 10 } }
                            }
                        },
                        scales: {
                            x: {
                                ticks: { color: '#4a6070', font: { family: 'Share Tech Mono', size: 10 } },
                                grid:  { color: 'rgba(255,255,255,0.04)' }
                            },
                            y: {
                                ticks: { color: '#4a6070', stepSize: 1 },
                                grid:  { color: 'rgba(255,255,255,0.04)' },
                                min: 0
                            }
                        }
                    }
                });
            }

            // Populate stat numbers
            document.getElementById('statsTotalScans').textContent = stats.total;
            document.getElementById('statsClean').textContent = stats.benign;
            document.getElementById('statsThreats').textContent = stats.malicious;
            document.getElementById('statsAvgTime').textContent = stats.avg_scan_time + 'ms';
            document.getElementById('statsOnnx').textContent = stats.onnx_scans;
            document.getElementById('statsVT').textContent = stats.vt_scans;
            document.getElementById('statsLastScan').textContent = stats.last_scan;

            const pieCanvas = document.getElementById('threatPieChart');
            const barCanvas = document.getElementById('methodBarChart');

            if (threatChart) { threatChart.destroy(); threatChart = null; }
            pieCanvas.width = pieCanvas.width; // reset canvas

            if (methodChart) { methodChart.destroy(); methodChart = null; }
            barCanvas.width = barCanvas.width; // reset canvas

            threatChart = new Chart(pieCanvas.getContext('2d'), {
                type: 'doughnut',
                data: {
                    labels: ['Clean', 'Malicious'],
                    datasets: [{
                        data: [stats.benign, stats.malicious],
                        backgroundColor: ['rgba(0,255,136,0.7)', 'rgba(255,34,68,0.7)'],
                        borderColor:     ['rgba(0,255,136,1)',   'rgba(255,34,68,1)'],
                        borderWidth: 1
                    }]
                },
                options: {
                    responsive: true,
                    plugins: {
                        legend: { labels: { color: '#c8d8e8', font: { family: 'Share Tech Mono', size: 11 } } } },
                    cutout: '65%'
                }
            });

            methodChart = new Chart(barCanvas.getContext('2d'), {
                type: 'bar',
                data: {
                    labels: ['ONNX Model (PE)', 'VirusTotal (Non-PE)', 'Fallback'],
                    datasets: [{
                        data: [stats.onnx_scans, stats.vt_scans, stats.fallback_scans],
                        backgroundColor: ['rgba(0,170,255,0.7)', 'rgba(0,255,136,0.7)', 'rgba(255,204,0,0.7)'],
                        borderColor: ['rgba(0,170,255,1)',   'rgba(0,255,136,1)',   'rgba(255,204,0,1)'],
                        borderWidth: 1
                    }]
                },
                options: {
                    responsive: true,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: { ticks: { color: '#c8d8e8', font: { family: 'Share Tech Mono', size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
                        y: { ticks: { color: '#c8d8e8', font: { family: 'Share Tech Mono', size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } }
                    }
                }
            });

        } catch (err) {
            console.log('Stats load error:', err);
        }
    }

    async function exportCSV() {
        try {
            const resp    = await fetch('/history');
            const history = await resp.json();
            if (history.length === 0) { alert('No scan records to export.'); return; }

            const headers = ['Filename', 'Prediction', 'Confidence', 'Scan Time', 'File Size', 'Method', 'MD5', 'SHA256', 'Timestamp'];
            const rows    = history.map(e => [
                '"' + (e.filename   || '') + '"',
                e.prediction  || '',
                e.confidence  ? e.confidence + '%' : '--',
                e.scan_time   || '',
                e.file_size   || '',
                '"' + (e.method || '') + '"',
                e.md5    || '--',
                e.sha256 || '--',
                e.timestamp   || ''
            ].join(','));

            const csv  = [headers.join(','), ...rows].join('\n');
            const blob = new Blob([csv], { type: 'text/csv' });
            const url  = URL.createObjectURL(blob);
            const a    = document.createElement('a');
            a.href     = url;
            a.download = 'RAXEN_Scan_Results_' + new Date().toISOString().slice(0, 10) + '.csv';
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
        } catch(e) { alert('Export error: ' + e); }
    }

    async function generateReport() {
        try {
            const btn = document.querySelector('[onclick="generateReport()"]');
            btn.textContent = 'GENERATING...';
            btn.disabled    = true;

            const response = await fetch('/generate-report', { method: 'POST' });

            if (response.ok) {
                const blob = await response.blob();
                const url  = window.URL.createObjectURL(blob);
                const a    = document.createElement('a');
                a.href     = url;
                a.download = `RAXEN_Threat_Report_${new Date().toISOString().slice(0,10)}.pdf`;
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                window.URL.revokeObjectURL(url);
            } else {
                const error = await response.json();
                alert('Error: ' + error.error);
            }
            btn.textContent = 'GENERATE REPORT';
            btn.disabled = false;
        } catch (err) {
            alert('Error generating report: ' + err);
            const btn = document.querySelector('[onclick="generateReport()"]');
            btn.textContent = 'GENERATE REPORT';
            btn.disabled = false;
        }
    }

    
    async function startMonitor() {
        try {
            const response = await fetch('/monitor/start', { method: 'POST' });
            const result = await response.json();
            if (result.success) {
                document.getElementById('startMonitorBtn').style.display = 'none';
                document.getElementById('stopMonitorBtn').style.display = 'block';
                document.getElementById('monitorCard').style.display = 'block';
                monitorInterval = setInterval(updateMonitorStatus, 2000);
                updateMonitorStatus();
            } else {
                alert('Monitor start failed: ' + (result.error || 'Unknown error'));
            }
        } catch (err) { alert('Error starting monitor: ' + err); }
    }

    async function stopMonitor() {
        try {
            const response = await fetch('/monitor/stop', { method: 'POST' });
            const result = await response.json();
            if (result.success) {
                document.getElementById('startMonitorBtn').style.display = 'block';
                document.getElementById('stopMonitorBtn').style.display  = 'none';
                clearInterval(monitorInterval);
                monitorInterval = null;
            }
        } catch (err) { alert('Error stopping monitor: ' + err); }
    }

    async function updateMonitorStatus() {
        try {
            const response = await fetch('/monitor/status');
            const status = await response.json();

            if (status.error) return;

            const riskBar = document.getElementById('riskBar');
            riskBar.style.width = status.risk_score + '%';

            const colorMap = {
                'CRITICAL': 'var(--accent-red)',
                'HIGH': '#ff6600',
                'MEDIUM': 'var(--accent-yellow)',
                'SAFE': 'var(--accent-green)'
            };
            const color = colorMap[status.threat_level] || 'var(--accent-green)';
            riskBar.style.background = color;
            document.getElementById('threatLevel').style.color = color;
            document.getElementById('threatLevel').textContent = status.threat_level;
            document.getElementById('riskScore').textContent = status.risk_score + '%';

            const s = status.stats || {};
            document.getElementById('statTotalEvents').textContent  = s.total_file_events || 0;
            document.getElementById('statRecentEvents').textContent = s.recent_file_events || 0;
            document.getElementById('statEncrypted').textContent = s.encrypted_files || 0;
            document.getElementById('statRenamed').textContent = s.renamed_files || 0;
            document.getElementById('statDeleted').textContent = s.deleted_files || 0;
            document.getElementById('statSuspProc').textContent = s.suspicious_processes || 0;

            const alertsList = document.getElementById('alertsList');
            const alerts = status.alerts || [];
            if (alerts.length === 0) {
                alertsList.innerHTML = '<div style="font-family:Share Tech Mono,monospace; font-size:11px; color:var(--text-dim); text-align:center; padding:16px;">[ NO ALERTS -- SYSTEM CLEAN ]</div>';
            } else {
                alertsList.innerHTML = [...alerts].reverse().map(alert => {
                    const c = alert.severity === 'CRITICAL' ? 'var(--accent-red)'
                            : alert.severity === 'HIGH'     ? '#ff6600'
                            : 'var(--accent-yellow)';
                    return `
                        <div style="padding:8px 12px; margin-bottom:6px; border-radius:4px;
                            border-left:3px solid ${c}; background:rgba(255,255,255,0.02);">
                            <div style="display:flex; justify-content:space-between; margin-bottom:4px; flex-wrap:wrap; gap:4px;">
                                <span style="font-family:'Share Tech Mono',monospace; font-size:10px; color:${c};">${alert.severity}</span>
                                <span style="font-family:'Share Tech Mono',monospace; font-size:10px; color:var(--text-dim);">${alert.timestamp}</span>
                            </div>
                            <div style="font-family:'Rajdhani',sans-serif; font-size:13px; color:var(--text-primary);">${alert.message}</div>
                        </div>`;
                }).join('');
            }

            const paths = status.monitored_paths || [];
            document.getElementById('monitoredPaths').innerHTML = paths.map(p => `<div>> ${p}</div>`).join('');

        } catch (err) { console.log('Monitor status error:', err); }
    }

    // SHAP Explainability
    let currentFilepath  = '';
    let currentPrediction = '';
    let shapBarChartObj = null;

    async function loadShapExplanation(filepath, prediction) {
        currentFilepath   = filepath;
        currentPrediction = prediction;

        document.getElementById('shapSection').style.display  = 'block';
        document.getElementById('shapTitle').textContent      =
            prediction === 'MALICIOUS'
                ? '>> XAI -- WHY WAS THIS FILE FLAGGED AS MALICIOUS?'
                : '>> XAI -- WHY WAS THIS FILE CONSIDERED SAFE?';
        document.getElementById('shapLoading').style.display  = 'block';
        document.getElementById('shapContent').style.display  = 'none';

        try {
            const response = await fetch('/explain', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ filepath, prediction })
            });
            const data = await response.json();

            if (data.error) {
                document.getElementById('shapLoading').textContent = '[ EXPLANATION UNAVAILABLE ]';
                return;
            }

            document.getElementById('shapLoading').style.display = 'none';
            document.getElementById('shapContent').style.display = 'block';

            // Build Chart.js horizontal bar chart
            const features = data.top_features;
            const labels   = features.map((f, i) => (i + 1) + '. ' + f.friendly_name.substring(0, 40));
            const vals     = features.map(f => f.shap_value);
            const bgColors = vals.map(v => v > 0 ? 'rgba(255,34,68,0.7)' : 'rgba(0,255,136,0.7)');
            const bdColors = vals.map(v => v > 0 ? 'rgba(255,34,68,1)'   : 'rgba(0,255,136,1)');

            if (shapBarChartObj) { shapBarChartObj.destroy(); shapBarChartObj = null; }

            shapBarChartObj = new Chart(
                document.getElementById('shapBarChart').getContext('2d'), {
                type: 'bar',
                data: {
                    labels,
                    datasets: [{
                        label: 'SHAP Value',
                        data: vals,
                        backgroundColor: bgColors,
                        borderColor:     bdColors,
                        borderWidth: 1,
                        borderRadius: 3,
                    }]
                },
                options: {
                    indexAxis: 'y',
                    responsive: true,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            callbacks: {
                                label: ctx => {
                                    const f = features[ctx.dataIndex];
                                    return [
                                        'SHAP: ' + f.shap_value.toFixed(4),
                                        f.direction === 'increases_risk' ? 'Increases Risk' : 'Decreases Risk'
                                    ];
                                }
                            }
                        }
                    },
                    scales: {
                        x: {
                            ticks: { color: '#4a6070', font: { family: 'Share Tech Mono', size: 10 } },
                            grid:  { color: 'rgba(255,255,255,0.05)' },
                            title: { display: true, text: 'SHAP Value', color: '#4a6070', font: { size: 10 } }
                        },
                        y: {
                            ticks: { color: '#c8d8e8', font: { family: 'Share Tech Mono', size: 10 } },
                            grid:  { color: 'rgba(255,255,255,0.04)' }
                        }
                    }
                }
            });

            document.getElementById('shapPositive').textContent = '+' + data.total_positive.toFixed(3);
            document.getElementById('shapNegative').textContent = data.total_negative.toFixed(3);

        } catch (err) {
            document.getElementById('shapLoading').textContent =
                '[ EXPLANATION ERROR: ' + err.message + ' ]';
        }
    }
</script>
</body>
</html>
'''

# Routes

@app.route('/perf', methods=['GET'])
def perf():
    try:
        cpu = psutil.cpu_percent(interval=0.1)
        mem = psutil.virtual_memory().percent
        return jsonify({'cpu': round(cpu, 1), 'memory': round(mem, 1)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/')
def home():
    return render_template_string(HTML)

@app.route('/scan', methods=['POST'])
def scan():
    print("\nNew scan request")

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    print(f"Scanning: {file.filename}")

    temp_path = os.path.join(UPLOAD_DIR, f'temp_{file.filename}')
    file.save(temp_path)
    
    file_size_bytes = os.path.getsize(temp_path)
    file_size_kb = round(file_size_bytes / 1024, 1)
    print(f"File saved: {temp_path} ({file_size_kb} KB)")

    md5_hash, sha256_hash = get_file_hashes(temp_path)

    try:
        start_time = time.time()

        is_pe_file = False
        try:
            with open(temp_path, 'rb') as f:
                is_pe_file = f.read(2) == b'MZ'
        except Exception:
            is_pe_file = False

        print(f"Is PE file: {is_pe_file}")
        confidence = None

        if is_pe_file:
            print("Using ONNX model for PE file")
            features = extract_features_from_file(temp_path)

            if features is None:
                os.remove(temp_path)
                return jsonify({'error': 'Could not process file'}), 400

            features_reduced = features[top_50_indices].reshape(1, -1)
            features_scaled = scaler_r.transform(features_reduced).astype(np.float32)
            prediction = sess.run(None, {input_name: features_scaled})
            label = int(prediction[0][0])

            confidence = get_confidence_score(features_scaled)

            if label == 1:
                try:
                    binary = lief.parse(temp_path)
                    is_signed = binary.has_signature if binary else False
                except:
                    is_signed = False

                file_size_mb = file_size_bytes / (1024 * 1024)
                is_large_installer = file_size_mb > 2.0

                try:
                    binary = lief.parse(temp_path)
                    import_count = len(binary.imports) if binary and binary.has_imports else 0
                    has_valid_imports = import_count > 3
                except:
                    has_valid_imports = False

                if is_signed:
                    print("File is digitally signed - Overriding to BENIGN")
                    label = 0
                    confidence = None
                elif is_large_installer and has_valid_imports:
                    print(f"Large installer detected - Overriding to BENIGN")
                    label = 0
                    confidence = None
                else:
                    print("Suspicious PE file - Keeping MALICIOUS")

            scan_time = round((time.time() - start_time) * 1000, 2)
            prediction_label = 'MALICIOUS' if label == 1 else 'BENIGN'
            scan_method = 'ONNX Model (PE Analysis)'
            vt_data = None

        else:
            # Non-PE file - Use VirusTotal API
            print("Non-PE file - Using VirusTotal API!")
            vt_result = scan_file_virustotal(temp_path)
            history_entry = {
            'filename':   file.filename,
            'prediction': prediction_label,
            'scan_time':  f'{scan_time} ms',
            'file_size':  f'{file_size_kb} KB',
            'method':     scan_method,
            'timestamp':  datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
            scan_time = round((time.time() - start_time) * 1000, 2)
            
            if vt_result:
                prediction_label = vt_result['prediction']
                scan_method = f"VirusTotal ({vt_result['malicious']}/{vt_result['total']} engines)"
                vt_data = vt_result
                confidence = vt_result.get('confidence')
                print(f"VT result: {prediction_label} | {vt_result['malicious']}/{vt_result['total']} engines")
            else:
                print("VT failed - Using ONNX as fallback")
                features = extract_features_from_file(temp_path)
                if features is None:
                    os.remove(temp_path)
                    return jsonify({'error': 'Could not process file'}), 400
                features_reduced = features[top_50_indices].reshape(1, -1)
                features_scaled = scaler_r.transform(features_reduced).astype(np.float32)
                prediction = sess.run(None, {input_name: features_scaled})
                label = int(prediction[0][0])
                prediction_label = 'MALICIOUS' if label == 1 else 'BENIGN'
                scan_method = 'ONNX Model (VT unavailable)'
                vt_data = None
                confidence = get_confidence_score(features_scaled)

        history_entry = {
            'filename':   file.filename,
            'prediction': prediction_label,
            'confidence': confidence,
            'scan_time':  f'{scan_time} ms',
            'file_size':  f'{file_size_kb} KB',
            'method':     scan_method,
            'timestamp':  datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'md5':        md5_hash,
            'sha256':     sha256_hash,
        }
        save_history(history_entry)

        # Send desktop notification
        if prediction_label == 'MALICIOUS':
            vt_engines = vt_data.get('malicious') if vt_data else None
            notify_threat_detected(file.filename, scan_method, vt_engines)
        else:
            notify_scan_complete(file.filename, prediction_label)

        result = {
            'prediction': prediction_label,
            'confidence': confidence,
            'scan_time': f'{scan_time} ms',
            'file_size': f'{file_size_kb} KB',
            'filepath': temp_path,
            'method': scan_method,
            'is_pe': is_pe_file,
            'vt_data': vt_data,
            'md5': md5_hash,
            'sha256': sha256_hash,
        }
        print(f"Result: {result}")
        return jsonify(result)

    except Exception as e:
        print(f"Scan error: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({'error': str(e)}), 500


@app.route('/file-action', methods=['POST'])
def file_action():
    try:
        data = request.get_json()
        action = data.get('action')
        filepath = data.get('filepath')

        print(f"\nFile action: {action} - {filepath}")

        if not filepath:
            return jsonify({'error': 'No filepath provided'}), 400
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404

        if action == 'delete':
            os.remove(filepath)
            print(f"File deleted: {filepath}")
            return jsonify({'success': True})

        elif action == 'quarantine':
            filename = os.path.basename(filepath)
            quarantine_path = os.path.join(QUARANTINE_DIR, filename)
            shutil.move(filepath, quarantine_path)
            print(f"File quarantined: {quarantine_path}")
            return jsonify({'success': True, 'quarantine_path': quarantine_path})

        else:
            return jsonify({'error': 'Invalid action'}), 400

    except PermissionError:
        return jsonify({'error': 'Permission denied - Run as administrator'}), 403
    except Exception as e:
        print(f"File action error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/history', methods=['GET'])
def get_history():
    return jsonify(load_history())


@app.route('/clear-history', methods=['POST'])
def clear_history():
    try:
        with open(HISTORY_FILE, 'w') as f:
            json.dump([], f)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/stats', methods=['GET'])
def get_stats():
    try:
        history = load_history()
        total = len(history)
        malicious = len([h for h in history if h.get('prediction') == 'MALICIOUS'])
        benign = total - malicious
        onnx_scans = len([h for h in history if 'ONNX Model' in h.get('method', '')])
        vt_scans = len([h for h in history if 'VirusTotal' in h.get('method', '')])
        fallback_scans = total - onnx_scans - vt_scans

        scan_times = []
        for h in history:
            try:
                scan_times.append(float(h.get('scan_time', '0').replace(' ms', '')))
            except:
                pass
        avg_scan_time = round(sum(scan_times) / len(scan_times), 2) if scan_times else 0
        last_scan = history[0].get('timestamp', 'N/A') if history else 'N/A'

        timeline = [
            {
                'filename':   h.get('filename', ''),
                'prediction': h.get('prediction', ''),
                'timestamp':  h.get('timestamp', '')
            }
            for h in history[:20]
        ]

        return jsonify({
            'total':          total,
            'malicious':      malicious,
            'benign':         benign,
            'onnx_scans':     onnx_scans,
            'vt_scans':       vt_scans,
            'fallback_scans': fallback_scans,
            'avg_scan_time':  avg_scan_time,
            'last_scan':      last_scan,
            'timeline':       timeline
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/explain', methods=['POST'])
def explain():
    try:
        data = request.get_json()
        filepath = data.get('filepath')
        prediction = data.get('prediction')

        if not filepath or not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404

        features = extract_features_from_file(filepath)
        if features is None:
            return jsonify({'error': 'Could not extract features'}), 400

        features_reduced = features[top_50_indices].reshape(1, -1)
        features_scaled = scaler_r.transform(features_reduced).astype(np.float32)
        explanation = explain_prediction(features_scaled, prediction)

        if explanation is None:
            return jsonify({'error': 'Could not generate explanation'}), 500

        return jsonify(explanation)

    except Exception as e:
        print(f"Explain error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/generate-report', methods=['POST'])
def generate_report():
    try:
        history = load_history()
        if not history:
            return jsonify({'error': 'No scan data available'}), 400

        total = len(history)
        malicious = len([h for h in history if h.get('prediction') == 'MALICIOUS'])
        benign = total - malicious
        onnx_scans = len([h for h in history if 'ONNX Model' in h.get('method', '')])
        vt_scans = len([h for h in history if 'VirusTotal' in h.get('method', '')])

        scan_times = []
        for h in history:
            try:
                scan_times.append(float(h.get('scan_time', '0').replace(' ms', '')))
            except:
                pass
        avg_time = round(sum(scan_times) / len(scan_times), 2) if scan_times else 0

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4,
                    rightMargin=2*cm, leftMargin=2*cm,
                    topMargin=2*cm, bottomMargin=2*cm)

        def add_metadata(canvas, doc):
            canvas.setTitle("RAXEN Threat Intelligence Report")
            canvas.setAuthor("RAXEN")
            canvas.setSubject("Malware Scan Report")

        elements = []
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle('T', parent=styles['Title'],
            fontSize=22, textColor=colors.HexColor('#00aaff'),
            spaceAfter=6, alignment=TA_CENTER, fontName='Helvetica-Bold')
        subtitle_style = ParagraphStyle('S', parent=styles['Normal'],
            fontSize=10, textColor=colors.HexColor('#888888'),
            spaceAfter=4, alignment=TA_CENTER)
        section_style = ParagraphStyle('SC', parent=styles['Normal'],
            fontSize=12, textColor=colors.HexColor('#00aaff'),
            spaceBefore=16, spaceAfter=8, fontName='Helvetica-Bold')
        normal_style = ParagraphStyle('N', parent=styles['Normal'],
            fontSize=8, textColor=colors.HexColor('#333333'), spaceAfter=4)

        elements.append(Paragraph('RAXEN', title_style))
        elements.append(Paragraph('Ransomware AI eXecution Engine & Neutralizer', subtitle_style))
        elements.append(Paragraph('Threat Intelligence Report', subtitle_style))
        elements.append(Paragraph(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', subtitle_style))
        elements.append(Spacer(1, 0.3*inch))
        elements.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#00aaff')))
        elements.append(Spacer(1, 0.2*inch))

        elements.append(Paragraph('1. EXECUTIVE SUMMARY', section_style))
        threat_rate = round((malicious / total * 100), 1) if total > 0 else 0
        summary_data = [
            ['Metric', 'Value', 'Status'],
            ['Total Files Scanned', str(total), 'Complete'],
            ['Clean Files', str(benign), 'Safe'],
            ['Threats Detected', str(malicious), 'Alert' if malicious > 0 else 'Clear'],
            ['Threat Detection Rate', f'{threat_rate}%', 'High Risk' if threat_rate > 20 else 'Low Risk'],
            ['Average Scan Time', f'{avg_time} ms', 'Optimal'],
            ['ONNX Model Scans (PE)', str(onnx_scans), 'Local Model'],
            ['VirusTotal Scans (Non-PE)', str(vt_scans), '70+ Engines'],
        ]
        summary_table = Table(summary_data, colWidths=[6*cm, 4*cm, 4*cm])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#00aaff')),
            ('TEXTCOLOR',     (0,0), (-1,0),  colors.white),
            ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
            ('FONTSIZE',      (0,0), (-1,0),  9),
            ('ALIGN',         (0,0), (-1,0),  'CENTER'),
            ('FONTSIZE',      (0,1), (-1,-1), 9),
            ('FONTNAME',      (0,1), (0,-1),  'Helvetica-Bold'),
            ('ROWBACKGROUNDS',(0,1), (-1,-1), [colors.HexColor('#f8f9fa'), colors.white]),
            ('ALIGN',         (1,1), (-1,-1), 'CENTER'),
            ('TEXTCOLOR',     (2,3), (2,3),   colors.HexColor('#ff2244') if malicious > 0 else colors.HexColor('#00cc66')),
            ('FONTNAME',      (2,3), (2,3),   'Helvetica-Bold'),
            ('GRID',          (0,0), (-1,-1), 0.5, colors.HexColor('#dddddd')),
            ('TOPPADDING',    (0,0), (-1,-1), 6),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ('LEFTPADDING',   (0,0), (-1,-1), 8),
        ]))
        elements.append(summary_table)
        elements.append(Spacer(1, 0.2*inch))

        elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#cccccc')))
        elements.append(Paragraph('2. THREAT ANALYSIS', section_style))

        threat_files = [h for h in history if h.get('prediction') == 'MALICIOUS']
        if malicious > 0:
            if malicious == 1:
                elements.append(Paragraph(
                    'Critical: 1 malicious file detected. Immediate action recommended.',
                    ParagraphStyle('Alert', parent=normal_style,
                        textColor=colors.HexColor('#ff2244'), fontName='Helvetica-Bold', fontSize=10)
                ))
            else:
                elements.append(Paragraph(
                f'Critical: {malicious} malicious files detected. Immediate action recommended.',
                ParagraphStyle('Alert', parent=normal_style,
                    textColor=colors.HexColor('#ff2244'), fontName='Helvetica-Bold', fontSize=10)
                ))
            elements.append(Spacer(1, 0.1*inch))
            threat_data = [['Sr.', 'File Name', 'Scan Method', 'File Size', 'Detected At']]
            for i, h in enumerate(threat_files[:20], 1):
                threat_data.append([str(i), h.get('filename','N/A')[:35],
                    h.get('method','N/A')[:20], h.get('file_size','N/A'), h.get('timestamp','N/A')])
            threat_table = Table(threat_data, colWidths=[1*cm, 5.5*cm, 4*cm, 2.5*cm, 4*cm])
            threat_table.setStyle(TableStyle([
                ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#ff2244')),
                ('TEXTCOLOR',     (0,0), (-1,0),  colors.white),
                ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
                ('FONTSIZE',      (0,0), (-1,-1), 8),
                ('ROWBACKGROUNDS',(0,1), (-1,-1), [colors.HexColor('#fff5f5'), colors.white]),
                ('GRID',          (0,0), (-1,-1), 0.5, colors.HexColor('#dddddd')),
                ('TOPPADDING',    (0,0), (-1,-1), 5),
                ('BOTTOMPADDING', (0,0), (-1,-1), 5),
                ('LEFTPADDING',   (0,0), (-1,-1), 6),
            ]))
            elements.append(threat_table)
        else:
            elements.append(Paragraph('No threats detected. System appears clean.',
                ParagraphStyle('SF', parent=normal_style,
                    textColor=colors.HexColor('#00cc66'), fontName='Helvetica-Bold', fontSize=10)))

        elements.append(Spacer(1, 0.2*inch))
        elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#cccccc')))
        elements.append(Paragraph('3. CLEAN FILES LOG', section_style))

        clean_files = [h for h in history if h.get('prediction') == 'BENIGN']
        if clean_files:
            clean_data = [['Sr.', 'File Name', 'Scan Method', 'File Size', 'Scanned At']]
            for i, h in enumerate(clean_files[:20], 1):
                clean_data.append([str(i), h.get('filename','N/A')[:35],
                    h.get('method','N/A')[:20], h.get('file_size','N/A'), h.get('timestamp','N/A')])
            clean_table = Table(clean_data, colWidths=[1*cm, 5.5*cm, 4*cm, 2.5*cm, 4*cm])
            clean_table.setStyle(TableStyle([
                ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#00aaff')),
                ('TEXTCOLOR',     (0,0), (-1,0),  colors.white),
                ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
                ('FONTSIZE',      (0,0), (-1,-1), 8),
                ('ROWBACKGROUNDS',(0,1), (-1,-1), [colors.HexColor('#f5fff9'), colors.white]),
                ('GRID',          (0,0), (-1,-1), 0.5, colors.HexColor('#dddddd')),
                ('TOPPADDING',    (0,0), (-1,-1), 5),
                ('BOTTOMPADDING', (0,0), (-1,-1), 5),
                ('LEFTPADDING',   (0,0), (-1,-1), 6),
            ]))
            elements.append(clean_table)
        else:
            elements.append(Paragraph('No clean files recorded.', normal_style))

        elements.append(Spacer(1, 0.2*inch))
        elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#cccccc')))
        elements.append(Paragraph('4. SYSTEM INFORMATION', section_style))
        sys_data = [
            ['Component', 'Details'],
            ['System Name', 'RAXEN - Ransomware AI eXecution Engine & Neutralizer'],
            ['PE Detection Engine','XGBoost ONNX Model'],
            ['Non-PE Detection Engine', 'VirusTotal API v3 (70+ Antivirus Engines)'],
            ['XAI Engine', 'SHAP (SHapley Additive exPlanations)'],
            ['Model Accuracy', '93.29%'],
            ['Features Used', '50 (Reduced from 522)'],
            ['Model Size', '649 KB'],
            ['Inference Speed', '0.04 ms per file'],
            ['Training Dataset', 'EMBER 2018 (166,051 samples)'],
            ['Behavioral Monitor', 'Active - Desktop, Documents, Downloads, Pictures'],
            ['Developer', 'Khatri Mann Jatinkumar | MSc AI & Cyber Security | CHRIST University'],
            ['Internship', 'PurpleSynapz, Bangalore'],
            ['Version', 'RAXEN v2.0'],
        ]
        sys_table = Table(sys_data, colWidths=[6*cm, 11*cm])
        sys_table.setStyle(TableStyle([
            ('BACKGROUND',    (0,0), (-1,0),  colors.HexColor('#333333')),
            ('TEXTCOLOR',     (0,0), (-1,0),  colors.white),
            ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
            ('FONTNAME',      (0,1), (0,-1),  'Helvetica-Bold'),
            ('FONTSIZE',      (0,0), (-1,-1), 8),
            ('ROWBACKGROUNDS',(0,1), (-1,-1), [colors.HexColor('#f8f9fa'), colors.white]),
            ('GRID',          (0,0), (-1,-1), 0.5, colors.HexColor('#dddddd')),
            ('TOPPADDING',    (0,0), (-1,-1), 6),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ('LEFTPADDING',   (0,0), (-1,-1), 8),
        ]))
        elements.append(sys_table)
        elements.append(Spacer(1, 0.3*inch))
        elements.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#00aaff')))    
        elements.append(Spacer(1, 0.1*inch))
        elements.append(Paragraph(
            'CONFIDENTIAL - Generated by RAXEN Threat Detection System | Khatri Mann Jatinkumar | PurpleSynapz 2026',
            ParagraphStyle('F', parent=normal_style,
                alignment=TA_CENTER, textColor=colors.HexColor('#aaaaaa'), fontSize=8)
        ))

        doc.build(elements, onFirstPage=add_metadata, onLaterPages=add_metadata)
        buffer.seek(0)

        return send_file(buffer, mimetype='application/pdf', as_attachment=True,
            download_name=f'RAXEN_Threat_Report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf')


    except Exception as e:
        print(f"Report generation error: {e}")
        return jsonify({'error': str(e)}), 500


# Behavioural Monitor Routes
from behavioral_monitor import monitor

@app.route('/monitor/start', methods=['POST'])
def start_monitor():
    try:
        monitor.start()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/monitor/stop', methods=['POST'])
def stop_monitor():
    try:
        monitor.stop()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/monitor/status', methods=['GET'])
def monitor_status():
    try:
        return jsonify(monitor.get_status())
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("RAXEN - Ransomware Detection Dashboard v2.0")
    print("Open browser: http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)