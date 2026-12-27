# RAXEN - Ransomware AI eXecution Engine and Neutralizer
from flask import Flask, request, jsonify, send_file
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

MODELS_DIR     = os.path.join(BASE_DIR, 'models')
UPLOAD_DIR     = os.path.join(BASE_DIR, 'uploads')
QUARANTINE_DIR = os.path.join(BASE_DIR, 'quarantine')
HISTORY_FILE   = os.path.join(BASE_DIR, 'scan_history.json')
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(QUARANTINE_DIR, exist_ok=True)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print(f"Loading models from: {MODELS_DIR}")
scaler_r       = joblib.load(os.path.join(MODELS_DIR, 'scaler_reduced.pkl'))
top_50_indices = np.load(os.path.join(MODELS_DIR, 'top_50_indices.npy'))
sess           = rt.InferenceSession(os.path.join(MODELS_DIR, 'xgboost_final.onnx'))
input_name     = sess.get_inputs()[0].name
print("All models loaded successfully!")


def get_file_hashes(filepath):
    md5    = hashlib.md5()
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


def extract_features_from_file(filepath):
    try:
        with open(filepath, 'rb') as f:
            data = f.read()

        histogram = [0] * 256
        for byte in data:
            histogram[byte] += 1
        total     = len(data)
        histogram = [h / total if total > 0 else 0 for h in histogram]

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

        try:    binary    = lief.parse(filepath)
        except: binary    = None

        try:    vsize     = binary.virtual_size if binary else 0
        except: vsize     = 0
        try:    has_debug = 1 if binary and binary.has_debug else 0
        except: has_debug = 0
        try:    exports   = len(binary.exported_functions) if binary and binary.has_exports else 0
        except: exports   = 0
        try:
            imports = len(binary.imports) if binary and binary.has_imports else 0
        except:
            try:    imports = len(binary.imported_libraries) if binary else 0
            except: imports = 0
        try:    has_reloc = 1 if binary and binary.has_relocations else 0
        except: has_reloc = 0
        try:    has_res   = 1 if binary and binary.has_resources else 0
        except: has_res   = 0
        try:    has_sig   = 1 if binary and binary.has_signature else 0
        except: has_sig   = 0
        try:    has_tls   = 1 if binary and binary.has_tls else 0
        except: has_tls   = 0
        try:    symbols   = len(binary.symbols) if binary else 0
        except: symbols   = 0

        general  = [
            math.log1p(len(data)), math.log1p(vsize),
            has_debug, exports, imports,
            has_reloc, has_res, has_sig, has_tls, symbols
        ]
        features = np.array(histogram + byteentropy + general)
        print(f"Features extracted: {features.shape}")
        return features

    except Exception as e:
        print(f"Feature extraction error: {e}")
        return None


HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RAXEN | Ransomware Detection Platform</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
*, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }

:root {
  --bg:           #f4f6f9;
  --surface:      #ffffff;
  --surface-alt:  #f8f9fb;
  --line:         #e3e7ed;
  --line-strong:  #cfd6e0;
  --ink:          #1b2430;
  --ink-2:        #3d4957;
  --ink-3:        #66727f;
  --ink-4:        #8c97a3;
  --primary:      #264f8c;
  --primary-dark: #1c3d70;
  --primary-soft: #e9eff8;
  --ok:           #2f7d57;
  --ok-soft:      #e8f3ec;
  --ok-line:      #b9dcc8;
  --bad:          #b3372f;
  --bad-soft:     #fbeceb;
  --bad-line:     #efc4c0;
  --warn:         #a8691a;
  --warn-soft:    #fbf1e1;
  --warn-line:    #ecd2a4;
  --radius:       8px;
  --radius-sm:    6px;
  --shadow:       0 1px 2px rgba(16, 24, 40, 0.05);
  --sans:         'IBM Plex Sans', 'Segoe UI', Arial, sans-serif;
  --mono:         'IBM Plex Mono', Consolas, 'Courier New', monospace;
}

html { font-size: 14px; scroll-behavior: smooth; -webkit-font-smoothing: antialiased; }

body {
  font-family: var(--sans);
  background: var(--bg);
  color: var(--ink);
  min-height: 100vh;
  display: flex;
  flex-direction: column;
  line-height: 1.55;
}

.container { max-width: 1160px; margin: 0 auto; padding: 0 24px; width: 100%; }

/* ---------- TOP BAR ---------- */
.topbar {
  background: var(--surface);
  border-bottom: 1px solid var(--line);
  position: sticky;
  top: 0;
  z-index: 50;
}

.topbar-inner {
  display: flex;
  align-items: center;
  height: 64px;
  gap: 28px;
}

.brand { display: flex; align-items: center; gap: 12px; text-decoration: none; flex-shrink: 0; }
.brand-logo { width: 38px; height: 38px; display: block; }
.brand-text { display: flex; flex-direction: column; line-height: 1.15; }
.brand-name { font-size: 18px; font-weight: 600; letter-spacing: 0.14em; color: var(--ink); }
.brand-sub  { font-size: 10.5px; color: var(--ink-3); letter-spacing: 0.02em; margin-top: 2px; }

.nav { display: flex; gap: 2px; }
.nav a {
  font-size: 13px; font-weight: 500;
  color: var(--ink-2); text-decoration: none;
  padding: 8px 12px; border-radius: var(--radius-sm);
  transition: background 0.15s, color 0.15s;
}
.nav a:hover { background: var(--primary-soft); color: var(--primary); }

.topbar-right { margin-left: auto; display: flex; align-items: center; gap: 16px; }

.status {
  display: flex; align-items: center; gap: 7px;
  font-size: 12px; font-weight: 500; color: var(--ok);
  background: var(--ok-soft); border: 1px solid var(--ok-line);
  padding: 4px 11px; border-radius: 20px;
}
.status-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok); }

.clock { font-family: var(--mono); font-size: 12px; color: var(--ink-3); }

/* ---------- PAGE HEAD ---------- */
.page-head { padding: 34px 0 6px; }
.page-head h1 { font-size: 25px; font-weight: 600; letter-spacing: -0.01em; color: var(--ink); }
.page-head p  { font-size: 14px; color: var(--ink-3); margin-top: 6px; max-width: 760px; }

/* ---------- SECTIONS ---------- */
.section { margin-top: 30px; scroll-margin-top: 80px; }
.section-head { margin-bottom: 12px; }
.section-head h2 { font-size: 15px; font-weight: 600; color: var(--ink); }
.section-head p  { font-size: 12.5px; color: var(--ink-3); margin-top: 2px; }

.card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  overflow: hidden;
}

.card-head {
  display: flex; align-items: center; justify-content: space-between;
  gap: 12px; flex-wrap: wrap;
  padding: 14px 20px;
  border-bottom: 1px solid var(--line);
}
.card-title { font-size: 14px; font-weight: 600; color: var(--ink); }
.card-body  { padding: 20px; }
.card-foot  { padding: 11px 20px; border-top: 1px solid var(--line); background: var(--surface-alt); font-size: 12.5px; color: var(--ink-3); }

/* ---------- OVERVIEW ---------- */
.overview-grid { display: grid; grid-template-columns: 1.7fr 1fr; gap: 16px; }

.spec-grid { display: grid; grid-template-columns: repeat(4, 1fr); }
.spec-cell { padding: 20px; border-right: 1px solid var(--line); }
.spec-cell:last-child { border-right: none; }
.spec-label { font-size: 12px; color: var(--ink-3); margin-bottom: 6px; }
.spec-value { font-size: 27px; font-weight: 600; color: var(--ink); letter-spacing: -0.02em; line-height: 1.1; }
.spec-unit  { font-size: 12px; color: var(--ink-4); margin-top: 3px; }

.load-row { padding: 16px 20px; border-bottom: 1px solid var(--line); }
.load-row:last-child { border-bottom: none; }
.load-top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
.load-label { font-size: 12.5px; color: var(--ink-3); }
.load-val   { font-size: 17px; font-weight: 600; font-variant-numeric: tabular-nums; }
.bar-track  { height: 6px; background: #edf0f4; border-radius: 3px; overflow: hidden; }
.bar-fill   { height: 100%; border-radius: 3px; transition: width 0.6s ease; background: var(--primary); }

/* ---------- UPLOAD ---------- */
.drop-zone {
  border: 1.5px dashed var(--line-strong);
  border-radius: var(--radius);
  background: var(--surface-alt);
  padding: 38px 24px;
  text-align: center;
  cursor: pointer;
  transition: border-color 0.15s, background 0.15s;
  margin-bottom: 16px;
}
.drop-zone:hover, .drop-zone.drag-over { border-color: var(--primary); background: var(--primary-soft); }
.drop-icon { width: 34px; height: 34px; color: var(--primary); margin: 0 auto 10px; display: block; }
.drop-title { font-size: 14.5px; font-weight: 500; color: var(--ink); }
.drop-sub   { font-size: 12.5px; color: var(--ink-3); margin-top: 3px; }

.file-pill {
  display: none;
  margin-top: 14px;
  font-family: var(--mono); font-size: 12px;
  color: var(--primary-dark);
  background: var(--surface); border: 1px solid var(--line-strong);
  padding: 6px 12px; border-radius: var(--radius-sm);
  word-break: break-all;
}

input[type="file"] { display: none; }

.btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  font-family: inherit; font-size: 13px; font-weight: 500;
  padding: 8px 14px; border-radius: var(--radius-sm);
  border: 1px solid var(--line-strong);
  background: var(--surface); color: var(--ink-2);
  cursor: pointer; transition: background 0.15s, border-color 0.15s, color 0.15s;
  white-space: nowrap; line-height: 1.2;
}
.btn:hover { background: var(--surface-alt); border-color: var(--ink-4); color: var(--ink); }
.btn:disabled { opacity: 0.55; cursor: not-allowed; }

.btn-primary { background: var(--primary); border-color: var(--primary); color: #ffffff; }
.btn-primary:hover:not(:disabled) { background: var(--primary-dark); border-color: var(--primary-dark); color: #ffffff; }
.btn-primary:disabled { background: #9db1cf; border-color: #9db1cf; opacity: 1; }
.btn-block { width: 100%; padding: 12px; font-size: 14px; }

.btn-ok     { color: var(--ok);  border-color: var(--ok-line); }
.btn-ok:hover { background: var(--ok-soft); border-color: var(--ok); color: var(--ok); }
.btn-bad    { color: var(--bad); border-color: var(--bad-line); }
.btn-bad:hover { background: var(--bad-soft); border-color: var(--bad); color: var(--bad); }
.btn-quiet  { border-color: transparent; background: transparent; color: var(--ink-3); }
.btn-quiet:hover { background: var(--surface-alt); border-color: var(--line); }

.err-box {
  display: none; margin-top: 12px; padding: 10px 14px;
  background: var(--bad-soft); border: 1px solid var(--bad-line);
  border-radius: var(--radius-sm); color: var(--bad); font-size: 13px;
}

/* ---------- LOADING ---------- */
.loading { display: none; margin-top: 16px; text-align: center; padding: 44px 20px; }
.spinner {
  width: 34px; height: 34px; margin: 0 auto 14px;
  border: 3px solid #e1e6ee; border-top-color: var(--primary);
  border-radius: 50%; animation: spin 0.8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
.loading-title { font-size: 14.5px; font-weight: 500; }
.loading-sub   { font-size: 12.5px; color: var(--ink-3); margin-top: 2px; }
.loading-time  { font-family: var(--mono); font-size: 30px; font-weight: 500; color: var(--primary); margin-top: 12px; }

/* ---------- RESULT ---------- */
.result { display: none; margin-top: 16px; border-left: 4px solid var(--line-strong); }
.result.safe   { border-left-color: var(--ok); }
.result.danger { border-left-color: var(--bad); }

.result-hero { display: flex; gap: 16px; align-items: flex-start; padding: 20px; }
.result-icon {
  width: 44px; height: 44px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.result-icon svg { width: 22px; height: 22px; }
.result-icon.safe   { background: var(--ok-soft);  color: var(--ok);  }
.result-icon.danger { background: var(--bad-soft); color: var(--bad); }

.result-title { font-size: 18px; font-weight: 600; }
.result-title.safe   { color: var(--ok); }
.result-title.danger { color: var(--bad); }
.result-sub { font-size: 13px; color: var(--ink-3); margin-top: 3px; }

.conf { display: none; margin-top: 14px; }
.conf-row { display: flex; align-items: center; gap: 12px; }
.conf-label { font-size: 12px; color: var(--ink-3); white-space: nowrap; }
.conf-track { flex: 1; height: 7px; background: #edf0f4; border-radius: 4px; overflow: hidden; }
.conf-fill  { height: 100%; width: 0%; border-radius: 4px; transition: width 0.8s ease; }
.conf-pct   { font-size: 14px; font-weight: 600; min-width: 52px; text-align: right; font-variant-numeric: tabular-nums; }

.meta-grid { display: grid; grid-template-columns: repeat(4, 1fr); border-top: 1px solid var(--line); }
.meta-cell { padding: 14px 20px; border-right: 1px solid var(--line); }
.meta-cell:last-child { border-right: none; }
.meta-key { font-size: 11.5px; color: var(--ink-4); margin-bottom: 3px; }
.meta-val { font-size: 14px; font-weight: 500; color: var(--ink); word-break: break-word; }

.block { padding: 16px 20px; border-top: 1px solid var(--line); }
.block-title { font-size: 11.5px; font-weight: 600; color: var(--ink-3); letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 10px; }

.hash-row { display: flex; gap: 12px; align-items: flex-start; margin-bottom: 8px; }
.hash-row:last-child { margin-bottom: 0; }
.hash-tag { font-size: 11px; font-weight: 500; color: var(--primary-dark); background: var(--primary-soft); padding: 2px 8px; border-radius: 4px; min-width: 62px; text-align: center; flex-shrink: 0; }
.hash-val { font-family: var(--mono); font-size: 12px; color: var(--ink-2); word-break: break-all; }

.kv { display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid var(--line); font-size: 13px; color: var(--ink-3); }
.kv:last-of-type { border-bottom: none; }
.kv strong { color: var(--ink); font-weight: 500; }
.vt-list { font-family: var(--mono); font-size: 11.5px; color: var(--bad); margin-top: 8px; line-height: 1.7; }

.shap-note { font-size: 12.5px; color: var(--ink-3); margin-bottom: 12px; }
.shap-wait { text-align: center; padding: 22px; font-size: 13px; color: var(--ink-3); }
.chart-frame { position: relative; height: 340px; }
.contrib { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 16px; }
.contrib-box { padding: 12px 14px; border-radius: var(--radius-sm); border: 1px solid; }
.contrib-box.risk { background: var(--bad-soft); border-color: var(--bad-line); }
.contrib-box.safe { background: var(--ok-soft);  border-color: var(--ok-line); }
.contrib-key { font-size: 11.5px; color: var(--ink-3); }
.contrib-val { font-size: 19px; font-weight: 600; margin-top: 2px; }
.contrib-box.risk .contrib-val { color: var(--bad); }
.contrib-box.safe .contrib-val { color: var(--ok); }

.action { display: none; padding: 16px 20px; border-top: 1px solid var(--bad-line); background: var(--bad-soft); }
.action-title { font-size: 11.5px; font-weight: 600; color: var(--bad); letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 10px; }
.action-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.action-grid .btn { background: var(--surface); }
.action-msg { display: none; margin-top: 12px; padding: 10px 12px; border-radius: var(--radius-sm); font-size: 13px; border: 1px solid; }
.msg-ok   { background: var(--ok-soft);   border-color: var(--ok-line);   color: var(--ok); }
.msg-warn { background: var(--warn-soft); border-color: var(--warn-line); color: var(--warn); }
.msg-err  { background: var(--bad-soft);  border-color: var(--bad-line);  color: var(--bad); }

/* ---------- TABLE ---------- */
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; min-width: 720px; }
th {
  text-align: left; padding: 10px 16px; white-space: nowrap;
  font-size: 11.5px; font-weight: 600; color: var(--ink-3);
  letter-spacing: 0.05em; text-transform: uppercase;
  background: var(--surface-alt); border-bottom: 1px solid var(--line);
}
td { padding: 12px 16px; font-size: 13px; color: var(--ink-2); border-bottom: 1px solid var(--line); }
tbody tr:last-child td { border-bottom: none; }
tbody tr:hover td { background: var(--surface-alt); }
.td-file { font-family: var(--mono); font-size: 12px; max-width: 220px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--ink); }
.td-empty { text-align: center; padding: 44px 16px; color: var(--ink-4); }

.badge { display: inline-block; padding: 2px 9px; border-radius: 20px; font-size: 11.5px; font-weight: 500; border: 1px solid; }
.badge-bad { background: var(--bad-soft); color: var(--bad); border-color: var(--bad-line); }
.badge-ok  { background: var(--ok-soft);  color: var(--ok);  border-color: var(--ok-line); }
.badge-info { background: var(--primary-soft); color: var(--primary-dark); border-color: #cddaee; }

/* ---------- ANALYTICS ---------- */
.stat-strip { display: grid; grid-template-columns: repeat(4, 1fr); border-bottom: 1px solid var(--line); }
.stat-cell { padding: 18px 20px; border-right: 1px solid var(--line); }
.stat-cell:last-child { border-right: none; }
.stat-key { font-size: 12px; color: var(--ink-3); }
.stat-val { font-size: 24px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }

.chart-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; padding: 20px; }
.chart-box { border: 1px solid var(--line); border-radius: var(--radius-sm); padding: 14px 16px; }
.chart-label { font-size: 11.5px; font-weight: 600; color: var(--ink-3); letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 10px; }
.chart-small { position: relative; height: 230px; }
.chart-wide  { position: relative; height: 200px; }
.tl-wrap { padding: 0 20px 20px; }
.empty-note { padding: 44px 20px; text-align: center; color: var(--ink-4); font-size: 13px; }

/* ---------- MONITOR ---------- */
.risk-block { padding: 18px 20px; border-bottom: 1px solid var(--line); }
.risk-top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
.risk-label { font-size: 12.5px; color: var(--ink-3); }
.risk-level { font-size: 15px; font-weight: 600; }
.risk-ticks { display: flex; justify-content: space-between; font-size: 11px; color: var(--ink-4); margin-top: 5px; }

.mon-grid { display: grid; grid-template-columns: repeat(3, 1fr); }
.mon-cell { padding: 16px 20px; border-right: 1px solid var(--line); border-bottom: 1px solid var(--line); }
.mon-cell:nth-child(3n) { border-right: none; }
.mon-key { font-size: 12px; color: var(--ink-3); }
.mon-val { font-size: 22px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }

.alerts { padding: 16px 20px; }
.alert-item { border-left: 3px solid; background: var(--surface-alt); padding: 9px 12px; margin-bottom: 8px; border-radius: 0 var(--radius-sm) var(--radius-sm) 0; }
.alert-head { display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 2px; }
.alert-sev { font-weight: 600; }
.alert-time { color: var(--ink-4); }
.alert-msg { font-size: 13px; color: var(--ink-2); }
.paths { padding: 14px 20px; border-top: 1px solid var(--line); background: var(--surface-alt); }
.path-line { font-family: var(--mono); font-size: 12px; color: var(--ink-2); margin-top: 3px; }

/* ---------- FOOTER ---------- */
.footer { margin-top: 56px; background: var(--surface); border-top: 1px solid var(--line); }
.footer-inner { display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; padding: 22px 24px; }
.footer-left { font-size: 12.5px; color: var(--ink-3); }
.footer-left strong { color: var(--ink); font-weight: 600; letter-spacing: 0.08em; }
.footer-right { display: flex; gap: 6px; flex-wrap: wrap; }
.chip { font-size: 11.5px; color: var(--ink-3); background: var(--surface-alt); border: 1px solid var(--line); padding: 3px 10px; border-radius: 20px; }

main { flex: 1; }

/* ---------- RESPONSIVE ---------- */
@media (max-width: 1000px) {
  .nav { display: none; }
  .overview-grid { grid-template-columns: 1fr; }
  .stat-strip { grid-template-columns: repeat(2, 1fr); }
  .stat-cell:nth-child(2) { border-right: none; }
  .stat-cell:nth-child(-n+2) { border-bottom: 1px solid var(--line); }
}

@media (max-width: 720px) {
  .container { padding: 0 16px; }
  .clock { display: none; }
  .brand-sub { display: none; }
  .page-head { padding-top: 24px; }
  .page-head h1 { font-size: 21px; }
  .spec-grid { grid-template-columns: 1fr 1fr; }
  .spec-cell:nth-child(2) { border-right: none; }
  .spec-cell:nth-child(-n+2) { border-bottom: 1px solid var(--line); }
  .meta-grid { grid-template-columns: 1fr 1fr; }
  .meta-cell:nth-child(2) { border-right: none; }
  .meta-cell:nth-child(-n+2) { border-bottom: 1px solid var(--line); }
  .action-grid { grid-template-columns: 1fr; }
  .contrib { grid-template-columns: 1fr; }
  .chart-grid { grid-template-columns: 1fr; padding: 16px; }
  .tl-wrap { padding: 0 16px 16px; }
  .mon-grid { grid-template-columns: 1fr 1fr; }
  .mon-cell:nth-child(3n) { border-right: 1px solid var(--line); }
  .mon-cell:nth-child(2n) { border-right: none; }
  .result-hero { padding: 16px; }
  .footer-inner { padding: 18px 16px; }
  .chart-frame { height: 300px; }
}

@media (max-width: 440px) {
  .status span { display: none; }
  .status { padding: 6px; }
}
</style>
</head>
<body>

<header class="topbar">
  <div class="container topbar-inner">
    <a class="brand" href="#top">
      <svg class="brand-logo" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg" aria-label="RAXEN logo">
        <defs>
          <linearGradient id="shieldGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stop-color="#3a72bd"/>
            <stop offset="1" stop-color="#1c3d70"/>
          </linearGradient>
        </defs>
        <path d="M20 2.5 L35.5 8 V19.5 C35.5 28.6 29 34.8 20 37.8 C11 34.8 4.5 28.6 4.5 19.5 V8 Z" fill="url(#shieldGrad)"/>
        <path d="M20 6 L32.2 10.2 V19.5 C32.2 26.8 27.2 31.9 20 34.5 C12.8 31.9 7.8 26.8 7.8 19.5 V10.2 Z" fill="none" stroke="#ffffff" stroke-opacity="0.28" stroke-width="0.9"/>
        <path d="M15 28 V12.5 H21.2 C24.4 12.5 26.2 14.6 26.2 17.2 C26.2 19.8 24.4 21.9 21.2 21.9 H15" fill="none" stroke="#ffffff" stroke-width="2.7" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M21.4 21.9 L27 28" fill="none" stroke="#ffffff" stroke-width="2.7" stroke-linecap="round"/>
        <circle cx="28.6" cy="12.4" r="1.7" fill="#8fd0ff"/>
      </svg>
      <span class="brand-text">
        <span class="brand-name">RAXEN</span>
        <span class="brand-sub">Ransomware Detection Platform</span>
      </span>
    </a>

    <nav class="nav">
      <a href="#overview">Overview</a>
      <a href="#analysis">File Analysis</a>
      <a href="#history">History</a>
      <a href="#analytics">Analytics</a>
      <a href="#monitor">Monitor</a>
    </nav>

    <div class="topbar-right">
      <div class="status"><span class="status-dot"></span><span>System online</span></div>
      <div class="clock" id="clock"></div>
    </div>
  </div>
</header>

<main id="top">
<div class="container">

  <div class="page-head">
    <h1>Threat Detection Console</h1>
    <p>Machine learning based ransomware detection with explainable results, cloud threat intelligence and real time behavioural monitoring.</p>
  </div>

  <!-- OVERVIEW -->
  <section class="section" id="overview">
    <div class="section-head">
      <h2>Overview</h2>
      <p>Model specification and current load on this machine.</p>
    </div>
    <div class="overview-grid">
      <div class="card">
        <div class="card-head"><div class="card-title">Model specification</div><span class="badge badge-info">XGBoost, ONNX</span></div>
        <div class="spec-grid">
          <div class="spec-cell"><div class="spec-label">Accuracy</div><div class="spec-value">93.29</div><div class="spec-unit">percent</div></div>
          <div class="spec-cell"><div class="spec-label">Inference time</div><div class="spec-value">0.04</div><div class="spec-unit">milliseconds per file</div></div>
          <div class="spec-cell"><div class="spec-label">Features used</div><div class="spec-value">50</div><div class="spec-unit">selected from 522</div></div>
          <div class="spec-cell"><div class="spec-label">Model size</div><div class="spec-value">649</div><div class="spec-unit">kilobytes</div></div>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><div class="card-title">System load</div><span class="badge badge-info">Live</span></div>
        <div class="load-row">
          <div class="load-top"><span class="load-label">CPU usage</span><span class="load-val" id="cpuVal">--</span></div>
          <div class="bar-track"><div class="bar-fill" id="cpuBar" style="width:0%"></div></div>
        </div>
        <div class="load-row">
          <div class="load-top"><span class="load-label">Memory usage</span><span class="load-val" id="memVal">--</span></div>
          <div class="bar-track"><div class="bar-fill" id="memBar" style="width:0%"></div></div>
        </div>
      </div>
    </div>
  </section>

  <!-- FILE ANALYSIS -->
  <section class="section" id="analysis">
    <div class="section-head">
      <h2>File Analysis</h2>
      <p>Upload a file to scan it. Executables are analysed by the local model, all other files by VirusTotal.</p>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">Upload file</div>
        <span class="badge badge-info">All file types supported</span>
      </div>
      <div class="card-body">
        <div class="drop-zone" id="dropZone">
          <svg class="drop-icon" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>
          </svg>
          <div class="drop-title">Drag a file here, or click to browse</div>
          <div class="drop-sub">Executables, scripts, documents, archives and other formats</div>
          <div class="file-pill" id="filePill"></div>
        </div>
        <input type="file" id="fileIn">
        <button class="btn btn-primary btn-block" id="scanBtn" disabled>Run scan</button>
        <div class="err-box" id="errBox"></div>
      </div>
    </div>

    <div class="card loading" id="loadCard">
      <div class="spinner"></div>
      <div class="loading-title">Analysing file</div>
      <div class="loading-sub">Extracting features and running detection</div>
      <div class="loading-time" id="timerEl">0.00s</div>
    </div>

    <div class="card result" id="resultCard">
      <div class="result-hero">
        <div class="result-icon" id="resIcon"></div>
        <div style="flex:1; min-width:0;">
          <div class="result-title" id="resTitle"></div>
          <div class="result-sub" id="resSub"></div>
          <div class="conf" id="confWrap">
            <div class="conf-row">
              <span class="conf-label">Model confidence</span>
              <div class="conf-track"><div class="conf-fill" id="confFill"></div></div>
              <span class="conf-pct" id="confPct"></span>
            </div>
          </div>
        </div>
      </div>

      <div class="meta-grid">
        <div class="meta-cell"><div class="meta-key">Verdict</div><div class="meta-val" id="mVerdict">-</div></div>
        <div class="meta-cell"><div class="meta-key">Scan time</div><div class="meta-val" id="mTime">-</div></div>
        <div class="meta-cell"><div class="meta-key">File size</div><div class="meta-val" id="mSize">-</div></div>
        <div class="meta-cell"><div class="meta-key">Detection method</div><div class="meta-val" id="mMethod" style="font-size:12.5px;">-</div></div>
      </div>

      <div class="block" id="hashSection" style="display:none;">
        <div class="block-title">File hashes</div>
        <div class="hash-row"><span class="hash-tag">MD5</span><span class="hash-val" id="hMd5">-</span></div>
        <div class="hash-row"><span class="hash-tag">SHA-256</span><span class="hash-val" id="hSha">-</span></div>
      </div>

      <div class="block" id="vtSection" style="display:none;">
        <div class="block-title">VirusTotal report</div>
        <div class="kv"><span>Engines that flagged the file</span><strong id="vtDet">-</strong></div>
        <div class="kv"><span>Total engines</span><strong id="vtTot">-</strong></div>
        <div class="kv"><span>Detection confidence</span><strong id="vtConf">-</strong></div>
        <div class="kv"><span>Report source</span><strong id="vtSrc">-</strong></div>
        <div class="vt-list" id="vtList"></div>
      </div>

      <div class="block" id="shapSection" style="display:none;">
        <div class="block-title" id="shapTitle">Explanation</div>
        <div class="shap-note">The ten features that influenced this prediction the most. Red bars push the result towards malicious, green bars towards safe.</div>
        <div class="shap-wait" id="shapLoad">Computing SHAP values...</div>
        <div id="shapChartBox" style="display:none;">
          <div class="chart-frame"><canvas id="shapCanvas"></canvas></div>
          <div class="contrib">
            <div class="contrib-box risk"><div class="contrib-key">Risk contribution</div><div class="contrib-val" id="shapRisk">0</div></div>
            <div class="contrib-box safe"><div class="contrib-key">Safety contribution</div><div class="contrib-val" id="shapSafe">0</div></div>
          </div>
        </div>
      </div>

      <div class="action" id="actionSection">
        <div class="action-title">Threat response</div>
        <div class="action-grid" id="actionGrid">
          <button class="btn btn-bad" id="btnDelete">Delete file</button>
          <button class="btn" id="btnQuar">Quarantine</button>
          <button class="btn" id="btnKeep">Dismiss</button>
        </div>
        <div class="action-msg" id="actionMsg"></div>
      </div>
    </div>
  </section>

  <!-- HISTORY -->
  <section class="section" id="history">
    <div class="section-head">
      <h2>Scan History</h2>
      <p>Record of every file analysed on this system.</p>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title">Scan log</div>
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <button class="btn" id="btnExport">Export CSV</button>
          <button class="btn" id="btnReport">Download report</button>
          <button class="btn btn-quiet" id="btnClear">Clear log</button>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>File name</th><th>Verdict</th><th>Confidence</th><th>Duration</th><th>Size</th><th>Method</th><th>Timestamp</th></tr>
          </thead>
          <tbody id="histBody"><tr><td colspan="7" class="td-empty">No scans recorded yet.</td></tr></tbody>
        </table>
      </div>
      <div class="card-foot" id="histFoot" style="display:none;">
        Total <strong id="sumTot" style="color:var(--ink);">0</strong>
        &nbsp;&nbsp;|&nbsp;&nbsp;Clean <strong id="sumClean" style="color:var(--ok);">0</strong>
        &nbsp;&nbsp;|&nbsp;&nbsp;Threats <strong id="sumThreats" style="color:var(--bad);">0</strong>
      </div>
    </div>
  </section>

  <!-- ANALYTICS -->
  <section class="section" id="analytics">
    <div class="section-head">
      <h2>Analytics</h2>
      <p>Detection statistics built from the scan history.</p>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title">Scan statistics</div>
        <button class="btn btn-quiet" id="btnRefreshStats">Refresh</button>
      </div>
      <div class="empty-note" id="statsEmpty">No data yet. Scan some files to see analytics.</div>
      <div id="statsData" style="display:none;">
        <div class="stat-strip">
          <div class="stat-cell"><div class="stat-key">Total scans</div><div class="stat-val" id="sTot">0</div></div>
          <div class="stat-cell"><div class="stat-key">Clean files</div><div class="stat-val" id="sClean" style="color:var(--ok);">0</div></div>
          <div class="stat-cell"><div class="stat-key">Threats detected</div><div class="stat-val" id="sThreats" style="color:var(--bad);">0</div></div>
          <div class="stat-cell"><div class="stat-key">Average scan time (ms)</div><div class="stat-val" id="sAvg">0</div></div>
        </div>
        <div class="chart-grid">
          <div class="chart-box"><div class="chart-label">Threat distribution</div><div class="chart-small"><canvas id="pieC"></canvas></div></div>
          <div class="chart-box"><div class="chart-label">Detection method</div><div class="chart-small"><canvas id="barC"></canvas></div></div>
        </div>
        <div class="tl-wrap" id="tlBox" style="display:none;">
          <div class="chart-box"><div class="chart-label">Scan timeline</div><div class="chart-wide"><canvas id="tlC"></canvas></div></div>
        </div>
        <div class="stat-strip" style="border-top:1px solid var(--line); border-bottom:none; grid-template-columns: repeat(3, 1fr);">
          <div class="stat-cell"><div class="stat-key">Local model scans</div><div class="stat-val" id="sOnnx" style="color:var(--primary);">0</div></div>
          <div class="stat-cell"><div class="stat-key">VirusTotal scans</div><div class="stat-val" id="sVt" style="color:var(--primary);">0</div></div>
          <div class="stat-cell"><div class="stat-key">Last scan</div><div class="stat-val" id="sLast" style="font-size:14px; font-weight:500; padding-top:7px;">N/A</div></div>
        </div>
      </div>
    </div>
  </section>

  <!-- MONITOR -->
  <section class="section" id="monitor">
    <div class="section-head">
      <h2>Behavioural Monitor</h2>
      <p>Watches the file system for activity that looks like ransomware.</p>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title">Real time monitor</div>
        <div style="display:flex; gap:8px;">
          <button class="btn btn-ok" id="startBtn">Start monitor</button>
          <button class="btn btn-bad" id="stopBtn" style="display:none;">Stop monitor</button>
        </div>
      </div>
      <div class="empty-note" id="monIdle">The monitor is stopped. Select Start monitor to begin watching.</div>
      <div id="monBody" style="display:none;">
        <div class="risk-block">
          <div class="risk-top"><span class="risk-label">System threat level</span><span class="risk-level" id="riskLvl">SAFE</span></div>
          <div class="bar-track"><div class="bar-fill" id="riskBar" style="width:0%; background:var(--ok);"></div></div>
          <div class="risk-ticks"><span>Safe</span><span id="riskPct">0%</span><span>Critical</span></div>
        </div>
        <div class="mon-grid">
          <div class="mon-cell"><div class="mon-key">Total events</div><div class="mon-val" id="mTot">0</div></div>
          <div class="mon-cell"><div class="mon-key">Recent events</div><div class="mon-val" id="mRecent" style="color:var(--warn);">0</div></div>
          <div class="mon-cell"><div class="mon-key">Encrypted files</div><div class="mon-val" id="mEnc" style="color:var(--bad);">0</div></div>
          <div class="mon-cell"><div class="mon-key">Renamed files</div><div class="mon-val" id="mRen" style="color:var(--warn);">0</div></div>
          <div class="mon-cell"><div class="mon-key">Deleted files</div><div class="mon-val" id="mDel" style="color:var(--bad);">0</div></div>
          <div class="mon-cell"><div class="mon-key">Suspicious processes</div><div class="mon-val" id="mSusp" style="color:var(--bad);">0</div></div>
        </div>
        <div class="alerts" id="alertsArea"><div style="font-size:13px; color:var(--ink-4); text-align:center; padding:6px;">No active alerts.</div></div>
        <div class="paths">
          <div class="block-title" style="margin-bottom:4px;">Monitored paths</div>
          <div id="monPaths"></div>
        </div>
      </div>
    </div>
  </section>

</div>
</main>

<footer class="footer">
  <div class="container footer-inner">
    <div class="footer-left"><strong>RAXEN</strong> &nbsp;Ransomware AI eXecution Engine and Neutralizer &nbsp;|&nbsp; Developed by Khatri Mann Jatinkumar, CHRIST (Deemed to be University)</div>
    <div class="footer-right">
      <span class="chip">Research edition</span>
      <span class="chip">Version 2.0</span>
      <span class="chip">EMBER 2018</span>
    </div>
  </div>
</footer>

<script>
(function () {

  var selFile = null, malPath = '', timerInt = null, timerTs = null, monInt = null;
  var cPie = null, cBar = null, cTl = null, cShap = null;

  var C_OK = '#2f7d57', C_BAD = '#b3372f', C_PRIMARY = '#264f8c', C_WARN = '#a8691a';
  var C_OK_A = 'rgba(47,125,87,0.78)', C_BAD_A = 'rgba(179,55,47,0.78)', C_PRI_A = 'rgba(38,79,140,0.78)', C_WARN_A = 'rgba(168,105,26,0.78)';

  if (window.Chart) {
    Chart.defaults.font.family = "'IBM Plex Sans', 'Segoe UI', Arial, sans-serif";
    Chart.defaults.font.size = 12;
    Chart.defaults.color = '#66727f';
  }

  function el(id) { return document.getElementById(id); }
  function setText(id, v) { el(id).textContent = v; }
  function esc(s) {
    return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  var ICON_OK  = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>';
  var ICON_BAD = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>';

  // ---- clock ----
  function tick() {
    el('clock').textContent = new Date().toLocaleTimeString('en-GB', { hour12: false });
  }
  tick();
  setInterval(tick, 1000);

  // ---- system load ----
  function barColor(v) { return v > 80 ? C_BAD : (v > 60 ? C_WARN : C_PRIMARY); }
  function refreshPerf() {
    fetch('/perf').then(function (r) { return r.json(); }).then(function (d) {
      var cpu = d.cpu || 0, mem = d.memory || 0;
      setText('cpuVal', cpu + '%');
      setText('memVal', mem + '%');
      el('cpuBar').style.width = cpu + '%';
      el('memBar').style.width = mem + '%';
      el('cpuBar').style.background = barColor(cpu);
      el('memBar').style.background = barColor(mem);
    }).catch(function () {});
  }
  refreshPerf();
  setInterval(refreshPerf, 5000);

  // ---- upload ----
  var dropZone = el('dropZone');
  var fileIn = el('fileIn');

  dropZone.addEventListener('click', function () { fileIn.value = ''; fileIn.click(); });

  fileIn.addEventListener('change', function () {
    if (fileIn.files && fileIn.files.length > 0) applyFile(fileIn.files[0]);
  });

  dropZone.addEventListener('dragover', function (e) {
    e.preventDefault(); e.stopPropagation();
    dropZone.classList.add('drag-over');
  });
  dropZone.addEventListener('dragleave', function (e) {
    e.preventDefault(); e.stopPropagation();
    dropZone.classList.remove('drag-over');
  });
  dropZone.addEventListener('drop', function (e) {
    e.preventDefault(); e.stopPropagation();
    dropZone.classList.remove('drag-over');
    var files = e.dataTransfer.files;
    if (files && files.length > 0) applyFile(files[0]);
  });

  function resetResult() {
    el('resultCard').style.display = 'none';
    el('actionSection').style.display = 'none';
    el('shapSection').style.display = 'none';
    el('vtSection').style.display = 'none';
    el('hashSection').style.display = 'none';
    el('confWrap').style.display = 'none';
  }

  function applyFile(file) {
    selFile = file;
    var pill = el('filePill');
    pill.textContent = file.name + '  (' + (file.size / 1024).toFixed(1) + ' KB)';
    pill.style.display = 'inline-block';
    el('scanBtn').disabled = false;
    el('errBox').style.display = 'none';
    resetResult();
  }

  el('scanBtn').addEventListener('click', function () { runScan(); });

  // ---- timer ----
  function startTimer() {
    timerTs = Date.now();
    el('timerEl').textContent = '0.00s';
    timerInt = setInterval(function () {
      el('timerEl').textContent = ((Date.now() - timerTs) / 1000).toFixed(2) + 's';
    }, 50);
  }
  function stopTimer() {
    clearInterval(timerInt);
    return ((Date.now() - timerTs) / 1000).toFixed(2) + 's';
  }

  // ---- scan ----
  function runScan() {
    if (!selFile) return;

    el('loadCard').style.display = 'block';
    el('errBox').style.display = 'none';
    resetResult();
    el('scanBtn').disabled = true;
    startTimer();

    var fd = new FormData();
    fd.append('file', selFile);

    fetch('/scan', { method: 'POST', body: fd })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        var elapsed = stopTimer();
        el('loadCard').style.display = 'none';
        el('scanBtn').disabled = false;

        if (data.error) {
          el('errBox').textContent = data.error;
          el('errBox').style.display = 'block';
          return;
        }

        var isMal = data.prediction === 'MALICIOUS';
        var cls = isMal ? 'danger' : 'safe';

        var card = el('resultCard');
        card.className = 'card result ' + cls;
        card.style.display = 'block';

        el('resIcon').className = 'result-icon ' + cls;
        el('resIcon').innerHTML = isMal ? ICON_BAD : ICON_OK;

        el('resTitle').className = 'result-title ' + cls;
        el('resTitle').textContent = isMal ? 'Threat detected' : 'File is clean';
        el('resSub').textContent = isMal
          ? 'A ransomware signature was identified. Immediate action is recommended.'
          : 'No ransomware signature was detected. The file appears legitimate.';

        el('mVerdict').textContent = isMal ? 'Malicious' : 'Benign';
        el('mVerdict').style.color = isMal ? C_BAD : C_OK;
        el('mTime').textContent = elapsed;
        el('mSize').textContent = data.file_size;
        el('mMethod').textContent = data.method;

        if (data.confidence !== null && data.confidence !== undefined) {
          var conf = data.confidence;
          el('confWrap').style.display = 'block';
          el('confPct').textContent = conf + '%';
          el('confPct').style.color = isMal ? C_BAD : C_OK;
          el('confFill').style.background = isMal ? C_BAD : C_OK;
          el('confFill').style.width = '0%';
          setTimeout(function () { el('confFill').style.width = conf + '%'; }, 60);
        }

        if (data.md5 && data.md5 !== 'N/A') {
          el('hashSection').style.display = 'block';
          el('hMd5').textContent = data.md5;
          el('hSha').textContent = data.sha256;
        }

        if (data.vt_data) {
          var vd = data.vt_data;
          el('vtSection').style.display = 'block';
          el('vtDet').textContent = vd.malicious || 0;
          el('vtTot').textContent = vd.total || 0;
          el('vtConf').textContent = (vd.confidence || 0) + '%';
          el('vtSrc').textContent = vd.cached ? 'Cached report' : 'Fresh scan';
          el('vtList').textContent = (vd.detections && vd.detections.length > 0)
            ? 'Flagged by: ' + vd.detections.join(', ') : '';
        }

        if (isMal) {
          malPath = data.filepath;
          el('actionSection').style.display = 'block';
          el('actionMsg').style.display = 'none';
          el('actionGrid').style.display = 'grid';
        }

        loadHistory();
        loadStats();

        if (data.is_pe) {
          el('shapSection').style.display = 'block';
          loadShap(data.filepath, data.prediction);
        }

        card.scrollIntoView({ behavior: 'smooth', block: 'start' });
      })
      .catch(function (err) {
        stopTimer();
        el('loadCard').style.display = 'none';
        el('scanBtn').disabled = false;
        el('errBox').textContent = 'Request failed: ' + err.message;
        el('errBox').style.display = 'block';
      });
  }

  // ---- SHAP ----
  function loadShap(fp, pred) {
    el('shapTitle').textContent = pred === 'MALICIOUS'
      ? 'Why this file was flagged as malicious'
      : 'Why this file was considered safe';
    el('shapLoad').style.display = 'block';
    el('shapLoad').textContent = 'Computing SHAP values...';
    el('shapChartBox').style.display = 'none';

    fetch('/explain', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filepath: fp, prediction: pred })
    })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (data.error) {
          el('shapLoad').textContent = 'Explanation unavailable: ' + data.error;
          return;
        }
        el('shapLoad').style.display = 'none';
        el('shapChartBox').style.display = 'block';

        var feats = data.top_features;
        var labels = feats.map(function (f, i) { return (i + 1) + '. ' + String(f.friendly_name).substring(0, 42); });
        var vals = feats.map(function (f) { return f.shap_value; });
        var bgs = vals.map(function (v) { return v > 0 ? C_BAD_A : C_OK_A; });
        var bds = vals.map(function (v) { return v > 0 ? C_BAD : C_OK; });

        if (cShap) { cShap.destroy(); cShap = null; }

        cShap = new Chart(el('shapCanvas').getContext('2d'), {
          type: 'bar',
          data: { labels: labels, datasets: [{ data: vals, backgroundColor: bgs, borderColor: bds, borderWidth: 1, borderRadius: 3 }] },
          options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
              legend: { display: false },
              tooltip: {
                callbacks: {
                  label: function (ctx) {
                    var f = feats[ctx.dataIndex];
                    return ['SHAP value: ' + f.shap_value.toFixed(4),
                            f.direction === 'increases_risk' ? 'Increases risk' : 'Reduces risk'];
                  }
                }
              }
            },
            scales: {
              x: { grid: { color: '#edf0f4' }, title: { display: true, text: 'SHAP value' } },
              y: { grid: { display: false }, ticks: { color: '#3d4957', font: { size: 11 } } }
            }
          }
        });

        el('shapRisk').textContent = '+' + data.total_positive.toFixed(4);
        el('shapSafe').textContent = data.total_negative.toFixed(4);
      })
      .catch(function (err) {
        el('shapLoad').textContent = 'Error: ' + err.message;
      });
  }

  // ---- threat actions ----
  function doAction(action) {
    var msg = el('actionMsg');
    msg.style.display = 'block';
    msg.className = 'action-msg';
    msg.textContent = 'Processing...';

    if (action === 'keep') {
      msg.className = 'action-msg msg-warn';
      msg.textContent = 'The file was kept. It remains on this system.';
      return;
    }

    fetch('/file-action', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: action, filepath: malPath })
    })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (data.success) {
          msg.className = 'action-msg msg-ok';
          msg.textContent = action === 'delete'
            ? 'The file was deleted and the threat has been removed.'
            : 'The file was moved to quarantine: ' + data.quarantine_path;
          el('actionGrid').style.display = 'none';
          malPath = '';
        } else {
          msg.className = 'action-msg msg-err';
          msg.textContent = 'Action failed: ' + data.error;
        }
      })
      .catch(function (err) {
        msg.className = 'action-msg msg-err';
        msg.textContent = 'Error: ' + err.message;
      });
  }

  el('btnDelete').addEventListener('click', function () { doAction('delete'); });
  el('btnQuar').addEventListener('click', function () { doAction('quarantine'); });
  el('btnKeep').addEventListener('click', function () { doAction('keep'); });

  // ---- history ----
  function loadHistory() {
    fetch('/history').then(function (r) { return r.json(); })
      .then(function (h) { renderHistory(h); })
      .catch(function () {});
  }

  function renderHistory(hist) {
    var tbody = el('histBody'), foot = el('histFoot');
    if (!hist || hist.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" class="td-empty">No scans recorded yet.</td></tr>';
      foot.style.display = 'none';
      return;
    }
    var rows = '', threats = 0;
    for (var i = 0; i < hist.length; i++) {
      var e = hist[i];
      var mal = e.prediction === 'MALICIOUS';
      if (mal) threats++;
      var conf = e.confidence != null ? e.confidence + '%' : '--';
      rows += '<tr>'
        + '<td class="td-file" title="' + esc(e.filename) + '">' + esc(e.filename) + '</td>'
        + '<td>' + (mal ? '<span class="badge badge-bad">Malicious</span>' : '<span class="badge badge-ok">Clean</span>') + '</td>'
        + '<td>' + conf + '</td>'
        + '<td>' + esc(e.scan_time) + '</td>'
        + '<td>' + esc(e.file_size) + '</td>'
        + '<td>' + esc(e.method || '--') + '</td>'
        + '<td style="white-space:nowrap; color:var(--ink-3);">' + esc(e.timestamp) + '</td>'
        + '</tr>';
    }
    tbody.innerHTML = rows;
    setText('sumTot', hist.length);
    setText('sumClean', hist.length - threats);
    setText('sumThreats', threats);
    foot.style.display = 'block';
  }

  el('btnClear').addEventListener('click', function () {
    if (!confirm('Clear all scan history?')) return;
    fetch('/clear-history', { method: 'POST' })
      .then(function () { renderHistory([]); loadStats(); })
      .catch(function () {});
  });

  // ---- CSV ----
  el('btnExport').addEventListener('click', function () {
    fetch('/history').then(function (r) { return r.json(); }).then(function (hist) {
      if (!hist || hist.length === 0) { alert('There are no records to export.'); return; }
      var lines = ['Filename,Prediction,Confidence,Scan Time,File Size,Method,MD5,SHA256,Timestamp'];
      for (var i = 0; i < hist.length; i++) {
        var e = hist[i];
        lines.push([
          '"' + (e.filename || '') + '"',
          e.prediction || '',
          e.confidence != null ? e.confidence + '%' : '--',
          e.scan_time || '',
          e.file_size || '',
          '"' + (e.method || '') + '"',
          e.md5 || '--',
          e.sha256 || '--',
          e.timestamp || ''
        ].join(','));
      }
      var blob = new Blob([lines.join('\n')], { type: 'text/csv' });
      var url = URL.createObjectURL(blob);
      var a = document.createElement('a');
      a.href = url;
      a.download = 'RAXEN_Scans_' + new Date().toISOString().slice(0, 10) + '.csv';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }).catch(function (e) { alert('Export failed: ' + e); });
  });

  // ---- analytics ----
  function loadStats() {
    fetch('/stats').then(function (r) { return r.json(); }).then(function (s) {
      if (s.error || s.total === 0) {
        el('statsEmpty').style.display = 'block';
        el('statsData').style.display = 'none';
        return;
      }
      el('statsEmpty').style.display = 'none';
      el('statsData').style.display = 'block';

      setText('sTot', s.total);
      setText('sClean', s.benign);
      setText('sThreats', s.malicious);
      setText('sAvg', s.avg_scan_time);
      setText('sOnnx', s.onnx_scans);
      setText('sVt', s.vt_scans);
      setText('sLast', s.last_scan);

      if (!window.Chart) return;

      if (cPie) { cPie.destroy(); cPie = null; }
      if (cBar) { cBar.destroy(); cBar = null; }

      cPie = new Chart(el('pieC').getContext('2d'), {
        type: 'doughnut',
        data: {
          labels: ['Clean', 'Malicious'],
          datasets: [{ data: [s.benign, s.malicious], backgroundColor: [C_OK_A, C_BAD_A], borderColor: '#ffffff', borderWidth: 2 }]
        },
        options: { responsive: true, maintainAspectRatio: false, cutout: '64%', plugins: { legend: { position: 'bottom' } } }
      });

      cBar = new Chart(el('barC').getContext('2d'), {
        type: 'bar',
        data: {
          labels: ['Local model', 'VirusTotal', 'Fallback'],
          datasets: [{ data: [s.onnx_scans, s.vt_scans, s.fallback_scans], backgroundColor: [C_PRI_A, C_OK_A, C_WARN_A], borderRadius: 4 }]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: { x: { grid: { display: false } }, y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: '#edf0f4' } } }
        }
      });

      var tl = s.timeline || [];
      var tlBox = el('tlBox');
      if (cTl) { cTl.destroy(); cTl = null; }
      if (tl.length > 0) {
        tlBox.style.display = 'block';
        var ordered = tl.slice().reverse();
        cTl = new Chart(el('tlC').getContext('2d'), {
          type: 'line',
          data: {
            labels: ordered.map(function (t) { return String(t.timestamp).substring(11, 16); }),
            datasets: [
              { label: 'Threats', data: ordered.map(function (t) { return t.prediction === 'MALICIOUS' ? 1 : 0; }),
                borderColor: C_BAD, backgroundColor: 'rgba(179,55,47,0.08)', fill: true, tension: 0.35, pointRadius: 3, pointBackgroundColor: C_BAD },
              { label: 'Clean', data: ordered.map(function (t) { return t.prediction === 'BENIGN' ? 1 : 0; }),
                borderColor: C_OK, backgroundColor: 'rgba(47,125,87,0.08)', fill: true, tension: 0.35, pointRadius: 3, pointBackgroundColor: C_OK }
            ]
          },
          options: {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { position: 'bottom' } },
            scales: { x: { grid: { display: false } }, y: { min: 0, max: 1, ticks: { stepSize: 1 }, grid: { color: '#edf0f4' } } }
          }
        });
      } else {
        tlBox.style.display = 'none';
      }
    }).catch(function (e) { console.error(e); });
  }

  el('btnRefreshStats').addEventListener('click', loadStats);

  // ---- report ----
  el('btnReport').addEventListener('click', function () {
    var btn = el('btnReport');
    btn.textContent = 'Generating...';
    btn.disabled = true;
    fetch('/generate-report', { method: 'POST' })
      .then(function (res) {
        if (res.ok) {
          return res.blob().then(function (blob) {
            var a = document.createElement('a');
            a.href = URL.createObjectURL(blob);
            a.download = 'RAXEN_Report_' + new Date().toISOString().slice(0, 10) + '.pdf';
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
          });
        }
        return res.json().then(function (err) { alert('Error: ' + err.error); });
      })
      .catch(function (e) { alert('Error: ' + e); })
      .then(function () { btn.textContent = 'Download report'; btn.disabled = false; });
  });

  // ---- monitor ----
  function startMon() {
    fetch('/monitor/start', { method: 'POST' }).then(function (r) { return r.json(); }).then(function (d) {
      if (d.success) {
        el('startBtn').style.display = 'none';
        el('stopBtn').style.display = 'inline-flex';
        el('monIdle').style.display = 'none';
        el('monBody').style.display = 'block';
        monInt = setInterval(pollMon, 2000);
        pollMon();
      } else {
        alert('Could not start the monitor: ' + (d.error || 'Unknown error'));
      }
    }).catch(function (e) { alert('Error: ' + e); });
  }

  function stopMon() {
    fetch('/monitor/stop', { method: 'POST' }).then(function (r) { return r.json(); }).then(function (d) {
      if (d.success) {
        el('startBtn').style.display = 'inline-flex';
        el('stopBtn').style.display = 'none';
        el('monIdle').style.display = 'block';
        el('monBody').style.display = 'none';
        clearInterval(monInt);
      }
    }).catch(function (e) { alert('Error: ' + e); });
  }

  function pollMon() {
    fetch('/monitor/status').then(function (r) { return r.json(); }).then(function (s) {
      if (s.error) return;
      var cmap = { CRITICAL: C_BAD, HIGH: '#c4561c', MEDIUM: C_WARN, SAFE: C_OK };
      var c = cmap[s.threat_level] || C_OK;

      el('riskBar').style.width = s.risk_score + '%';
      el('riskBar').style.background = c;
      el('riskLvl').textContent = s.threat_level;
      el('riskLvl').style.color = c;
      el('riskPct').textContent = s.risk_score + '%';

      var st = s.stats || {};
      setText('mTot', st.total_file_events || 0);
      setText('mRecent', st.recent_file_events || 0);
      setText('mEnc', st.encrypted_files || 0);
      setText('mRen', st.renamed_files || 0);
      setText('mDel', st.deleted_files || 0);
      setText('mSusp', st.suspicious_processes || 0);

      var alerts = s.alerts || [];
      var aw = el('alertsArea');
      if (alerts.length === 0) {
        aw.innerHTML = '<div style="font-size:13px; color:var(--ink-4); text-align:center; padding:6px;">No active alerts.</div>';
      } else {
        var html = '';
        for (var i = alerts.length - 1; i >= 0; i--) {
          var a = alerts[i];
          var ac = a.severity === 'CRITICAL' ? C_BAD : (a.severity === 'HIGH' ? '#c4561c' : C_WARN);
          html += '<div class="alert-item" style="border-left-color:' + ac + ';">'
            + '<div class="alert-head"><span class="alert-sev" style="color:' + ac + ';">' + esc(a.severity) + '</span><span class="alert-time">' + esc(a.timestamp) + '</span></div>'
            + '<div class="alert-msg">' + esc(a.message) + '</div></div>';
        }
        aw.innerHTML = html;
      }

      var paths = s.monitored_paths || [], ph = '';
      for (var p = 0; p < paths.length; p++) ph += '<div class="path-line">' + esc(paths[p]) + '</div>';
      el('monPaths').innerHTML = ph;
    }).catch(function () {});
  }

  el('startBtn').addEventListener('click', startMon);
  el('stopBtn').addEventListener('click', stopMon);

  // ---- init ----
  loadHistory();
  loadStats();

})();
</script>
</body>
</html>'''


@app.route('/')
def home():
    return HTML


@app.route('/perf', methods=['GET'])
def perf():
    try:
        cpu = psutil.cpu_percent(interval=0.1)
        mem = psutil.virtual_memory().percent
        return jsonify({'cpu': round(cpu, 1), 'memory': round(mem, 1)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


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
    file_size_kb    = round(file_size_bytes / 1024, 1)
    print(f"File saved: {temp_path} ({file_size_kb} KB)")

    md5_hash, sha256_hash = get_file_hashes(temp_path)

    try:
        start_time = time.time()
        confidence = None

        is_pe_file = False
        try:
            with open(temp_path, 'rb') as f:
                is_pe_file = f.read(2) == b'MZ'
        except Exception:
            is_pe_file = False

        print(f"Is PE file: {is_pe_file}")

        if is_pe_file:
            print("Using ONNX model for PE file")
            features = extract_features_from_file(temp_path)

            if features is None:
                os.remove(temp_path)
                return jsonify({'error': 'Could not process file'}), 400

            features_reduced = features[top_50_indices].reshape(1, -1)
            features_scaled  = scaler_r.transform(features_reduced).astype(np.float32)
            prediction       = sess.run(None, {input_name: features_scaled})
            label            = int(prediction[0][0])
            confidence       = get_confidence_score(features_scaled)

            if label == 1:
                try:
                    binary    = lief.parse(temp_path)
                    is_signed = binary.has_signature if binary else False
                except:
                    is_signed = False

                file_size_mb       = file_size_bytes / (1024 * 1024)
                is_large_installer = file_size_mb > 2.0

                try:
                    binary            = lief.parse(temp_path)
                    import_count      = len(binary.imports) if binary and binary.has_imports else 0
                    has_valid_imports = import_count > 3
                except:
                    has_valid_imports = False

                if is_signed:
                    print("File is digitally signed - Overriding to BENIGN")
                    label      = 0
                    confidence = None
                elif is_large_installer and has_valid_imports:
                    print("Large installer detected - Overriding to BENIGN")
                    label      = 0
                    confidence = None
                else:
                    print("Suspicious PE file - Keeping MALICIOUS")

            scan_time        = round((time.time() - start_time) * 1000, 2)
            prediction_label = 'MALICIOUS' if label == 1 else 'BENIGN'
            scan_method      = 'ONNX Model (PE Analysis)'
            vt_data          = None

        else:
            print("Non-PE file - Using VirusTotal API")
            vt_result = scan_file_virustotal(temp_path)
            scan_time = round((time.time() - start_time) * 1000, 2)

            if vt_result:
                prediction_label = vt_result['prediction']
                scan_method      = f"VirusTotal ({vt_result['malicious']}/{vt_result['total']} engines)"
                vt_data          = vt_result
                confidence       = vt_result.get('confidence')
                print(f"VT result: {prediction_label} | {vt_result['malicious']}/{vt_result['total']} engines")
            else:
                print("VT failed - Falling back to ONNX")
                features = extract_features_from_file(temp_path)
                if features is None:
                    os.remove(temp_path)
                    return jsonify({'error': 'Could not process file'}), 400
                features_reduced = features[top_50_indices].reshape(1, -1)
                features_scaled  = scaler_r.transform(features_reduced).astype(np.float32)
                prediction       = sess.run(None, {input_name: features_scaled})
                label            = int(prediction[0][0])
                confidence       = get_confidence_score(features_scaled)
                prediction_label = 'MALICIOUS' if label == 1 else 'BENIGN'
                scan_method      = 'ONNX Model (VT unavailable)'
                vt_data          = None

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

        if prediction_label == 'MALICIOUS':
            vt_engines = vt_data.get('malicious') if vt_data else None
            notify_threat_detected(file.filename, scan_method, vt_engines)
        else:
            notify_scan_complete(file.filename, prediction_label)

        result = {
            'prediction':  prediction_label,
            'confidence':  confidence,
            'scan_time':   f'{scan_time} ms',
            'file_size':   f'{file_size_kb} KB',
            'filepath':    temp_path,
            'method':      scan_method,
            'is_pe':       is_pe_file,
            'vt_data':     vt_data,
            'md5':         md5_hash,
            'sha256':      sha256_hash,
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
        data     = request.get_json()
        action   = data.get('action')
        filepath = data.get('filepath')

        if not filepath:
            return jsonify({'error': 'No filepath provided'}), 400
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404

        if action == 'delete':
            os.remove(filepath)
            print(f"File deleted: {filepath}")
            return jsonify({'success': True})

        elif action == 'quarantine':
            filename        = os.path.basename(filepath)
            quarantine_path = os.path.join(QUARANTINE_DIR, filename)
            shutil.move(filepath, quarantine_path)
            print(f"File quarantined: {quarantine_path}")
            return jsonify({'success': True, 'quarantine_path': quarantine_path})

        else:
            return jsonify({'error': 'Invalid action'}), 400

    except PermissionError:
        return jsonify({'error': 'Permission denied - run as administrator'}), 403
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
        history        = load_history()
        total          = len(history)
        malicious      = len([h for h in history if h.get('prediction') == 'MALICIOUS'])
        benign         = total - malicious
        onnx_scans     = len([h for h in history if 'ONNX Model' in h.get('method', '')])
        vt_scans       = len([h for h in history if 'VirusTotal' in h.get('method', '')])
        fallback_scans = total - onnx_scans - vt_scans

        scan_times = []
        for h in history:
            try:
                scan_times.append(float(h.get('scan_time', '0').replace(' ms', '')))
            except:
                pass
        avg_scan_time = round(sum(scan_times) / len(scan_times), 2) if scan_times else 0
        last_scan     = history[0].get('timestamp', 'N/A') if history else 'N/A'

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
        data       = request.get_json()
        filepath   = data.get('filepath')
        prediction = data.get('prediction')

        if not filepath or not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404

        features = extract_features_from_file(filepath)
        if features is None:
            return jsonify({'error': 'Could not extract features'}), 400

        features_reduced = features[top_50_indices].reshape(1, -1)
        features_scaled  = scaler_r.transform(features_reduced).astype(np.float32)
        explanation      = explain_prediction(features_scaled, prediction)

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

        total      = len(history)
        malicious  = len([h for h in history if h.get('prediction') == 'MALICIOUS'])
        benign     = total - malicious
        onnx_scans = len([h for h in history if 'ONNX Model' in h.get('method', '')])
        vt_scans   = len([h for h in history if 'VirusTotal' in h.get('method', '')])

        scan_times = []
        for h in history:
            try:
                scan_times.append(float(h.get('scan_time', '0').replace(' ms', '')))
            except:
                pass
        avg_time = round(sum(scan_times) / len(scan_times), 2) if scan_times else 0

        buffer = io.BytesIO()
        doc    = SimpleDocTemplate(buffer, pagesize=A4,
                    rightMargin=2*cm, leftMargin=2*cm,
                    topMargin=2*cm, bottomMargin=2*cm)

        def add_metadata(canvas, doc):
            canvas.setTitle("RAXEN Threat Intelligence Report")
            canvas.setAuthor("RAXEN")
            canvas.setSubject("Malware Scan Report")

        elements = []
        styles   = getSampleStyleSheet()

        title_style    = ParagraphStyle('T',  parent=styles['Title'],  fontSize=22, textColor=colors.HexColor('#264f8c'), spaceAfter=6, alignment=TA_CENTER, fontName='Helvetica-Bold')
        subtitle_style = ParagraphStyle('S',  parent=styles['Normal'], fontSize=10, textColor=colors.HexColor('#6b7280'), spaceAfter=4, alignment=TA_CENTER)
        section_style  = ParagraphStyle('SC', parent=styles['Normal'], fontSize=12, textColor=colors.HexColor('#264f8c'), spaceBefore=16, spaceAfter=8, fontName='Helvetica-Bold')
        normal_style   = ParagraphStyle('N',  parent=styles['Normal'], fontSize=8,  textColor=colors.HexColor('#374151'), spaceAfter=4)

        elements.append(Paragraph('RAXEN', title_style))
        elements.append(Paragraph('Ransomware AI eXecution Engine and Neutralizer', subtitle_style))
        elements.append(Paragraph('Threat Intelligence Report', subtitle_style))
        elements.append(Paragraph(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', subtitle_style))
        elements.append(Spacer(1, 0.3*inch))
        elements.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#264f8c')))
        elements.append(Spacer(1, 0.2*inch))

        elements.append(Paragraph('1. Executive Summary', section_style))
        threat_rate = round((malicious / total * 100), 1) if total > 0 else 0
        summary_data = [
            ['Metric', 'Value', 'Status'],
            ['Total Files Scanned',   str(total),        'Complete'],
            ['Clean Files',           str(benign),       'Safe'],
            ['Threats Detected',      str(malicious),    'Alert' if malicious > 0 else 'Clear'],
            ['Threat Detection Rate', f'{threat_rate}%', 'High Risk' if threat_rate > 20 else 'Low Risk'],
            ['Average Scan Time',     f'{avg_time} ms',  'Optimal'],
            ['ONNX Model Scans (PE)', str(onnx_scans),   'Local Offline'],
            ['VirusTotal (Non-PE)',   str(vt_scans),     '70+ Engines'],
        ]
        summary_table = Table(summary_data, colWidths=[6*cm, 4*cm, 4*cm])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND',    (0,0),(-1,0),  colors.HexColor('#264f8c')),
            ('TEXTCOLOR',     (0,0),(-1,0),  colors.white),
            ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
            ('FONTSIZE',      (0,0),(-1,0),  9),
            ('ALIGN',         (0,0),(-1,0),  'CENTER'),
            ('FONTSIZE',      (0,1),(-1,-1), 9),
            ('FONTNAME',      (0,1),(0,-1),  'Helvetica-Bold'),
            ('ROWBACKGROUNDS',(0,1),(-1,-1), [colors.HexColor('#f8fafc'), colors.white]),
            ('ALIGN',         (1,1),(-1,-1), 'CENTER'),
            ('TEXTCOLOR',     (2,3),(2,3),   colors.HexColor('#b3372f') if malicious > 0 else colors.HexColor('#2f7d57')),
            ('FONTNAME',      (2,3),(2,3),   'Helvetica-Bold'),
            ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#e5e7eb')),
            ('TOPPADDING',    (0,0),(-1,-1), 6),
            ('BOTTOMPADDING', (0,0),(-1,-1), 6),
            ('LEFTPADDING',   (0,0),(-1,-1), 8),
        ]))
        elements.append(summary_table)
        elements.append(Spacer(1, 0.2*inch))

        elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#e5e7eb')))
        elements.append(Paragraph('2. Threat Analysis', section_style))

        threat_files = [h for h in history if h.get('prediction') == 'MALICIOUS']
        if malicious > 0:
            elements.append(Paragraph(
                f'Critical: {malicious} malicious file(s) detected. Immediate remediation recommended.',
                ParagraphStyle('A', parent=normal_style, textColor=colors.HexColor('#b3372f'), fontName='Helvetica-Bold', fontSize=10)
            ))
            elements.append(Spacer(1, 0.1*inch))
            threat_data = [['#', 'File Name', 'Confidence', 'Method', 'Size', 'Detected At']]
            for i, h in enumerate(threat_files[:20], 1):
                conf = str(h.get('confidence', '--')) + ('%' if h.get('confidence') is not None else '')
                threat_data.append([str(i), h.get('filename', 'N/A')[:30], conf, h.get('method', 'N/A')[:18], h.get('file_size', 'N/A'), h.get('timestamp', 'N/A')])
            threat_table = Table(threat_data, colWidths=[0.8*cm, 5*cm, 2*cm, 3.5*cm, 2*cm, 4*cm])
            threat_table.setStyle(TableStyle([
                ('BACKGROUND',    (0,0),(-1,0),  colors.HexColor('#b3372f')),
                ('TEXTCOLOR',     (0,0),(-1,0),  colors.white),
                ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
                ('FONTSIZE',      (0,0),(-1,-1), 8),
                ('ROWBACKGROUNDS',(0,1),(-1,-1), [colors.HexColor('#fef2f2'), colors.white]),
                ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#e5e7eb')),
                ('TOPPADDING',    (0,0),(-1,-1), 5),
                ('BOTTOMPADDING', (0,0),(-1,-1), 5),
                ('LEFTPADDING',   (0,0),(-1,-1), 6),
            ]))
            elements.append(threat_table)
        else:
            elements.append(Paragraph('No threats detected. System appears clean.',
                ParagraphStyle('SF', parent=normal_style, textColor=colors.HexColor('#2f7d57'), fontName='Helvetica-Bold', fontSize=10)))

        elements.append(Spacer(1, 0.2*inch))
        elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#e5e7eb')))
        elements.append(Paragraph('3. Clean Files Log', section_style))

        clean_files = [h for h in history if h.get('prediction') == 'BENIGN']
        if clean_files:
            clean_data = [['#', 'File Name', 'Confidence', 'Method', 'Size', 'Scanned At']]
            for i, h in enumerate(clean_files[:20], 1):
                conf = str(h.get('confidence', '--')) + ('%' if h.get('confidence') is not None else '')
                clean_data.append([str(i), h.get('filename', 'N/A')[:30], conf, h.get('method', 'N/A')[:18], h.get('file_size', 'N/A'), h.get('timestamp', 'N/A')])
            clean_table = Table(clean_data, colWidths=[0.8*cm, 5*cm, 2*cm, 3.5*cm, 2*cm, 4*cm])
            clean_table.setStyle(TableStyle([
                ('BACKGROUND',    (0,0),(-1,0),  colors.HexColor('#264f8c')),
                ('TEXTCOLOR',     (0,0),(-1,0),  colors.white),
                ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
                ('FONTSIZE',      (0,0),(-1,-1), 8),
                ('ROWBACKGROUNDS',(0,1),(-1,-1), [colors.HexColor('#f0fdf4'), colors.white]),
                ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#e5e7eb')),
                ('TOPPADDING',    (0,0),(-1,-1), 5),
                ('BOTTOMPADDING', (0,0),(-1,-1), 5),
                ('LEFTPADDING',   (0,0),(-1,-1), 6),
            ]))
            elements.append(clean_table)
        else:
            elements.append(Paragraph('No clean files recorded.', normal_style))

        elements.append(Spacer(1, 0.2*inch))
        elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#e5e7eb')))
        elements.append(Paragraph('4. System Information', section_style))

        sys_data = [
            ['Component', 'Details'],
            ['System',    'RAXEN -- Ransomware AI eXecution Engine and Neutralizer'],
            ['PE',        'XGBoost ONNX Model (Local, Offline)'],
            ['Non-PE',    'VirusTotal API v3 (70+ Engines)'],
            ['XAI',       'SHAP (SHapley Additive exPlanations)'],
            ['Accuracy',  '93.29% (F1: 91.37%)'],
            ['Features',  '50 of 522'],
            ['Model',     '649 KB ONNX'],
            ['Inference', '0.04 ms per file'],
            ['Dataset',   'EMBER 2018 -- 166,051 samples'],
            ['Version',   'RAXEN v2.0 Research Edition'],
        ]
        sys_table = Table(sys_data, colWidths=[4*cm, 13*cm])
        sys_table.setStyle(TableStyle([
            ('BACKGROUND',    (0,0),(-1,0),  colors.HexColor('#1e293b')),
            ('TEXTCOLOR',     (0,0),(-1,0),  colors.white),
            ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
            ('FONTNAME',      (0,1),(0,-1),  'Helvetica-Bold'),
            ('FONTSIZE',      (0,0),(-1,-1), 8),
            ('ROWBACKGROUNDS',(0,1),(-1,-1), [colors.HexColor('#f8fafc'), colors.white]),
            ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#e5e7eb')),
            ('TOPPADDING',    (0,0),(-1,-1), 6),
            ('BOTTOMPADDING', (0,0),(-1,-1), 6),
            ('LEFTPADDING',   (0,0),(-1,-1), 8),
        ]))
        elements.append(sys_table)
        elements.append(Spacer(1, 0.3*inch))
        elements.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#264f8c')))
        elements.append(Spacer(1, 0.1*inch))
        elements.append(Paragraph(
            'CONFIDENTIAL -- Generated by RAXEN v2.0 Research Edition',
            ParagraphStyle('F', parent=normal_style, alignment=TA_CENTER, textColor=colors.HexColor('#9ca3af'), fontSize=8)
        ))

        doc.build(elements, onFirstPage=add_metadata, onLaterPages=add_metadata)
        buffer.seek(0)

        return send_file(buffer, mimetype='application/pdf', as_attachment=True,
            download_name=f'RAXEN_Report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf')

    except Exception as e:
        print(f"Report error: {e}")
        return jsonify({'error': str(e)}), 500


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
    print("=" * 50)
    print("  RAXEN -- Ransomware Detection Platform v2.0")
    print("  http://127.0.0.1:5000")
    print("=" * 50)
    app.run(host='0.0.0.0', port=5000, debug=False)