# SHAP explainer for ransomware detection model
# Explains WHY a file was flagged as malicious
# Shows top features that contributed to detection

import shap
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Load model and scaler
try:
    model = joblib.load(os.path.join(MODELS_DIR, 'xgboost_tuned_final.pkl'))
    scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler_reduced.pkl'))
    top_50_indices = np.load(os.path.join(MODELS_DIR, 'top_50_indices.npy'))
    explainer = shap.TreeExplainer(model)
    print("SHAP explainer loaded!")
except Exception as e:
    print(f"SHAP load error: {e}")
    model = None
    explainer = None


def get_feature_name(index):
    """Get human readable feature name from index"""
    original_idx = top_50_indices[index]
    if original_idx < 256:
        return f"byte_{original_idx}_histogram"
    elif original_idx < 512:
        return f"byte_{original_idx - 256}_entropy"
    else:
        pe_features = [
            'file_size', 'virtual_size', 'has_debug',
            'exports', 'imports', 'has_relocations',
            'has_resources', 'has_signature', 'has_tls', 'symbols'
        ]
        pe_idx = original_idx - 512
        if pe_idx < len(pe_features):
            return pe_features[pe_idx]
        return f"feature_{original_idx}"


def get_friendly_name(feature_name):
    """Convert technical name to human readable explanation"""
    if 'histogram' in feature_name:
        byte_val = int(feature_name.split('_')[1])
        if 32 <= byte_val <= 126:
            return f"Frequency of printable char '{chr(byte_val)}' (byte {byte_val})"
        elif byte_val == 0:
            return "Null byte frequency (byte 0)"
        elif byte_val > 127:
            return f"High byte frequency (byte {byte_val}) — indicates binary/encrypted content"
        else:
            return f"Control character frequency (byte {byte_val})"
    elif 'entropy' in feature_name:
        byte_val = int(feature_name.split('_')[1])
        return f"Byte entropy pattern at position {byte_val}"
    elif feature_name == 'file_size':
        return "File size — unusually small/large files are suspicious"
    elif feature_name == 'virtual_size':
        return "Virtual memory size - large gaps indicate packing"
    elif feature_name == 'has_debug':
        return "Debug information present - legitimate software usually has this"
    elif feature_name == 'exports':
        return "Number of exported functions"
    elif feature_name == 'imports':
        return "Number of imported functions - ransomware uses few imports"
    elif feature_name == 'has_relocations':
        return "Has relocation table - indicates legitimate PE structure"
    elif feature_name == 'has_resources':
        return "Has resource section - UI elements, icons etc."
    elif feature_name == 'has_signature':
        return "Digital signature - signed files are usually legitimate"
    elif feature_name == 'has_tls':
        return "Has TLS callbacks - can indicate suspicious behavior"
    elif feature_name == 'symbols':
        return "Debug symbol count"
    return feature_name


def explain_prediction(features_scaled, prediction_label):
    """
    Generate SHAP explanation for a prediction.
    Returns top features with their contributions.
    """
    if explainer is None or features_scaled is None:
        return None

    try:
        # Calculate SHAP values
        shap_values = explainer.shap_values(features_scaled)

        # For binary classification get values for predicted class
        if isinstance(shap_values, list):
            if prediction_label == 'MALICIOUS':
                values = shap_values[1][0]
            else:
                values = shap_values[0][0]
        else:
            values = shap_values[0]

        # Get top 10 most important features
        feature_importance = []
        for i, val in enumerate(values):
            feature_name = get_feature_name(i)
            friendly_name = get_friendly_name(feature_name)
            feature_value = float(features_scaled[0][i])

            feature_importance.append({
                'feature': feature_name,
                'friendly_name': friendly_name,
                'shap_value': float(val),
                'abs_value': abs(float(val)),
                'feature_value': round(feature_value, 4),
                'direction': 'increases_risk' if val > 0 else 'decreases_risk'
            })

        # Sort by absolute SHAP value
        feature_importance.sort(key=lambda x: x['abs_value'], reverse=True)
        top_features = feature_importance[:10]

        # Calculate total positive and negative contributions
        total_positive = sum(f['shap_value'] for f in feature_importance if f['shap_value'] > 0)
        total_negative = sum(f['shap_value'] for f in feature_importance if f['shap_value'] < 0)

        return {
            'top_features': top_features,
            'total_positive': round(total_positive, 4),
            'total_negative': round(total_negative, 4),
            'prediction': prediction_label,
            'feature_count': len(values)
        }

    except Exception as e:
        print(f"SHAP explanation error: {e}")
        return None