# YARA-based file scanner
# Offline rule-based detection for any file type
# Industry standard used by VirusTotal, CrowdStrike, Kaspersky

import os
import yara

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'yara_rules.yar')

# Load YARA rules once at startup
try:
    YARA_RULES = yara.compile(filepath=RULES_PATH)
    print(f"YARA rules loaded from: {RULES_PATH}")
except Exception as e:
    YARA_RULES = None
    print(f"YARA rules load error: {e}")


def scan_with_yara(filepath):
    """
    Scan any file using YARA rules.
    Returns dict with prediction, matches, severity.
    """
    if YARA_RULES is None:
        return None

    try:
        matches = YARA_RULES.match(filepath, timeout=30)

        if not matches:
            return {
                'prediction': 'BENIGN',
                'matches': [],
                'severity': 'NONE',
                'rules_hit': 0,
                'details': 'No malicious patterns detected'
            }

        # Get highest severity
        severities = []
        rule_names = []
        for match in matches:
            rule_names.append(match.rule)
            sev = match.meta.get('severity', 'MEDIUM')
            severities.append(sev)

        # Priority: CRITICAL > HIGH > MEDIUM
        if 'CRITICAL' in severities:
            final_severity = 'CRITICAL'
        elif 'HIGH' in severities:
            final_severity = 'HIGH'
        else:
            final_severity = 'MEDIUM'

        details = f"Rules matched: {', '.join(rule_names)}"

        return {
            'prediction': 'MALICIOUS',
            'matches': rule_names,
            'severity': final_severity,
            'rules_hit': len(matches),
            'details': details
        }

    except yara.TimeoutError:
        print(f"YARA timeout on: {filepath}")
        return None
    except Exception as e:
        print(f"YARA scan error: {e}")
        return None