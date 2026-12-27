# VirusTotal Integration Module 
# This module provides functions to scan files using the VirusTotal API.
import requests
import time
import os
import hashlib
from dotenv import load_dotenv

# Load .env from parent directory (LW-AIBRDM folder)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE_DIR, '.env')
load_dotenv(ENV_PATH)
VT_API_KEY = os.getenv('VIRUSTOTAL_API_KEY')
print(f"VT API Key loaded: {bool(VT_API_KEY)}")
VT_BASE_URL = 'https://www.virustotal.com/api/v3'

HEADERS = {
    'x-apikey': VT_API_KEY
}


def get_file_hash(filepath):
    """Calculate SHA256 hash of file"""
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def check_existing_report(file_hash):
    """Check if file hash already exists in VirusTotal database"""
    try:
        url = f'{VT_BASE_URL}/files/{file_hash}'
        response = requests.get(url, headers=HEADERS, timeout=30)

        if response.status_code == 200:
            data = response.json()
            return parse_vt_result(data)
        elif response.status_code == 404:
            return None  # File not in database
        else:
            print(f"VT hash check error: {response.status_code}")
            return None

    except Exception as e:
        print(f"VT hash check exception: {e}")
        return None


def upload_and_scan(filepath):
    """Upload file to VirusTotal and get scan results"""
    try:
        # Check file size - VT free tier limit is 32MB
        file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
        if file_size_mb > 32:
            print(f"File too large for VT free tier: {file_size_mb:.1f}MB (max 32MB)")
            return None

        # Upload file
        print(f"Uploading to VirusTotal: {os.path.basename(filepath)}")
        url = f'{VT_BASE_URL}/files'

        with open(filepath, 'rb') as f:
            files = {'file': (os.path.basename(filepath), f)}
            response = requests.post(
                url,
                headers=HEADERS,
                files=files,
                timeout=60
            )

        if response.status_code != 200:
            print(f"VT upload error: {response.status_code} — {response.text}")
            return None

        data = response.json()
        analysis_id = data.get('data', {}).get('id')

        if not analysis_id:
            print("VT upload failed - No analysis ID returned")
            return None

        print(f"Upload successful - Analysis ID: {analysis_id}")

        # Poll for results
        return poll_analysis(analysis_id)

    except Exception as e:
        print(f"VT upload exception: {e}")
        return None


def poll_analysis(analysis_id):
    """Poll VirusTotal until analysis is complete"""
    url = f'{VT_BASE_URL}/analyses/{analysis_id}'
    max_attempts = 15
    wait_seconds = 10

    for attempt in range(max_attempts):
        try:
            print(f"Polling VT results - Attempt {attempt + 1}/{max_attempts}")
            response = requests.get(url, headers=HEADERS, timeout=30)

            if response.status_code != 200:
                print(f"VT poll error: {response.status_code}")
                time.sleep(wait_seconds)
                continue

            data = response.json()
            status = data.get('data', {}).get('attributes', {}).get('status')

            if status == 'completed':
                print("VT analysis complete!")
                return parse_analysis_result(data)

            elif status in ('queued', 'in-progress'):
                print(f"VT status: {status} - waiting {wait_seconds} sec")
                time.sleep(wait_seconds)

            else:
                print(f"VT unexpected status: {status}")
                time.sleep(wait_seconds)

        except Exception as e:
            print(f"VT poll exception: {e}")
            time.sleep(wait_seconds)

    print("VT polling timeout - Max attempts reached")
    return None


def parse_vt_result(data):
    """Parse VirusTotal file report result"""
    try:
        attrs = data.get('data', {}).get('attributes', {})
        stats = attrs.get('last_analysis_stats', {})

        malicious  = stats.get('malicious', 0)
        suspicious = stats.get('suspicious', 0)
        undetected = stats.get('undetected', 0)
        total      = malicious + suspicious + undetected + stats.get('harmless', 0)

        # Get top detections
        results    = attrs.get('last_analysis_results', {})
        detections = [
            engine for engine, result in results.items()
            if result.get('category') in ('malicious', 'suspicious')
        ][:5]  # Top 5 engines that detected it

        prediction = 'MALICIOUS' if malicious > 0 or suspicious > 2 else 'BENIGN'
        confidence = round(((malicious + suspicious) / total * 100), 1) if total > 0 else 0

        return {
            'prediction':  prediction,
            'confidence':  confidence,
            'malicious':   malicious,
            'suspicious':  suspicious,
            'undetected':  undetected,
            'total':       total,
            'detections':  detections,
            'source':      'VirusTotal',
            'cached':      True
        }

    except Exception as e:
        print(f"VT parse result error: {e}")
        return None


def parse_analysis_result(data):
    """Parse VirusTotal analysis result"""
    try:
        attrs = data.get('data', {}).get('attributes', {})
        stats = attrs.get('stats', {})

        malicious  = stats.get('malicious', 0)
        suspicious = stats.get('suspicious', 0)
        undetected = stats.get('undetected', 0)
        total      = malicious + suspicious + undetected + stats.get('harmless', 0)

        results    = attrs.get('results', {})
        detections = [
            engine for engine, result in results.items()
            if result.get('category') in ('malicious', 'suspicious')
        ][:5]

        prediction = 'MALICIOUS' if malicious > 0 or suspicious > 2 else 'BENIGN'
        confidence = round(((malicious + suspicious) / total * 100), 1) if total > 0 else 0

        return {
            'prediction':  prediction,
            'confidence':  confidence,
            'malicious':   malicious,
            'suspicious':  suspicious,
            'undetected':  undetected,
            'total':       total,
            'detections':  detections,
            'source':      'VirusTotal',
            'cached':      False
        }

    except Exception as e:
        print(f"VT parse analysis error: {e}")
        return None


def scan_file_virustotal(filepath):
    """
    Main function - scan any file using VirusTotal
    1. Calculate file hash
    2. Check if hash already in VT database (saves API quota)
    3. If not found - upload and scan
    4. Return structured result
    """
    try:
        print(f"\nVirusTotal scan: {os.path.basename(filepath)}")

        # Step 1 - Get file hash
        file_hash = get_file_hash(filepath)
        print(f"File hash: {file_hash}")

        # Step 2 - Check existing report first (saves API quota)
        result = check_existing_report(file_hash)

        if result:
            print(f"Found existing VT report - {result['prediction']}")
            result['cached'] = True
            return result

        # Step 3 - Upload and scan (new file)
        print("File not in VT database - Uploading for scan!")
        result = upload_and_scan(filepath)

        if result:
            print(f"VT scan complete - {result['prediction']}")
            return result

        # Step 4 - If VT fails return None
        print("VT scan failed - returning None")
        return None

    except Exception as e:
        print(f"VT scan error: {e}")
        return None