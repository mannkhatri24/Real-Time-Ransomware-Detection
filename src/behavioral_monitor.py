# Behavioral Detection Module 
# Monitors system behavior in real time
# Detects ransomware activity regardless of file type

import psutil
import os
import time
import json
import threading
from datetime import datetime
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import collections

# Configurable paths to monitor for ransomware activity
MONITOR_PATHS = [
    os.path.expanduser("~/Desktop"),
    os.path.expanduser("~/Documents"),
    os.path.expanduser("~/Downloads"),
    os.path.expanduser("~/Pictures"),
]

# Known ransomware file extensions added after encryption
RANSOMWARE_EXTENSIONS = {
    '.encrypted', '.locked', '.crypto', '.crypt',
    '.enc', '.xxx', '.zzz', '.aaa', '.abc',
    '.locky', '.cerber', '.zepto', '.thor',
    '.pay2decrypt', '.encrypted', '.ransomed'
}

# Suspicious process names
SUSPICIOUS_PROCESSES = {
    'vssadmin', 'bcdedit', 'wbadmin',
    'cipher', 'sdelete', 'format'
}

# Thresholds
FILE_CHANGE_THRESHOLD = 10   # files changed in short time = suspicious
ENCRYPTION_RATE_THRESHOLD = 5  # files encrypted per second = suspicious
MONITOR_WINDOW = 10          # seconds to monitor activity

class BehavioralMonitor:
    def __init__(self):
        self.alerts = []
        self.file_events = collections.deque(maxlen=1000)
        self.encrypted_files = []
        self.renamed_files = []
        self.deleted_files = []
        self.suspicious_processes = []
        self.is_monitoring = False
        self.observer = None
        self.risk_score = 0.0
        self.threat_level = 'SAFE'
        self.lock = threading.Lock()

    def start(self):
        """Start behavioral monitoring"""
        self.is_monitoring = True
        self.alerts = []
        self.file_events.clear()
        self.encrypted_files = []
        self.renamed_files = []
        self.deleted_files = []
        self.suspicious_processes = []
        self.risk_score = 0.0
        self.threat_level = 'SAFE'

        # Start file system watcher
        event_handler = RansomwareFileHandler(self)
        self.observer = Observer()

        for path in MONITOR_PATHS:
            if os.path.exists(path):
                self.observer.schedule(event_handler, path, recursive=True)
                print(f"Monitoring: {path}")

        self.observer.start()

        # Start process monitor in background thread
        self.process_thread = threading.Thread(
            target=self._monitor_processes,
            daemon=True
        )
        self.process_thread.start()

        print("Behavioral monitor started!")

    def stop(self):
        """Stop behavioral monitoring"""
        self.is_monitoring = False
        if self.observer:
            self.observer.stop()
            self.observer.join()
        print("Behavioral monitor stopped!")

    def _monitor_processes(self):
        """Monitor running processes for suspicious activity"""
        while self.is_monitoring:
            try:
                for proc in psutil.process_iter(['name', 'cmdline', 'pid']):
                    try:
                        proc_name = proc.info['name'].lower()

                        # Check for suspicious processes
                        for susp in SUSPICIOUS_PROCESSES:
                            if susp in proc_name:
                                alert = {
                                    'type': 'SUSPICIOUS_PROCESS',
                                    'severity': 'HIGH',
                                    'message': f'Suspicious process detected: {proc.info["name"]} (PID: {proc.info["pid"]})',
                                    'timestamp': datetime.now().strftime('%H:%M:%S')
                                }
                                with self.lock:
                                    if alert not in self.alerts:
                                        self.alerts.append(alert)
                                        self.suspicious_processes.append(proc.info['name'])
                                        print(f"ALERT: {alert['message']}")

                        # Check for vssadmin delete shadows (ransomware deletes backups)
                        cmdline = proc.info.get('cmdline', [])
                        if cmdline and 'vssadmin' in ' '.join(cmdline).lower():
                            if 'delete' in ' '.join(cmdline).lower():
                                alert = {
                                    'type': 'SHADOW_COPY_DELETION',
                                    'severity': 'CRITICAL',
                                    'message': 'Shadow copy deletion attempt detected! This is a core ransomware behavior.',
                                    'timestamp': datetime.now().strftime('%H:%M:%S')
                                }
                                with self.lock:
                                    self.alerts.append(alert)
                                    print(f"CRITICAL ALERT: {alert['message']}")

                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue

                # Check CPU and disk usage spikes
                cpu_percent = psutil.cpu_percent(interval=1)
                disk_io = psutil.disk_io_counters()

                if cpu_percent > 85:
                    alert = {
                        'type': 'HIGH_CPU',
                        'severity': 'MEDIUM',
                        'message': f'Abnormally high CPU usage: {cpu_percent}% — possible encryption activity',
                        'timestamp': datetime.now().strftime('%H:%M:%S')
                    }
                    with self.lock:
                        # Only add if not already there
                        if not any(a['type'] == 'HIGH_CPU' for a in self.alerts):
                            self.alerts.append(alert)

                time.sleep(2)

            except Exception as e:
                print(f"Process monitor error: {e}")
                time.sleep(2)

    def add_file_event(self, event_type, filepath):
        """Record file system event"""
        event = {
            'type': event_type,
            'path': filepath,
            'timestamp': time.time(),
            'time_str': datetime.now().strftime('%H:%M:%S')
        }

        with self.lock:
            self.file_events.append(event)

            # Check for ransomware extensions
            ext = os.path.splitext(filepath)[1].lower()
            if ext in RANSOMWARE_EXTENSIONS:
                self.encrypted_files.append(filepath)
                alert = {
                    'type': 'RANSOMWARE_EXTENSION',
                    'severity': 'CRITICAL',
                    'message': f'File with ransomware extension detected: {os.path.basename(filepath)}',
                    'timestamp': datetime.now().strftime('%H:%M:%S')
                }
                self.alerts.append(alert)
                print(f"CRITICAL: {alert['message']}")

            # Track renames and deletions
            if event_type == 'RENAMED':
                self.renamed_files.append(filepath)
            elif event_type == 'DELETED':
                self.deleted_files.append(filepath)

            # Check rapid file changes (mass encryption pattern)
            recent_time = time.time() - MONITOR_WINDOW
            recent_events = [e for e in self.file_events if e['timestamp'] > recent_time]
            recent_modifications = [e for e in recent_events if e['type'] in ['MODIFIED', 'CREATED']]

            if len(recent_modifications) > FILE_CHANGE_THRESHOLD:
                alert = {
                    'type': 'MASS_FILE_CHANGES',
                    'severity': 'HIGH',
                    'message': f'{len(recent_modifications)} file changes detected in {MONITOR_WINDOW}s — possible mass encryption!',
                    'timestamp': datetime.now().strftime('%H:%M:%S')
                }
                if not any(a['type'] == 'MASS_FILE_CHANGES' for a in self.alerts):
                    self.alerts.append(alert)
                    print(f"ALERT: {alert['message']}")

        self.update_risk_score()

    def update_risk_score(self):
        """Calculate overall risk score based on all behaviors"""
        score = 0.0

        with self.lock:
            # Ransomware extensions found — very high risk
            if len(self.encrypted_files) > 0:
                score += min(len(self.encrypted_files) * 0.3, 0.6)

            # Mass file changes — high risk
            recent_time = time.time() - MONITOR_WINDOW
            recent_events = [e for e in self.file_events if e['timestamp'] > recent_time]
            if len(recent_events) > FILE_CHANGE_THRESHOLD:
                score += 0.3

            # Suspicious processes — high risk
            if len(self.suspicious_processes) > 0:
                score += min(len(self.suspicious_processes) * 0.2, 0.4)

            # Mass renames — medium risk
            if len(self.renamed_files) > 5:
                score += 0.2

            # Critical alerts
            critical_alerts = [a for a in self.alerts if a.get('severity') == 'CRITICAL']
            if critical_alerts:
                score += 0.4

            # Cap at 1.0
            self.risk_score = min(score, 1.0)

            # Set threat level
            if self.risk_score >= 0.7:
                self.threat_level = 'CRITICAL'
            elif self.risk_score >= 0.4:
                self.threat_level = 'HIGH'
            elif self.risk_score >= 0.2:
                self.threat_level = 'MEDIUM'
            else:
                self.threat_level = 'SAFE'

    def get_status(self):
        """Get current monitoring status"""
        with self.lock:
            recent_time = time.time() - MONITOR_WINDOW
            recent_events = [e for e in self.file_events if e['timestamp'] > recent_time]

            return {
                'is_monitoring': self.is_monitoring,
                'threat_level': self.threat_level,
                'risk_score': round(self.risk_score * 100, 1),
                'alerts': self.alerts[-10:],  # Last 10 alerts
                'stats': {
                    'total_file_events': len(self.file_events),
                    'recent_file_events': len(recent_events),
                    'encrypted_files': len(self.encrypted_files),
                    'renamed_files': len(self.renamed_files),
                    'deleted_files': len(self.deleted_files),
                    'suspicious_processes': len(self.suspicious_processes)
                },
                'monitored_paths': [p for p in MONITOR_PATHS if os.path.exists(p)],
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }


class RansomwareFileHandler(FileSystemEventHandler):
    """Watches file system for ransomware-like behavior"""

    def __init__(self, monitor):
        self.monitor = monitor

    def on_modified(self, event):
        if not event.is_directory:
            self.monitor.add_file_event('MODIFIED', event.src_path)

    def on_created(self, event):
        if not event.is_directory:
            self.monitor.add_file_event('CREATED', event.src_path)

    def on_deleted(self, event):
        if not event.is_directory:
            self.monitor.add_file_event('DELETED', event.src_path)

    def on_moved(self, event):
        if not event.is_directory:
            self.monitor.add_file_event('RENAMED', event.dest_path)


# Global monitor instance
monitor = BehavioralMonitor()