# Real-Time Notifier Module for tool
# Desktop popup alerts when threat detected

import os
import threading

def send_notification(title, message, threat_level='HIGH'):
    """Send desktop notification in background thread"""
    def _notify():
        try:
            from plyer import notification
            # Icon based on threat level
            notification.notify(
                title=title,
                message=message,
                app_name='RAXEN',
                timeout=8
            )
        except Exception as e:
            print(f"Notification error: {e}")

    thread = threading.Thread(target=_notify, daemon=True)
    thread.start()


def notify_threat_detected(filename, method, vt_engines=None):
    """Send alert when malicious file detected"""
    if vt_engines:
        msg = f"THREAT: {filename}\nDetected by {vt_engines} engines\nMethod: {method}"
    else:
        msg = f"THREAT: {filename}\nRansomware signature detected!\nMethod: {method}"

    send_notification(
        title="RAXEN - THREAT DETECTED",
        message=msg,
        threat_level='CRITICAL'
    )
    print(f"Desktop notification sent: {filename}")


def notify_scan_complete(filename, result):
    """Send notification when scan completes"""
    if result == 'BENIGN':
        send_notification(
            title="RAXEN - Scan Complete",
            message=f"File CLEAN: {filename}\nNo threats detected."
        )
    else:
        notify_threat_detected(filename, "Detection Engine")