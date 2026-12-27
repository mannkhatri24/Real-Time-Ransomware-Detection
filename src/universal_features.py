# Universal Feature Extractor v2
# Works for ANY file type using byte-level analysis only

import numpy as np
import math
import os

def extract_universal_features(filepath):
    """
    Extract 271 features from any file type.
    Feature breakdown:
    - 256 byte histogram features
    - 8 statistical features  
    - 7 ratio features
    Total: 271 features
    """
    try:
        with open(filepath, 'rb') as f:
            data = f.read()

        if len(data) == 0:
            return np.zeros(271, dtype=np.float32)

        total_bytes = len(data)

        # 1. Byte histogram (256 features)
        histogram = [0] * 256
        for byte in data:
            histogram[byte] += 1
        histogram = [h / total_bytes for h in histogram]

        # 2. Statistical features (8 features)
        entropy = 0
        for h in histogram:
            if h > 0:
                entropy -= h * math.log2(h)

        mean_byte = sum(i * histogram[i] for i in range(256))
        variance = sum(histogram[i] * ((i - mean_byte) ** 2) for i in range(256))
        std_byte = math.sqrt(variance)
        mode_byte = histogram.index(max(histogram))

        # Header entropy (first 1024 bytes)
        header = data[:1024]
        header_hist = [0] * 256
        for byte in header:
            header_hist[byte] += 1
        hl = len(header)
        header_ent = 0
        if hl > 0:
            for c in header_hist:
                if c > 0:
                    p = c / hl
                    header_ent -= p * math.log2(p)

        # Tail entropy (last 1024 bytes)
        tail = data[-1024:]
        tail_hist = [0] * 256
        for byte in tail:
            tail_hist[byte] += 1
        tl = len(tail)
        tail_ent = 0
        if tl > 0:
            for c in tail_hist:
                if c > 0:
                    p = c / tl
                    tail_ent -= p * math.log2(p)

        log_size = math.log1p(total_bytes)
        unique_bytes = sum(1 for h in histogram if h > 0)

        statistical = [
            entropy / 8.0,
            mean_byte / 255.0,
            std_byte / 127.5,
            mode_byte / 255.0,
            header_ent / 8.0,
            tail_ent / 8.0,
            log_size / 25.0,
            unique_bytes / 256.0
        ]

        # 3. Ratio features (7 features)
        printable = sum(histogram[i] for i in range(32, 127))
        null_ratio = histogram[0]
        high_byte_ratio = sum(histogram[i] for i in range(128, 256))
        low_ascii_ratio = sum(histogram[i] for i in range(1, 32))
        alpha_ratio = sum(histogram[i] for i in list(range(48, 58)) +
                              list(range(65, 91)) + list(range(97, 123)))
        whitespace_ratio = sum(histogram[i] for i in [9, 10, 13, 32])
        symbol_ratio = sum(histogram[i] for i in list(range(33, 48)) +
                              list(range(58, 65)) + list(range(91, 97)) +
                              list(range(123, 127)))

        ratios = [
            printable,
            null_ratio,
            high_byte_ratio,
            low_ascii_ratio,
            alpha_ratio,
            whitespace_ratio,
            symbol_ratio
        ]

        features = np.array(histogram + statistical + ratios, dtype=np.float32)
        return features

    except Exception as e:
        print(f"Universal feature extraction error: {e}")
        return np.zeros(271, dtype=np.float32)