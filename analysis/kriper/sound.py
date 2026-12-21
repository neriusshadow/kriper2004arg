"""Сверка звука «0 0» с «серией 666». Аргументы: две дорожки Opus, ffmpeg."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sample_rate = 8000
ff = sys.argv[3] if len(sys.argv) > 3 else 'ffmpeg'


def decode(path):
    raw = subprocess.check_output([ff, '-v', 'error', '-i', path, '-vn',
                                   '-ar', str(sample_rate), '-ac', '2', '-f', 'f32le', '-'])
    return np.frombuffer(raw, '<f4').reshape(-1, 2).astype(float).mean(1)


first = decode(sys.argv[1])
series = np.diff(decode(sys.argv[2]))
size = 1 << (len(series) + sample_rate - 1).bit_length()
spectrum = np.fft.rfft(series, size)
energy = np.r_[0, np.cumsum(series**2)]
norm = np.sqrt(np.maximum(0, energy[sample_rate:] - energy[:-sample_rate]))
valid = norm >= .001 * np.sqrt(sample_rate)
rows = []
for t in (25.35, 74, 94.35, *range(130, 142)):
    start = round(t * sample_rate)
    segment = np.diff(first[start:start + sample_rate + 1])
    assert len(segment) == sample_rate
    cross = np.fft.irfft(spectrum * np.conj(np.fft.rfft(segment, size)), size)[:len(norm)]
    coef = np.zeros_like(cross)
    coef[valid] = cross[valid] / (np.linalg.norm(segment) * norm[valid])
    peak = int(np.argmax(abs(coef)))
    rows.append(dict(first_s=t, series_s=peak/sample_rate, correlation=round(float(coef[peak]), 6)))

text = json.dumps(rows, indent=2)
print(text)
Path(__file__).with_suffix('.json').write_text(text + '\n', encoding='utf-8')
