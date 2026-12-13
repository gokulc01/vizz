"""Layer 2: Digital signal processing (Pure Functions / Stateful Filters)."""

from __future__ import annotations

from vizz.dsp.fft import FFTProcessor
from vizz.dsp.metrics import AudioMetrics, AudioMetricsProcessor
from vizz.dsp.smoothing import AutoScaler, SpectrumSmoother
from vizz.dsp.waveform import VectorscopeProcessor, WaveformProcessor

__all__ = [
    "AudioMetrics",
    "AudioMetricsProcessor",
    "AutoScaler",
    "FFTProcessor",
    "SpectrumSmoother",
    "VectorscopeProcessor",
    "WaveformProcessor",
]
