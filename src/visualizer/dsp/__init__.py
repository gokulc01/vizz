"""Layer 2: Digital signal processing (Pure Functions / Stateful Filters)."""

from __future__ import annotations

from visualizer.dsp.fft import FFTProcessor
from visualizer.dsp.metrics import AudioMetrics, AudioMetricsProcessor
from visualizer.dsp.smoothing import SpectrumSmoother
from visualizer.dsp.waveform import VectorscopeProcessor, WaveformProcessor

__all__ = [
    "AudioMetrics",
    "AudioMetricsProcessor",
    "FFTProcessor",
    "SpectrumSmoother",
    "VectorscopeProcessor",
    "WaveformProcessor",
]
