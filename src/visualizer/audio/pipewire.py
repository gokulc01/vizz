"""PipeWire and PulseAudio loopback stereo capture via pw-record / parec."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from visualizer.audio.base import AudioBackendError, AudioSource
from visualizer.audio.mock import MockAudioSource


class SubprocessPCMSource:
    """Base class for subprocess-based float32le PCM audio capture."""

    def __init__(
        self,
        *,
        backend_name: str,
        command: list[str],
        sample_rate: int = 48_000,
        channels: int = 2,
    ) -> None:
        self._name = backend_name
        self._command = command
        self._sample_rate = sample_rate
        self._channels = channels
        self._proc: subprocess.Popen[bytes] | None = None
        self._bytes_per_frame = 4 * channels

    @property
    def name(self) -> str:
        return self._name

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def channels(self) -> int:
        return self._channels

    def start(self) -> None:
        """Spawn the capture subprocess."""
        if self._proc is not None:
            return
        try:
            self._proc = subprocess.Popen(
                self._command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError as exc:
            raise AudioBackendError(
                f"Failed to start {self._name} ({self._command[0]}): {exc}"
            ) from exc

    def read(self, num_samples: int) -> NDArray[np.float32]:
        """Read ``num_samples`` float32 frames of shape ``(N, channels)``."""
        if self._proc is None or self._proc.stdout is None:
            raise AudioBackendError(f"{self._name} stream is not started")

        num_bytes = num_samples * self._bytes_per_frame
        raw = self._read_exact(self._proc.stdout, num_bytes)
        if not raw:
            stderr_msg = ""
            if self._proc.stderr is not None:
                stderr_msg = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
            code = self._proc.poll()
            detail = f" ({stderr_msg})" if stderr_msg else ""
            raise AudioBackendError(
                f"{self._name} capture stream terminated unexpectedly (exit={code}){detail}"
            )

        usable_bytes = len(raw) - (len(raw) % self._bytes_per_frame)
        arr = np.frombuffer(raw[:usable_bytes], dtype="<f4")
        return arr.reshape(-1, self._channels)

    @staticmethod
    def _read_exact(stream: object, num_bytes: int) -> bytes:
        """Read up to ``num_bytes`` from a binary stdout pipe."""
        chunks: list[bytes] = []
        remaining = num_bytes
        while remaining > 0:
            chunk = stream.read(remaining)  # type: ignore[attr-defined]
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def stop(self) -> None:
        """Terminate the capture subprocess cleanly."""
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass


class PipeWireSource(SubprocessPCMSource):
    """PipeWire sink-monitor loopback using ``pw-record``.

    When ``device`` is ``None``, WirePlumber dynamically routes from whichever
    output sink is currently active (speakers, headphones, Bluetooth, etc.).
    """

    def __init__(
        self,
        *,
        sample_rate: int = 48_000,
        channels: int = 2,
        latency_ms: int = 20,
        device: str | None = None,
    ) -> None:
        cmd = [
            "pw-record",
            "--raw",
            "--rate",
            str(sample_rate),
            "--channels",
            str(channels),
            "--format",
            "f32",
            "--latency",
            f"{latency_ms}ms",
            "-P",
            "{ stream.capture.sink=true }",
        ]
        if device:
            cmd.extend(["--target", device])
        cmd.append("-")
        super().__init__(
            backend_name="pipewire",
            command=cmd,
            sample_rate=sample_rate,
            channels=channels,
        )


class PulseAudioSource(SubprocessPCMSource):
    """PulseAudio / pipewire-pulse loopback using ``parec``.

    Uses ``@DEFAULT_MONITOR@`` by default so output routing follows the
    system's active sink without hardcoding any device name.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 48_000,
        channels: int = 2,
        latency_ms: int = 20,
        device: str | None = None,
    ) -> None:
        target = device or "@DEFAULT_MONITOR@"
        cmd = [
            "parec",
            f"--device={target}",
            f"--rate={sample_rate}",
            f"--channels={channels}",
            "--format=float32le",
            f"--latency-msec={latency_ms}",
        ]
        super().__init__(
            backend_name="pulseaudio",
            command=cmd,
            sample_rate=sample_rate,
            channels=channels,
        )


BackendFactory = Callable[..., AudioSource]

BACKEND_REGISTRY: dict[str, tuple[str | None, BackendFactory]] = {
    "pipewire": ("pw-record", PipeWireSource),
    "pulseaudio": ("parec", PulseAudioSource),
    "mock": (None, MockAudioSource),
}


def detect_audio_backend(
    preference: str = "auto",
    *,
    sample_rate: int = 48_000,
    channels: int = 2,
    latency_ms: int = 20,
    device: str | None = None,
) -> AudioSource:
    """Select and instantiate an ``AudioSource`` for the current Linux host."""
    pref = preference.lower()
    if pref == "mock":
        return MockAudioSource(sample_rate=sample_rate, channels=channels)

    if pref != "auto":
        if pref not in BACKEND_REGISTRY:
            known = ", ".join(BACKEND_REGISTRY)
            raise AudioBackendError(
                f"Unknown audio backend {preference!r}. Available: auto, {known}"
            )
        binary, factory = BACKEND_REGISTRY[pref]
        if binary is not None and shutil.which(binary) is None:
            raise AudioBackendError(
                f"Requested backend {pref!r} requires {binary!r}, which was not found on PATH."
            )
        return factory(
            sample_rate=sample_rate,
            channels=channels,
            latency_ms=latency_ms,
            device=device,
        )

    for name in ("pipewire", "pulseaudio"):
        binary, factory = BACKEND_REGISTRY[name]
        if binary is not None and shutil.which(binary) is not None:
            return factory(
                sample_rate=sample_rate,
                channels=channels,
                latency_ms=latency_ms,
                device=device,
            )

    raise AudioBackendError(
        "No supported audio capture tool found on PATH (checked 'pw-record' and 'parec'). "
        "Install PipeWire (pipewire-audio) or PulseAudio utilities, or run with --demo."
    )
