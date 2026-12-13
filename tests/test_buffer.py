"""Tests for lock-free stereo SPSC ring buffer."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from visualizer.buffer import SPSCRingBuffer


def test_ring_buffer_zero_pads_when_partially_filled() -> None:
    ring = SPSCRingBuffer(capacity=16, channels=2)
    frames = np.array([[1.0, -1.0], [2.0, -2.0], [3.0, -3.0]], dtype=np.float32)
    ring.write(frames)
    out = ring.read_latest(6)
    expected = np.array(
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, -1.0], [2.0, -2.0], [3.0, -3.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out, expected)


def test_ring_buffer_wrap_around() -> None:
    ring = SPSCRingBuffer(capacity=8, channels=2)
    a = np.column_stack([np.arange(1, 7), -np.arange(1, 7)]).astype(np.float32)
    b = np.column_stack([np.arange(7, 12), -np.arange(7, 12)]).astype(np.float32)
    ring.write(a)
    ring.write(b)
    out = ring.read_latest(8)
    expected_l = np.arange(4, 12, dtype=np.float32)
    np.testing.assert_allclose(out[:, 0], expected_l)
    np.testing.assert_allclose(out[:, 1], -expected_l)


def test_ring_buffer_write_larger_than_capacity() -> None:
    ring = SPSCRingBuffer(capacity=4, channels=2)
    data = np.column_stack([np.arange(10), np.arange(10) * 2]).astype(np.float32)
    ring.write(data)
    out = ring.read_latest(4)
    np.testing.assert_allclose(out[:, 0], [6.0, 7.0, 8.0, 9.0])
    np.testing.assert_allclose(out[:, 1], [12.0, 14.0, 16.0, 18.0])


def test_ring_buffer_rejects_invalid_reads() -> None:
    ring = SPSCRingBuffer(capacity=8, channels=2)
    with pytest.raises(ValueError):
        ring.read_latest(0)
    with pytest.raises(ValueError):
        ring.read_latest(9)


def test_ring_buffer_concurrent_spsc_integrity() -> None:
    ring = SPSCRingBuffer(capacity=4096, channels=2)
    stop = threading.Event()
    errors: list[Exception] = []

    def producer() -> None:
        try:
            idx = 0
            for _ in range(200):
                left = np.arange(idx, idx + 128, dtype=np.float32)
                block = np.column_stack([left, -left])
                ring.write(block)
                idx += 128
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            stop.set()

    def consumer() -> None:
        try:
            buf = np.zeros((256, 2), dtype=np.float32)
            while not stop.is_set():
                ring.read_latest(256, out=buf)
                assert buf.shape == (256, 2)
                assert np.all(np.isfinite(buf))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t_prod = threading.Thread(target=producer)
    t_cons = threading.Thread(target=consumer)
    t_cons.start()
    t_prod.start()
    t_prod.join(timeout=5.0)
    t_cons.join(timeout=5.0)
    assert not errors
