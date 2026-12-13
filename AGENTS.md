# AGENTS.md — Terminal Music Visualizer

This document defines the architecture, coding standards, performance constraints, and operational rules for AI coding agents working on this repository.

## 1. Project Overview & Philosophy

- **Goal:** A lightweight, sophisticated, 60+ FPS terminal music visualizer for Linux.
- **Language:** Python 3.11+
- **Core Philosophy:** Minimal external dependencies, zero-flicker 24-bit Truecolor rendering, and strict decoupling between audio I/O, signal processing, and terminal UI.
- **Allowed Runtime Dependencies:**
  - `numpy` (DSP, FFT, pre-allocated ring buffers).
  - Python Standard Library (`sys`, `os`, `tty`, `termios`, `select`, `subprocess`, `threading`, `dataclasses`, `typing`, `time`, `shutil`).
  - **Do not** introduce heavy TUI frameworks (e.g., Textual, Rich) or unnecessary third-party packages without explicit user approval.

---

## 2. Strict Architectural Boundaries

The codebase MUST maintain a strict three-layer architecture. **Cross-layer imports are forbidden** (e.g., `dsp/` must never import from `ui/` or `audio/`; `ui/` must never import from `audio/`).

```text
src/visualizer/
├── main.py            # Entry point, CLI args, thread orchestration, main loop
├── config.py          # Immutable dataclasses for runtime state, themes, and settings
├── buffer.py          # Lock-free SPSC (Single-Producer Single-Consumer) NumPy ring buffer
├── audio/             # Layer 1: Audio Capture (Producer)
│   ├── base.py        # AudioSource Protocol
│   ├── pipewire.py    # PipeWire / PulseAudio loopback via pw-record / parec PCM stream
│   └── mock.py        # Deterministic synthetic signal generator (sine, sweep, noise) for tests
├── dsp/               # Layer 2: Digital Signal Processing (Pure Functions / Stateful Filters)
│   ├── fft.py         # Windowing (Hann), rFFT, logarithmic frequency binning, dB scaling
│   ├── waveform.py    # Zero-crossing trigger stabilization & downsampling for oscilloscope
│   └── smoothing.py   # Exponential moving average (EMA), attack/decay, peak-hold gravity
└── ui/                # Layer 3: Terminal Rendering & Input (Consumer)
    ├── terminal.py    # Raw mode (termios/tty), alternate screen, cursor hide/restore, SIGWINCH
    ├── themes.py      # 24-bit Truecolor ANSI (\x1b[38;2;R;G;Bm) gradient palettes
    ├── renderer.py    # Double-buffered frame composer (single stdout.buffer.write per frame)
    ├── views/         # Visualization modes
    │   ├── spectrum.py    # FFT frequency spectrum bars (Unicode block elements ▁▂▃▄▅▆▇█)
    │   └── waveform.py    # Real-time oscilloscope view
    └── input.py       # Non-blocking keybinding handler
```

### Data Flow Contract
1. **Audio Thread (Producer):** Reads raw `float32` (or `int16` normalized to `[-1.0, 1.0]`) PCM frames from PipeWire/PulseAudio loopback (`pw-record` / `parec` targeting the default sink monitor) and writes into the pre-allocated SPSC ring buffer.
2. **Main Thread (Consumer / 60+ FPS Loop):**
   - Polls non-blocking keyboard input (`select.select` on `sys.stdin`).
   - Reads the latest contiguous window of samples from the ring buffer without blocking the audio thread.
   - Passes the NumPy array to the active `dsp/` pipeline.
   - Passes the processed normalized values (`[0.0, 1.0]`) to the active `ui/views/` renderer.
   - Flushes the complete frame to `sys.stdout.buffer` in a **single write call**.

---

## 3. Performance & Real-Time Constraints

- **60+ FPS Target:** Frame budget is `< 16.6 ms`. Use `time.perf_counter()` for accurate frame pacing and sleep only the remaining delta.
- **Zero Allocations in Hot Paths:** Pre-allocate NumPy arrays for the ring buffer, Hann window, FFT output, and frequency bin indices. Avoid creating large Python lists or objects inside the render loop.
- **Lock-Free SPSC Ring Buffer (`buffer.py`):**
  - Use a fixed-size `np.ndarray` with monotonically increasing `write_idx` and `read_idx` (or modulo indexing with a single producer thread and single consumer thread).
  - Never use `threading.Lock` on every audio sample or block the audio capture thread waiting for the UI.
- **Flicker-Free Rendering:**
  - Always use the terminal alternate screen buffer (`\x1b[?1049h` on start, `\x1b[?1049l` on exit) and hide the cursor (`\x1b[?25l`).
  - Never clear the entire screen with `\x1b[2J` every frame; instead, move the cursor home (`\x1b[H`) and overwrite every cell, or diff against the previous frame buffer.
  - Assemble the entire frame as a single `bytes` or `str` buffer and flush once per frame.

---

## 4. Feature Requirements

### Visualization Modes
- **Spectrum Bars (`spectrum.py`):**
  - Logarithmic frequency scaling (e.g., 20 Hz to 16 kHz) mapped dynamically to terminal width.
  - Sub-character vertical resolution using Unicode block characters (` `, `▁`, `▂`, `▃`, `▄`, `▅`, `▆`, `▇`, `█`).
  - Smooth attack/release (EMA) and optional falling peak indicators.
- **Oscilloscope / Waveform (`waveform.py`):**
  - Rising-edge zero-crossing trigger so periodic waves remain visually stable instead of jittering.
  - Clean Unicode block or Braille rendering scaled to terminal height.

### 24-bit Truecolor & Themes (`themes.py`)
- Support Truecolor ANSI escape sequences (`\x1b[38;2;R;G;Bm`).
- Include at least 3 built-in, tasteful gradient themes (e.g., *Cyberpunk/Neon*, *Nord/Ice*, *Ember/Sunset*, *Monochrome*).
- Precompute color lookup tables (LUTs) per terminal height/width on startup and on `SIGWINCH` resize events so color interpolation does not run per-pixel every frame.

### Live Keybindings (`input.py`)
- `m` / `Tab`: Cycle visualization mode (Spectrum ↔ Waveform).
- `t`: Cycle color theme.
- `+` / `=`: Increase input gain.
- `-` / `_`: Decrease input gain.
- `[` / `]`: Decrease / increase smoothing factor.
- `Space`: Pause / freeze current frame.
- `q` / `Ctrl+C`: Clean exit (must restore terminal state).

---

## 5. Error Handling & Terminal Safety

- **Guaranteed Terminal Restoration:** Wrap the main loop in a `try ... finally` block (and handle `SIGINT`/`SIGTERM`) that **always** restores `termios` attributes, shows the cursor (`\x1b[?25h`), resets SGR attributes (`\x1b[0m`), and exits the alternate screen (`\x1b[?1049l`).
- **Graceful Resize (`SIGWINCH`):** Re-query `shutil.get_terminal_size()`, recompute bin mappings and color LUTs, and avoid index-out-of-bounds crashes when the terminal is shrunk to very small dimensions.
- **Audio Backend Resilience:** Detect whether `pw-record` (PipeWire) or `parec` (PulseAudio) is available on `PATH`. Surface clear, actionable error messages if neither is found or if the audio stream terminates unexpectedly.

---

## 6. Coding Style & Testing Guidelines

- **Type Hints:** Strict Python type annotations (`from __future__ import annotations`, `numpy.typing.NDArray[np.float32]`) across all modules.
- **Unit & DSP Tests (`tests/`):**
  - Test `dsp/` modules deterministically using `audio/mock.py` (e.g., feed a pure 440 Hz sine wave and assert the peak FFT bin aligns with 440 Hz; assert smoothing converges monotonically).
  - Test `buffer.py` wrap-around behavior and concurrent producer/consumer integrity.
  - Test `ui/renderer.py` and `ui/themes.py` by asserting generated ANSI output strings without requiring a live TTY.
- **Commands:**
  - Run tests: `pytest`
  - Format / Lint (if installed): `ruff check .` and `ruff format --check .`
  - Run app: `python -m visualizer`

---

## 7. Agent Workflow Rules

1. **Respect Layer Boundaries:** Before adding an import, verify it obeys the `audio` / `dsp` / `ui` separation.
2. **Keep It Lightweight:** Prefer simple, vectorized NumPy operations and stdlib primitives over abstractions or external packages.
3. **Verify Before Finishing:** After making changes, run the test suite (`pytest`) and confirm that no terminal-state leaks or unhandled exceptions were introduced.