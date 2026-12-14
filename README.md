# vizz

A lightweight, 60+ FPS, 24-bit Truecolor terminal music visualizer for Linux featuring 17 interactive visualization modes, 16 Truecolor themes (including animated `rgb_loop`), automatic gain control (AGC), global Bass-Shake + Chromatic Aberration post-processing, and DEC 2026 synchronized differential ANSI rendering.

---

## Features

- **17 Interactive Visualization Modes:**
  1. `spectrum` — Logarithmic FFT frequency bars with Unicode sub-character blocks (`▁`–`█`) and gravity peak-hold markers
  2. `vectorscope` — Stereo Lissajous (`L` vs `R`) on a 2×4 Braille canvas
  3. `waveform` — Rising-edge zero-crossing stabilized oscilloscope on a 2×4 Braille canvas
  4. `mirror_spectrum` — Center-split stereo mirror spectrum (Left up, Right down) with peak-hold
  5. `doom_fire` — Dynamic FFT + beat-seeded cellular automaton inferno with crosswind shear and rising ember sparks on a 2× vertical half-block (`▀`) canvas
  6. `wireframe` — 3D audio-reactive low-poly torus with smoothed normal displacement driven by bass, mid, treble, and beats
  7. `terrain` — Synthwave Terrain Flyover: deep-horizon 3D receding FFT-sculpted canyon wireframe with compact retro horizon sun
  8. `lorenz` — 3D Strange Attractor (Lorenz) with RK4 integration, audio-modulated `rho`, and depth/age-faded trail
  9. `helix` — 3D Double Helix (Stereo DNA) with Left/Right radial displacement and painter's-order depth sorting
  10. `tunnel` — Infinite Wormhole Tunnel with curving vanishing point and FFT-sculpted concentric rings
  11. `orbital` — Orbital Harmonics: 12-body Keplerian Velocity Verlet gravity well mapped to pitch classes `C`–`B`
  12. `radial` — Radial / Polar Spectrum with 72 mirrored spokes, rotation, and floating peak-hold tips
  13. `kaleidoscope` — Polar Kaleidoscope: mirror-symmetric stained-glass mandala on the 2× vertical half-block (`▀`) canvas
  14. `moire` — Moiré Wave Interference: orbiting concentric wave emitters forming curving optical fringes
  15. `mesh_grid` — 3D Ripple Mesh: non-spinning infinite-looking 44×68 rectangular wireframe tilted 30° back with adaptive bass-AGC circular ripples, mid-band sector sculpting, and treble spikes
  16. `gravity_swarm` — Spectral Gravity Swarm: 2,048 Braille stardust particles orbiting 8 static FFT frequency wells, pulled by the dominant band
  17. `line_ripple` — 3D Line Ripple: ~60°-tilted horizontal spectrometer line radiating traveling FFT frequency ridges across a 3D wireframe mesh
- **16 Curated 24-bit Truecolor Themes:**
  `cyberpunk`, `nord`, `ember`, `monochrome`, `synthwave`, `aurora`, `magma`, `tokyo_night`, `catppuccin`, `gruvbox`, `abyss`, `acid_cyber`, `vaporwave`, `phosphor_green`, `phosphor_amber`, `rgb_loop` (animated 360° HSV hue loop)
- **Auto-Gain Control (`g`):** Asymmetric `AutoScaler` peak follower with soft `tanh` headroom saturation for signal-driven views (`spectrum`, `mirror_spectrum`, `radial`, `waveform`, `vectorscope`).
- **Global Post-Processing (`x`):** Live-toggleable `off` → `shake` (trauma-squared bass recoil) → `chroma` (transient RGB chromatic aberration split).
- **Zero-Flicker & `tmux`-Friendly:** Vectorized cell-level differential ANSI emitter with perceptual RGB deadband gating, combined FG+BG SGR escapes, trailing `\x1b[K` erasure, cursor-jump gap coalescing, and DEC 2026 Synchronized Output (`\x1b[?2026h` ... `\x1b[?2026l`).
- **Dynamic Audio Routing:** Automatically follows the active default output sink (speakers, headphones, Bluetooth, etc.) without hardcoding any device name.
- **Minimal Dependencies:** Python 3.11+ stdlib + `numpy` only.

---

## Visualization Modes

1. **`spectrum`** — Logarithmic FFT frequency bars + gravity peak-hold:
```text
        ─           ─
    ─   █   ─       █   ─
    █ ▆ █   █ ▄   ▄ █   █ ▂
  ▃ █ █ █ ▅ █ █ ▂ █ █ ▆ █ █ ▁
```

2. **`vectorscope`** — Stereo Lissajous (`L` vs `R`):
```text
      .·'¯'·.
    ,'  .·.  ',
   (  (  *  )  )
    ',  '·'  ,'
      '·._.·'
```

3. **`waveform`** — Zero-crossing stabilized oscilloscope:
```text
    .--.        .--.        .--.
   /    \      /    \      /    \
--'------'--.-'------'--.-'------'--
            '--'        '--'
```

4. **`mirror_spectrum`** — Center-split stereo mirror (Left up / Right down):
```text
    ─   █   ─   █
  ▂ █ ▅ █ ▃ █ ▆ █ ▁
  ▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
  ▀ █ ▀ █ ▀ █ ▀ █
    ─   █   ─   ─
```

5. **`doom_fire`** — FFT + beat-seeded cellular automaton flame:
```text
      ▀   ▄   ▀
    ▄▀█▀▄▀█▀▄▀█▀▄
   ▀█████████████▀
  █████████████████
```

6. **`wireframe`** — 3D audio-reactive low-poly torus:
```text
      .---.___.---.
    .'  .-'   '-.  '.
   /   /  .---.  \   \
   \   \  '---'  /   /
    '.  '-.   .-'  .'
      '---'¯¯¯'---'
```

7. **`terrain`** — Synthwave Terrain Flyover + retro horizon sun:
```text
         .-----.
        /=======\
  /\   /         \   /\
 /  \ /   |   |   \ /  \
/____/____|___|____\____\
```

8. **`lorenz`** — 3D Strange Attractor (Lorenz butterfly):
```text
    .---.       .---.
   /  .  \     /  .  \
  |  ( )  >---<  ( )  |
   \  '  /     \  '  /
    '---'       '---'
```

9. **`helix`** — 3D Double Helix (Stereo DNA):
```text
    \   /   \   /   \
     \ /     \ /     \
      X=======X=======X
     / \     / \     /
    /   \   /   \   /
```

10. **`tunnel`** — Infinite Wormhole Tunnel:
```text
  .-------------------.
  |  .-------------.  |
  |  |  .-------.  |  |
  |  |  |  (o)  |  |  |
  |  |  '-------'  |  |
  |  '-------------'  |
  '-------------------'
```

11. **`orbital`** — Orbital Harmonics (12-Note Gravity Well):
```text
      .   *-------.
    /   .---.       \
   |  (   *   )   o  |
    \   '---'       /
      '-------o---'
```

12. **`radial`** — Radial / Polar Spectrum:
```text
        \  |  /
       --.(o).--
      =--(   )--=
       --'(|)'--
        /  |  \
```

13. **`kaleidoscope`** — Polar Kaleidoscope (stained-glass mandala):
```text
      ▄▀█▀▄▀█▀▄
    ▄▀  \ | /  ▀▄
   █ ─── (◈) ─── █
    ▀▄  / | \  ▄▀
      ▀▄█▄▀▄█▄▀
```

14. **`moire`** — Moiré Wave Interference:
```text
   .·'¯'·.   .·'¯'·.
  ( ( o ) )=( ( o ) )
   '·._.·'   '·._.·'
```

15. **`mesh_grid`** — 3D Ripple Mesh (30°-tilted infinite rectangular grid):
```text
    +--+--+--+--+--+--+
   /  /  / .-. \  \  \
  +--+--+-( o )-+--+--+
 /  /  /   '-'   \  \  \
+--+--+-----+-----+--+--+
```

16. **`gravity_swarm`** — Spectral Gravity Swarm:
```text
   ·  .   *   ·  .   ·  *
  ·  (O) · ·  · (o) · ·  (o)
    ·  *  ·  .   ·   .  *
```

17. **`line_ripple`** — 3D Line Ripple (60°-tilted spectrometer wave mesh):
```text
   ▁▃▅▇▅▃▁▂▄▆▄▂▁   <-- live FFT spectrometer line
  /  /  /  /  /  /
 +--+--+--+--+--+--+
  \  \  \  \  \  \
   +--+--+--+--+--+--+
```

---

## Supported vs. Not Supported

### Supported
- **OS:** Linux (tested on Arch Linux with PipeWire `1.6.x` and `pipewire-pulse`).
- **Audio Backends:**
  - **PipeWire** via `pw-record` (`stream.capture.sink=true`, stereo `float32le` @ `48000 Hz` default).
  - **PulseAudio / `pipewire-pulse`** via `parec` (`@DEFAULT_MONITOR@`).
  - **Built-in Demo (`--demo` / `--backend mock`):** Deterministic synthetic stereo signal generator (no audio hardware required).
- **Terminals:** 24-bit Truecolor (`COLORTERM=truecolor`) terminal emulators (e.g., Kitty, Alacritty, WezTerm, Ghostty, Foot, Konsole, GNOME Terminal) and multiplexers (`tmux`).
- **Selectable Frame Rates:** `15`, `30`, `60`, or `90` FPS.

### Not Supported
- **Operating Systems:** Windows and macOS are not supported (`termios`/`tty`, `SIGWINCH`, and `pw-record`/`parec` are Linux-specific).
- **Direct Audio Backends:** Native `libpipewire` C bindings, raw ALSA (`arecord`), and JACK are not implemented yet (can be added by implementing `AudioSource` in `src/vizz/audio/`).
- **Audio File Playback:** `vizz` visualizes live system loopback audio (or `--demo`); it does not decode or play MP3/FLAC/WAV files directly.
- **Non-Truecolor / 16-Color Terminals:** Rendering emits 24-bit `\x1b[38;2;R;G;Bm` / `\x1b[48;2;R;G;Bm` Truecolor escapes without an 8/16/256-color fallback.

---

## Installation (Arch Linux / PEP 668 Compliant)

### Option 1: Live-Editable Dev Install (`pipx` or `uv`)
Best if you plan to tweak modes or themes locally:

```bash
# Using pipx (reuses system python-numpy)
pipx install --system-site-packages --editable .

# Or using uv
uv tool install --editable .
```

### Option 2: Native Arch System Package (`makepkg`)
Builds and installs `vizz` plus `man vizz` system-wide using Arch's `python` and `python-numpy`:

```bash
cd packaging/arch && makepkg -si
```

### Option 3: Run Directly Without Installing
From the repository root:

```bash
PYTHONPATH=src python3 -m vizz
```

---

## Usage & CLI Options

```bash
vizz                     # Live PipeWire / PulseAudio system audio
vizz --demo              # Synthetic audio demo (no music needed)
vizz --mode radial --theme synthwave --fx chroma
vizz --backend pulseaudio
vizz --list-modes        # List all 17 modes
vizz --list-themes       # List all 16 themes
vizz --version           # Show version
vizz --help              # Full options & keybindings
```

| Flag | Description |
| :--- | :--- |
| `--mode MODE` | Initial visualization mode (default: `spectrum`) |
| `--theme THEME` | Initial Truecolor theme (default: `cyberpunk`) |
| `--fx {off,shake,chroma}` | Initial post-processing FX (default: `off`) |
| `--fps {15,30,60,90}` | Target frame rate preset (default: `60`) |
| `--speed FACTOR` | Animation speed multiplier in `[0.2, 3.0]` (default: `1.0`) |
| `--backend {auto,pipewire,pulseaudio,mock}` | Audio capture backend (default: `auto`) |
| `--device DEVICE` | Optional sink/monitor override (default: active output) |
| `--sample-rate HZ` | Audio sample rate in Hz (default: `48000`) |
| `--demo` | Run built-in synthetic stereo audio generator |
| `--list-modes` | Print all visualization modes and exit |
| `--list-themes` | Print all Truecolor themes and exit |
| `--version` | Print version and exit |

---

## Live Keybindings

| Key | Action |
| :--- | :--- |
| `Tab` / `m` | Cycle visualization mode forward |
| `Shift+Tab` | Cycle visualization mode backward |
| `t` / `T` | Cycle color theme forward / backward |
| `x` | Cycle post-processing FX (`off` → `shake` → `chroma`) |
| `g` | Toggle Auto-Gain Control (AGC) on / off |
| `f` | Cycle target FPS (`15` → `30` → `60` → `90`) |
| `+` / `-` | Increase / decrease input gain |
| `]` / `[` | Increase / decrease smoothing factor |
| `.` / `,` | Increase / decrease animation speed (`0.2x` – `3.0x`) |
| `v` | Toggle top status bar (HUD) on / off |
| `Space` | Pause / freeze current frame |
| `q` / `Ctrl+C` | Quit and restore terminal state |

---

## Architecture & Testing

`vizz` uses a strict three-layer architecture:
- `src/vizz/audio/` — Stereo PCM capture thread writing to a lock-free SPSC NumPy ring buffer (`buffer.py`).
- `src/vizz/dsp/` — Pure NumPy FFT, log-binning, smoothing, `AutoScaler` AGC, zero-crossing trigger, and `AudioMetrics` (3-band energy, spectral flux beat detection, 12-tone chromagram).
- `src/vizz/ui/` — Braille (`2×4`) & half-block (`▀`) canvases, 16 Truecolor themes (including animated `rgb_loop`), post-processing, and differential DEC 2026 ANSI rendering.

Run the automated test suite:

```bash
pytest -v
```
