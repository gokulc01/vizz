"""Visualization view registry for live mode switching."""

from __future__ import annotations

from vizz.config import VisualMode
from vizz.ui.views.doom_fire import DoomFireView
from vizz.ui.views.gravity_swarm import GravitySwarmView
from vizz.ui.views.helix import DoubleHelixView
from vizz.ui.views.kaleidoscope import KaleidoscopeView
from vizz.ui.views.line_ripple import LineRippleView
from vizz.ui.views.lorenz import LorenzView
from vizz.ui.views.mesh_grid import MeshGridView
from vizz.ui.views.mirror_spectrum import MirrorSpectrumView
from vizz.ui.views.moire import MoireView
from vizz.ui.views.orbital import OrbitalHarmonicsView
from vizz.ui.views.radial import RadialSpectrumView
from vizz.ui.views.spectrum import SpectrumView
from vizz.ui.views.terrain import SynthwaveTerrainView
from vizz.ui.views.tunnel import WormholeTunnelView
from vizz.ui.views.vectorscope import VectorscopeView
from vizz.ui.views.waveform import WaveformView
from vizz.ui.views.wireframe import WireframeView


class ViewRegistry:
    """Holds instantiated view objects keyed by ``VisualMode``."""

    def __init__(self, width: int = 80, height: int = 24) -> None:
        self.spectrum = SpectrumView()
        self.vectorscope = VectorscopeView(width=width, height=height)
        self.waveform = WaveformView(width=width, height=height)
        self.mirror_spectrum = MirrorSpectrumView()
        self.doom_fire = DoomFireView(width=width, height=height)
        self.wireframe = WireframeView(width=width, height=height)
        self.terrain = SynthwaveTerrainView(width=width, height=height)
        self.lorenz = LorenzView(width=width, height=height)
        self.helix = DoubleHelixView(width=width, height=height)
        self.tunnel = WormholeTunnelView(width=width, height=height)
        self.orbital = OrbitalHarmonicsView(width=width, height=height)
        self.radial = RadialSpectrumView(width=width, height=height)
        self.kaleidoscope = KaleidoscopeView(width=width, height=height)
        self.moire = MoireView(width=width, height=height)
        self.mesh_grid = MeshGridView(width=width, height=height)
        self.gravity_swarm = GravitySwarmView(width=width, height=height)
        self.line_ripple = LineRippleView(width=width, height=height)
        self._map: dict[VisualMode, object] = {
            VisualMode.SPECTRUM: self.spectrum,
            VisualMode.VECTORSCOPE: self.vectorscope,
            VisualMode.WAVEFORM: self.waveform,
            VisualMode.MIRROR_SPECTRUM: self.mirror_spectrum,
            VisualMode.DOOM_FIRE: self.doom_fire,
            VisualMode.WIREFRAME: self.wireframe,
            VisualMode.TERRAIN: self.terrain,
            VisualMode.LORENZ: self.lorenz,
            VisualMode.HELIX: self.helix,
            VisualMode.TUNNEL: self.tunnel,
            VisualMode.ORBITAL: self.orbital,
            VisualMode.RADIAL: self.radial,
            VisualMode.KALEIDOSCOPE: self.kaleidoscope,
            VisualMode.MOIRE: self.moire,
            VisualMode.MESH_GRID: self.mesh_grid,
            VisualMode.GRAVITY_SWARM: self.gravity_swarm,
            VisualMode.LINE_RIPPLE: self.line_ripple,
        }

    def get(self, mode: VisualMode) -> object:
        """Return the view instance for ``mode``."""
        return self._map[mode]


__all__ = [
    "DoomFireView",
    "DoubleHelixView",
    "GravitySwarmView",
    "KaleidoscopeView",
    "LineRippleView",
    "LorenzView",
    "MeshGridView",
    "MirrorSpectrumView",
    "MoireView",
    "OrbitalHarmonicsView",
    "RadialSpectrumView",
    "SpectrumView",
    "SynthwaveTerrainView",
    "VectorscopeView",
    "ViewRegistry",
    "WaveformView",
    "WireframeView",
    "WormholeTunnelView",
]
