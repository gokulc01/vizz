"""Visualization view registry for live mode switching."""

from __future__ import annotations

from visualizer.config import VisualMode
from visualizer.ui.views.doom_fire import DoomFireView
from visualizer.ui.views.helix import DoubleHelixView
from visualizer.ui.views.lorenz import LorenzView
from visualizer.ui.views.mirror_spectrum import MirrorSpectrumView
from visualizer.ui.views.orbital import OrbitalHarmonicsView
from visualizer.ui.views.radial import RadialSpectrumView
from visualizer.ui.views.spectrum import SpectrumView
from visualizer.ui.views.terrain import SynthwaveTerrainView
from visualizer.ui.views.tunnel import WormholeTunnelView
from visualizer.ui.views.vectorscope import VectorscopeView
from visualizer.ui.views.waveform import WaveformView
from visualizer.ui.views.wireframe import WireframeView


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
        }

    def get(self, mode: VisualMode) -> object:
        """Return the view instance for ``mode``."""
        return self._map[mode]


__all__ = [
    "DoomFireView",
    "DoubleHelixView",
    "LorenzView",
    "MirrorSpectrumView",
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
