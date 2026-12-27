"""Lights, ambient light and fog: everything about the scene that is not geometry."""
from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class Light:
    kind: str                    # "sun": vec = direction TOWARD the light | "point": vec = world position
    vec: np.ndarray
    color: np.ndarray            # radiance already multiplied by intensity (display-referred, 1.0 = full)

    def __post_init__(self):
        self.vec = np.asarray(self.vec, np.float32)
        self.color = np.asarray(self.color, np.float32)
        if self.kind == "sun":
            self.vec = self.vec / max(float(np.linalg.norm(self.vec)), 1e-9)


@dataclass
class Environment:
    lights: List[Light] = field(default_factory=list)
    ambient: np.ndarray = field(default_factory=lambda: np.full(3, 0.25, np.float32))
    fog_color: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    fog_density: float = 0.0           # 0 = no fog; units: 1/metre
    shadows: bool = False              # the FIRST light (a sun) casts shadows

    @staticmethod
    def default(light_dir=(0.4, 0.8, 0.5)):
        """One white sun + 25% ambient: the same look as the original flat renderer."""
        return Environment([Light("sun", light_dir, np.full(3, 0.75, np.float32))])

    def pack(self):
        """Arrays for the Numba shading kernel."""
        n = max(len(self.lights), 1)
        kind = np.zeros(n, np.int8)
        vec = np.zeros((n, 3), np.float32)
        col = np.zeros((n, 3), np.float32)
        for i, lt in enumerate(self.lights):
            kind[i] = 0 if lt.kind == "sun" else 1
            vec[i], col[i] = lt.vec, lt.color
        return kind, vec, col
