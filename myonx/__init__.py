"""Linear static structural and thermal finite element analysis: frames, trusses and 3D solids."""

from .errores import ModelError, PrecisionError, MechanismError
from .model import FrameModel
from .resultados import FrameResults

__version__ = "0.8.0"
__all__ = [
    "FrameModel",
    "SolidModel",
    "FrameResults",
    "ModelError",
    "MechanismError",
    "PrecisionError",
    "__version__",
]


def __getattr__(name):
    # Gmsh tarda en cargar y las barras y vigas no lo necesitan.
    if name == "SolidModel":
        from .geometria import SolidModel

        return SolidModel
    raise AttributeError(name)
