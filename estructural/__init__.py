"""Análisis estructural estático lineal: barras y vigas, y sólidos 3D."""

from .errores import ErrorModelo, ErrorPrecision, Mecanismo
from .modelo import Modelo
from .resultados import Resultados

__version__ = "0.5.0"
__all__ = [
    "Modelo",
    "ModeloSolido",
    "Resultados",
    "ErrorModelo",
    "Mecanismo",
    "ErrorPrecision",
    "__version__",
]


def __getattr__(nombre):
    # Gmsh tarda en cargar y las barras y vigas no lo necesitan.
    if nombre == "ModeloSolido":
        from .geometria import ModeloSolido

        return ModeloSolido
    raise AttributeError(nombre)
