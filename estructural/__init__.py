"""Análisis estructural estático lineal con barras y vigas en 2D y 3D."""

from .modelo import ErrorModelo, ErrorPrecision, Mecanismo, Modelo
from .resultados import Resultados

__version__ = "0.1.0"
__all__ = ["Modelo", "Resultados", "ErrorModelo", "Mecanismo", "ErrorPrecision", "__version__"]
