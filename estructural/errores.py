"""Errores que el usuario puede corregir en su modelo."""


class ErrorModelo(ValueError):
    """Un dato del modelo no es válido."""


class Mecanismo(ErrorModelo):
    """La estructura se puede mover sin deformarse."""


class ErrorPrecision(ErrorModelo):
    """El sistema está tan mal condicionado que la solución no es confiable."""
