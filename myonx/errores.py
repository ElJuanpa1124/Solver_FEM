"""Errores que el usuario puede corregir en su modelo."""


class ModelError(ValueError):
    """Un dato del modelo no es válido."""


class MechanismError(ModelError):
    """La estructura se puede mover sin deformarse."""


class PrecisionError(ModelError):
    """El sistema está tan mal condicionado que la solución no es confiable."""
