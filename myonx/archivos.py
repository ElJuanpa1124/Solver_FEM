"""Archivos de datos que lee el programa: propiedades de materiales según la temperatura.

Un archivo de propiedad es de texto. Lleva dos renglones de encabezado y un punto por renglón:

    # MYONX_PROPERTY: YOUNGS_MODULUS
    # UNITS: degC, Pa
    20,  200e9
    200, 185e9
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .errores import ModelError

# argumento de material(): (palabra del encabezado, nombre para leer)
PROPIEDADES = {
    "E": ("YOUNGS_MODULUS", "Young's modulus"),
    "nu": ("POISSON_RATIO", "Poisson's ratio"),
    "density": ("DENSITY", "Density"),
    "conductivity": ("THERMAL_CONDUCTIVITY", "Thermal conductivity"),
    "specific_heat": ("SPECIFIC_HEAT", "Specific heat"),
    "expansion": ("THERMAL_EXPANSION", "Thermal expansion"),
}
UNIDADES = {
    "E": "Pa", "nu": "-", "density": "kg/m3", "conductivity": "W/(m K)", "specific_heat": "J/(kg K)",
    "expansion": "1/degC",
}  # fmt: skip
_NUMERO = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?"


@dataclass(frozen=True)
class Curva:
    """Lo que dice un archivo de propiedad."""

    propiedad: str  # argumento de material()
    unidades: tuple[str, str]  # de la temperatura y del valor; vacías si el archivo no las da
    T: tuple[float, ...]
    y: tuple[float, ...]


def _del_programa(variables):
    """Si un módulo es de este programa. Se ve por su nombre: en el ejecutable, su ruta no dice nada."""
    return str(variables.get("__name__")).split(".")[0] == __package__


def localizar(ruta):
    """Ruta completa de un archivo: junto al script que lo pide o, si no está ahí, en la carpeta de trabajo."""
    ruta = Path(ruta).expanduser()
    if ruta.is_absolute():
        candidatas = [ruta]
    else:
        m = sys._getframe(1)
        while m is not None and (_del_programa(m.f_globals) or "__file__" not in m.f_globals):
            m = m.f_back
        script = [Path(m.f_globals["__file__"]).resolve().parent / ruta] if m is not None else []
        candidatas = [*script, Path.cwd() / ruta]
    for r in candidatas:
        if r.is_file():
            return r
    raise ModelError(f"file not found: {ruta}")


def leer_texto(ruta):
    """Texto de un archivo en cualquiera de las codificaciones que usan los programas de Windows."""
    try:
        datos = Path(ruta).read_bytes()
    except OSError as e:
        raise ModelError(f"could not read {Path(ruta).name}: {e.strerror or e}") from None
    if datos[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return datos.decode("utf-16", "replace")
    try:
        return datos.decode("utf-8-sig")
    except UnicodeDecodeError:
        return datos.decode("cp1252", "replace")


def leer_propiedad(ruta, esperada=None):
    """Lee un archivo de propiedad y lo revisa. `esperada` es el argumento de material() donde se usa."""
    nombre = Path(ruta).name
    encabezado, puntos = {}, []
    for k, renglon in enumerate(leer_texto(ruta).splitlines(), 1):
        x = renglon.strip()
        if re.match('"\\s*#', x):  # así guarda una hoja de cálculo un renglón que lleva comas
            x = x.rstrip(',;').strip('"').strip()
        if not x:
            continue
        if x.startswith("#"):
            g = re.match(r"#\s*(MYONX_PROPERTY|UNITS)\s*:\s*(.*)", x, re.I)
            if g:
                encabezado[g[1].upper()] = g[2].strip().rstrip(",;")
            continue
        datos = x.split("#")[0]
        # Con punto y coma o tabulador entre las columnas, la coma es la decimal.
        if ";" in datos or "\t" in datos.strip():
            datos = datos.replace(",", ".")
        g = re.fullmatch(rf"\s*({_NUMERO})(?:\s*[,;]\s*|\s+)({_NUMERO})\s*[,;]?\s*", datos)
        if not g:
            raise ModelError(f"{nombre}, line {k}: expected a temperature and a value, found {x[:40]!r}")
        puntos.append(tuple(float(v.replace("d", "e").replace("D", "e")) for v in g.groups()))
    palabra = re.sub(r"[^A-Z]+", "_", encabezado.get("MYONX_PROPERTY", "").upper()).strip("_")
    claves = {v[0]: k for k, v in PROPIEDADES.items()}
    if palabra not in claves:
        opciones = ", ".join(claves)
        if not palabra:
            raise ModelError(f'{nombre} has no "# MYONX_PROPERTY: ..." header line. The options are {opciones}')
        raise ModelError(f"{nombre}: unknown property {palabra}. The options are {opciones}")
    propiedad = claves[palabra]
    if esperada and propiedad != esperada:
        raise ModelError(f"{nombre} contains {palabra}, but {PROPIEDADES[esperada][0]} is needed here")
    if not puntos:
        raise ModelError(f"{nombre} has no data points")
    T, y = zip(*puntos)
    if not all(math.isfinite(v) for v in (*T, *y)):
        raise ModelError(f"{nombre} needs finite values")
    for a, b in zip(T, T[1:]):
        if b <= a:
            raise ModelError(f"{nombre}: the temperatures must be in increasing order, and {b:g} comes after {a:g}")
    unidades = tuple(u.strip() for u in encabezado.get("UNITS", "").split(",", 1))
    return Curva(propiedad, unidades if len(unidades) == 2 else ("", ""), T, y)


def plantilla(propiedad):
    """Un archivo de ejemplo con el encabezado de una propiedad."""
    ejemplo = {"E": (200e9, 185e9, 165e9), "nu": (0.29, 0.3, 0.32), "density": (7850, 7790, 7720),
               "conductivity": (50, 47, 41), "specific_heat": (460, 520, 610),
               "expansion": (11.5e-6, 12.2e-6, 13.4e-6)}[propiedad]  # fmt: skip
    puntos = "".join(f"{t}, {v:g}\n" for t, v in zip((20, 200, 400), ejemplo))
    return f"# MYONX_PROPERTY: {PROPIEDADES[propiedad][0]}\n# UNITS: degC, {UNIDADES[propiedad]}\n{puntos}"
