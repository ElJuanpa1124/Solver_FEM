"""Huella de lo que define una malla: la geometría y los ajustes. Con la misma huella sale la misma malla."""

from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path

import gmsh
import numpy as np

from . import __version__

# Al dibujar o mallar, OpenCASCADE le agrega triángulos a la forma; no son parte de la geometría.
_TRIANGULOS = (
    (re.compile(rb"^PolygonOnTriangulations \d+\n.*?(?=^Surfaces )", re.S | re.M), b""),
    (re.compile(rb"^Triangulations \d+\n.*?(?=^TShapes )", re.S | re.M), b""),
    (re.compile(rb"^[67]  \d+ [\d ]*\n", re.M), b""),
    (re.compile(rb"^2  \d+ *$", re.M), b""),
)


def huella(*datos):
    """Resumen de datos anidados. Lanza TypeError si alguno no se sabe comparar."""
    h = hashlib.sha256()

    def poner(x):
        if isinstance(x, np.ndarray):
            h.update(f"a{x.dtype.str}{x.shape}".encode())
            h.update(x.tobytes())
        elif isinstance(x, dict):
            h.update(f"d{len(x)}".encode())
            for par in x.items():
                poner(par)
        elif isinstance(x, (set, frozenset)):
            h.update(b"s")
            poner(sorted(x))
        elif isinstance(x, (list, tuple)):
            h.update(f"l{len(x)}".encode())
            for y in x:
                poner(y)
        elif isinstance(x, bytes):
            h.update(f"b{len(x)}:".encode())
            h.update(x)
        elif isinstance(x, np.generic):
            poner(x.item())
        elif x is None or isinstance(x, (bool, int, float, str)):
            h.update(f"{type(x).__name__}{x!r};".encode())
        else:
            raise TypeError(f"{type(x).__name__} has no fingerprint")

    poner(datos)
    return h.hexdigest()


def huella_geometria(topo):
    """La forma exacta del modelo activo de Gmsh y el número de cada punto, arista, cara y volumen."""
    terminal = gmsh.option.getNumber("General.Terminal")
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as carpeta:
            ruta = Path(carpeta) / "forma.brep"
            gmsh.write(str(ruta))
            forma = ruta.read_bytes().replace(b"\r\n", b"\n")
    finally:
        gmsh.option.setNumber("General.Terminal", terminal)
    for patron, nuevo in _TRIANGULOS:
        forma = patron.sub(nuevo, forma)
    # El archivo no dice qué número tiene cada entidad; el lugar que ocupa cada una, sí.
    occ = gmsh.model.occ
    lugares = [(d, i, occ.getMass(d, i), occ.getCenterOfMass(d, i)) for d in (1, 2, 3) for _, i in gmsh.model.getEntities(d)]
    return huella(__version__, gmsh.__version__, forma, lugares, topo.points, topo.lados_repetidos, topo.faces)
