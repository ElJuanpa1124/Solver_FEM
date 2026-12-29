"""Contornos de perfiles y catálogo de perfiles comerciales.

Los contornos van en coordenadas (y, z): el peralte sigue el eje y, y el ancho el eje z.
El catálogo (perfiles.csv) lo genera herramientas/catalogo_perfiles.py.
"""

from __future__ import annotations

import csv
import functools
import math
from pathlib import Path

import numpy as np

from .errores import ModelError
from .seccion import Propiedades, momentos

UNIDADES = {"m": 1e-3, "cm": 0.1, "mm": 1.0, "in": 1 / 25.4, "ft": 1 / 304.8}  # un milímetro en cada una

FAMILIAS = {
    "W": "W: American wide flange", "S": "S: American standard beam", "HP": "HP: American bearing pile",
    "C": "C: American channel", "MC": "MC: American miscellaneous channel", "L": "L: American angle",
    "HSS": "HSS: American rectangular tube", "HSSR": "HSS: American round tube", "PIPE": "Pipe: American steel pipe",
    "IPE": "IPE: European I beam", "HEA": "HEA: European wide flange, light", "HEB": "HEB: European wide flange",
    "HEM": "HEM: European wide flange, heavy", "IPN": "IPN: European tapered I beam", "UPE": "UPE: European channel",
    "UPN": "UPN: European tapered channel", "LE": "L: European angle, equal legs", "LI": "L: European angle, unequal legs",
}  # fmt: skip


def redondear(vertices, por_cuarto=8):
    """Polígono con las esquinas redondeadas. Cada vértice es (y, z) o (y, z, radio)."""
    v = [(*x, 0.0) if len(x) == 2 else x for x in vertices]
    salida = []
    for k, (y, z, r) in enumerate(v):
        p, a, b = np.array([y, z]), np.array(v[k - 1][:2]), np.array(v[(k + 1) % len(v)][:2])
        u, w = a - p, b - p
        if r <= 0:
            salida.append(p)
            continue
        la, lb = np.linalg.norm(u), np.linalg.norm(w)
        u, w = u / la, w / lb
        medio = math.acos(max(-1.0, min(1.0, float(u @ w)))) / 2  # la mitad del ángulo entre los lados
        d = r / math.tan(medio)
        if d > min(la, lb) * (1 + 1e-9):
            raise ModelError(f"a corner radius of {r:g} does not fit in the section")
        bis = (u + w) / np.linalg.norm(u + w)
        c = p + bis * r / math.sin(medio)
        giro = math.pi - 2 * medio
        n = max(1, math.ceil(giro / (math.pi / 2) * por_cuarto))
        e1 = p + u * d - c
        e2 = p + w * d - c
        for t in np.linspace(0, 1, n + 1):
            salida.append(c + (math.sin((1 - t) * giro) * e1 + math.sin(t * giro) * e2) / math.sin(giro))
    p = np.array(salida)
    return p[np.linalg.norm(p - np.roll(p, 1, 0), axis=1) > 1e-9 * np.abs(p).max()]


def _medidas(**x):
    for n, v in x.items():
        if not (isinstance(v, (int, float, np.number)) and math.isfinite(v) and v > 0):
            raise ModelError(f"{n} must be a number greater than zero, and it is {v!r}")


def _cabe(si, texto):
    if not si:
        raise ModelError(texto)


def _patin(b, tw, tf, pendiente, u, alma):
    """(espesor del patín en la punta, y junto al alma); tf se mide a una distancia u de la punta."""
    return tf - pendiente * u, tf + pendiente * (b - alma - u)


def viga_i(h, b, tw, tf, r=0.0, pendiente=0.0, r2=0.0):
    """Perfil I. Con `pendiente`, los patines adelgazan hacia la punta y tf se mide a la mitad de cada lado."""
    _medidas(h=h, b=b, tw=tw, tf=tf)
    _cabe(tw < b and 2 * tf < h, "the web must be narrower than the flanges, and both flanges must fit in the depth")
    punta, raiz = _patin(b / 2, tw, tf, pendiente, b / 4, tw / 2)
    lado = [(h / 2, b / 2), (h / 2 - punta, b / 2, r2), (h / 2 - raiz, tw / 2, r)]
    lado += [(-y, *x) for y, *x in reversed(lado)]
    return [redondear(lado + [(y, -z, *x) for y, z, *x in reversed(lado)])]


def canal(h, b, tw, tf, r=0.0, pendiente=0.0, r2=0.0, u=0.0):
    """Canal con el alma en z = 0 y los patines hacia +z."""
    _medidas(h=h, b=b, tw=tw, tf=tf)
    _cabe(tw < b and 2 * tf < h, "the web must be narrower than the flanges, and both flanges must fit in the depth")
    punta, raiz = _patin(b, tw, tf, pendiente, u, tw)
    lado = [(h / 2, 0), (h / 2, b), (h / 2 - punta, b, r2), (h / 2 - raiz, tw, r)]
    return [redondear(lado + [(-y, *x) for y, *x in reversed(lado)])]


def angulo(h, b, t, r=0.0, r2=0.0):
    """Ángulo con un lado de largo h a lo largo de +y y otro de largo b a lo largo de +z."""
    _medidas(h=h, b=b, t=t)
    _cabe(t < min(h, b), "the thickness must be less than both legs")
    return [redondear([(0, 0), (h, 0), (h, t, r2), (t, t, r), (t, b, r2), (0, b)])]


def te(h, b, tw, tf, r=0.0):
    """Perfil T con el patín arriba, en +y."""
    _medidas(h=h, b=b, tw=tw, tf=tf)
    _cabe(tw < b and tf < h, "the web must be narrower than the flange, and the flange must fit in the depth")
    lado = [(h, b / 2), (h - tf, b / 2), (h - tf, tw / 2, r), (0, tw / 2)]
    return [redondear(lado + [(y, -z, *x) for y, z, *x in reversed(lado)])]


def rectangulo(h, b, r=0.0):
    return redondear([(h / 2, b / 2, r), (-h / 2, b / 2, r), (-h / 2, -b / 2, r), (h / 2, -b / 2, r)])


def cajon(h, b, t, r=0.0):
    """Tubo rectangular; r es el radio exterior de las esquinas."""
    _medidas(h=h, b=b, t=t)
    _cabe(2 * t < min(h, b), "the wall thickness must be less than half of both sides")
    return [rectangulo(h, b, r), rectangulo(h - 2 * t, b - 2 * t, max(r - t, 0.0))]


def tubo(d, interior=0.0, n=64):
    a = np.arange(n) * 2 * math.pi / n
    c = np.column_stack([np.cos(a), np.sin(a)])
    return [c * d / 2] + ([c * interior / 2] if interior else [])


FORMA = {"I": viga_i, "C": canal, "L": angulo, "B": cajon, "O": tubo}


@functools.cache
def _tabla():
    """{nombre: renglón}, con las medidas en milímetros."""
    with open(Path(__file__).with_name("perfiles.csv"), newline="", encoding="ascii") as a:
        return {r["name"]: r for r in csv.DictReader(x for x in a if not x.startswith("#"))}


def nombres(familia=None):
    return [n for n, r in _tabla().items() if familia in (None, r["family"])]


def contorno(renglon):
    return FORMA[renglon["shape"]](*(float(x) for x in renglon["dimensions"].split()))


def buscar(nombre):
    """El renglón de un perfil, sin importar mayúsculas ni espacios."""
    t = _tabla()
    clave = str(nombre).upper().replace(" ", "").replace("×", "X")
    iguales = {n.upper(): n for n in t}
    if clave not in iguales:
        import difflib

        cerca = [iguales[x] for x in difflib.get_close_matches(clave, iguales, 3)]
        raise ModelError(f"there is no standard profile {nombre!r}" + (f"; similar ones: {', '.join(cerca)}" if cerca else ""))
    return t[iguales[clave]]


def propiedades(nombre, unidad="mm"):
    """`Propiedades` de un perfil comercial en esa unidad de longitud, y si es circular."""
    if unidad not in UNIDADES:
        raise ModelError(f"units must be one of {', '.join(UNIDADES)}")
    r, e = buscar(nombre), UNIDADES[unidad]
    lazos = contorno(r)
    c = momentos(lazos)[1]
    v = {k: float(r[k]) for k in ("A", "Iy", "Iz", "J", "Asy", "Asz", "giro")}
    for k, n in (("A", 2), ("Asy", 2), ("Asz", 2), ("Iy", 4), ("Iz", 4), ("J", 4)):
        v[k] *= e**n
    return Propiedades(**v, contorno=[(x - c) * e for x in lazos]), r["shape"] == "O"
