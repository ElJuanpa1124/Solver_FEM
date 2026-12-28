"""Funciones de forma e integración numérica de los elementos sólidos y sus caras.

La numeración de nodos es la de Gmsh. Cada elemento se define por los puntos de sus
nodos y los monomios que interpola; de ahí salen las funciones de forma.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.special import roots_jacobi

_TRI = [(0, 0), (1, 0), (0, 1)]
_CUA = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
_TET = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
_HEX = [(x, y, z) for z in (-1, 1) for x, y in _CUA]
_PRI = [(x, y, z) for z in (-1, 1) for x, y in _TRI]
_PIR = [*((x, y, 0) for x, y in _CUA), (0, 0, 1)]


def _gauss(n):
    return np.polynomial.legendre.leggauss(n)


def _producto(n, dim):
    x, w = _gauss(n)
    p = np.stack(np.meshgrid(*[x] * dim, indexing="ij"), -1).reshape(-1, dim)
    q = np.stack(np.meshgrid(*[w] * dim, indexing="ij"), -1).reshape(-1, dim).prod(1)
    return p, q


def _triangulo(n):
    if n == 3:  # grado 2
        return np.array([(1, 1), (4, 1), (1, 4)]) / 6, np.full(3, 1 / 6)
    # grado 4
    p, w = [], []
    for a, peso in ((0.445948490915965, 0.223381589678011), (0.091576213509771, 0.109951743655322)):
        p += [(a, a), (1 - 2 * a, a), (a, 1 - 2 * a)]
        w += [peso / 2] * 3
    return np.array(p), np.array(w)


def _prisma(nt, nz):
    (pt, wt), (pz, wz) = _triangulo(nt), _gauss(nz)
    p = np.array([(*a, z) for z in pz for a in pt])
    return p, np.array([a * z for z in wz for a in wt])


def _piramide(n):
    """Regla de un cubo que se cierra hacia la punta: n puntos en cada dirección."""
    (g, wg), (t, wt) = _gauss(n), roots_jacobi(n, 2, 0)
    z = (1 + t) / 2
    p = np.array([(a * (1 - c), b * (1 - c), c) for c in z for a in g for b in g])
    return p, np.array([a * b * c / 8 for c in wt for a in wg for b in wg])


def _tetraedro14():
    """Regla de 14 puntos, exacta hasta grado 5."""
    p, w = [], []
    for a, peso in ((0.3108859192633006, 0.11268792571801585), (0.09273525031089123, 0.07349304311636195)):
        c = np.full((4, 4), a)
        np.fill_diagonal(c, 1 - 3 * a)
        p += list(c[:, 1:])
        w += [peso / 6] * 4
    a = 0.04550370412564965
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        c = np.full(4, 0.5 - a)
        c[[i, j]] = a
        p.append(c[1:])
        w.append(0.04254602077708147 / 6)
    return np.array(p), np.array(w)


def _tetraedro():
    a, b = (5 - 5**0.5) / 20, (5 + 3 * 5**0.5) / 20
    p = np.full((4, 3), a)
    p[1:, :] += (b - a) * np.eye(3)
    return p, np.full(4, 1 / 24)


def _ampliar(p, exponentes):
    """Agrega 1 - z a los puntos si los monomios lo usan, sin dejar que valga cero."""
    if exponentes.shape[1] == p.shape[1]:
        return p
    u = 1 - p[:, 2:]
    return np.hstack([p, np.where(np.abs(u) < 1e-9, 1e-9, u)])


@dataclass(frozen=True)
class Forma:
    nombre: str
    esquinas: tuple
    aristas: tuple  # pares de esquinas de cada nodo intermedio
    exponentes: tuple  # de x, y, z; un cuarto es el de 1 - z
    integracion: tuple
    muestreo: tuple  # puntos donde los esfuerzos son más precisos
    lineal: str  # elemento de primer orden con el que se extrapolan
    caras: tuple = ()  # (tipo de cara, nodos), con las esquinas primero

    @cached_property
    def puntos(self):
        e = np.array(self.esquinas, float)
        return np.vstack([e, *[(e[a] + e[b])[None] / 2 for a, b in self.aristas]])

    @cached_property
    def _inversa(self):
        return np.linalg.inv(self._monomios(self.puntos))

    def _monomios(self, p):
        ex = np.array(self.exponentes)
        return np.prod(_ampliar(p, ex)[:, None, :] ** ex[None], axis=2)

    def N(self, p):
        """Funciones de forma (puntos, nodos)."""
        return self._monomios(np.atleast_2d(np.asarray(p, float))) @ self._inversa

    def dN(self, p):
        """Derivadas en coordenadas naturales (puntos, nodos, dirección)."""
        ex = np.array(self.exponentes)
        p = _ampliar(np.atleast_2d(np.asarray(p, float)), ex)
        salida = []
        for d in range(ex.shape[1]):
            m = ex.copy()
            m[:, d] -= ex[:, d] != 0
            salida.append((ex[:, d] * np.prod(p[:, None, :] ** m[None], axis=2)) @ self._inversa)
        if len(salida) == 4:  # la derivada de 1 - z respecto a z es -1
            salida[2] = salida[2] - salida.pop()
        return np.stack(salida, -1)

    @cached_property
    def regla_masa(self):
        """Regla que integra bien productos de dos funciones de forma."""
        return {"tet4": _tetraedro, "tet10": _tetraedro14}.get(self.nombre, lambda: self.integracion)()

    @cached_property
    def extrapolacion(self):
        """Matriz (nodos, puntos de muestreo) que lleva los esfuerzos a los nodos."""
        base = FORMAS[self.lineal]
        if len(self.muestreo[0]) == 1:
            return np.ones((len(self.puntos), 1))
        return base.N(self.puntos) @ np.linalg.pinv(base.N(self.muestreo[0]))


_E3 = {1: ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))}
_CUADRATICO = (*_E3[1], (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (0, 1, 1), (1, 0, 1))
_TRILINEAL = (*_E3[1], (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1))
_SERENDIPITO = (
    *_CUADRATICO, (1, 1, 1),
    (2, 1, 0), (2, 0, 1), (1, 2, 0), (0, 2, 1), (1, 0, 2), (0, 1, 2),
    (2, 1, 1), (1, 2, 1), (1, 1, 2),
)  # fmt: skip
_PRISMA2 = (*_CUADRATICO, (2, 0, 1), (1, 1, 1), (0, 2, 1), (1, 0, 2), (0, 1, 2))
# La base cuadrada de una pirámide y sus caras triangulares solo empalman con los vecinos si se
# agregan términos divididos entre 1 - z (Bedrosian, 1992).
_PIRAMIDE1 = ((0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 1, 0, -1))
_PIRAMIDE2 = (*((*e, 0) for e in _CUADRATICO), (1, 1, 0, -1), (2, 1, 0, -1), (1, 2, 0, -1))

_A_TET = ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3))
_A_HEX = ((0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 7), (5, 6), (6, 7))
_A_PRI = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 4), (2, 5), (3, 4), (3, 5), (4, 5))
_A_PIR = ((0, 1), (0, 3), (0, 4), (1, 2), (1, 4), (2, 3), (2, 4), (3, 4))
# Esquinas de cada cara, con la normal hacia afuera.
_C_TET = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))
_C_HEX = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
_C_PRI = ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5))
_C_PIR = ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4))

_centro = (np.full((1, 3), 0.25), np.array([1 / 6]))

FORMAS = {
    "tri3": Forma("tri3", _TRI, (), ((0, 0), (1, 0), (0, 1)), _triangulo(3), _triangulo(3), "tri3"),
    "tri6": Forma(
        "tri6", _TRI, ((0, 1), (1, 2), (2, 0)),
        ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)), _triangulo(6), _triangulo(3), "tri3",
    ),
    "cua4": Forma(
        "cua4", _CUA, (), ((0, 0), (1, 0), (0, 1), (1, 1)), _producto(2, 2), _producto(2, 2), "cua4"
    ),
    "cua8": Forma(
        "cua8", _CUA, ((0, 1), (1, 2), (2, 3), (3, 0)),
        ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2)),
        _producto(3, 2), _producto(2, 2), "cua4",
    ),
    "tet4": Forma("tet4", _TET, (), _E3[1], _centro, _centro, "tet4", _C_TET),
    "tet10": Forma("tet10", _TET, _A_TET, _CUADRATICO, _tetraedro(), _tetraedro(), "tet4", _C_TET),
    "hex8": Forma("hex8", _HEX, (), _TRILINEAL, _producto(2, 3), _producto(2, 3), "hex8", _C_HEX),
    "hex20": Forma("hex20", _HEX, _A_HEX, _SERENDIPITO, _producto(3, 3), _producto(2, 3), "hex8", _C_HEX),
    "pri6": Forma(
        "pri6", _PRI, (), (*_E3[1], (1, 0, 1), (0, 1, 1)), _prisma(3, 2), _prisma(3, 2), "pri6", _C_PRI
    ),
    "pri15": Forma("pri15", _PRI, _A_PRI, _PRISMA2, _prisma(6, 3), _prisma(3, 2), "pri6", _C_PRI),
    "pir5": Forma("pir5", _PIR, (), _PIRAMIDE1, _piramide(2), _piramide(2), "pir5", _C_PIR),
    "pir13": Forma("pir13", _PIR, _A_PIR, _PIRAMIDE2, _piramide(3), _piramide(2), "pir5", _C_PIR),
}  # fmt: skip
