"""Temperaturas que vienen de un archivo: de Myon-X, de Ansys o de una tabla de puntos."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .archivos import leer_texto, localizar
from .errores import ModelError
from .informe import informar

VECINOS = 20  # puntos con los que se ajusta el campo alrededor de cada nodo
_N = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?"
# Ansys APDL escribe pegados los números que no caben: -0.23148E-02-0.92304E-02
_NUMEROS = re.compile(rf"\s*(?:{_N}[\s,;]*)+")


class Nube:
    """Temperaturas en puntos sueltos, sin los elementos que los unen."""

    def __init__(self, points, T, origen):
        self.points, self.T, self.origen = np.asarray(points, float), np.asarray(T, float), origen
        if len(self.T) < 4:
            raise ModelError(f"{origen} has only {len(self.T)} temperature points; at least four are needed")
        # Un mismo lugar puede venir repetido, una vez por cuerpo o por elemento.
        talla = float(np.linalg.norm(np.ptp(self.points, axis=0)))
        if not talla > 0:
            raise ModelError(f"{origen}: every point is at the same location")
        self.talla = talla
        unicos, lugar = np.unique(np.round(self.points / (1e-9 * talla)), axis=0, return_inverse=True)
        if len(unicos) < len(self.T):
            veces = np.bincount(lugar.ravel())
            self.T = np.bincount(lugar.ravel(), self.T) / veces
            self.points = np.stack([np.bincount(lugar.ravel(), c) / veces for c in self.points.T], 1)

    def interpolar(self, x):
        """Temperatura en los puntos `x`, por mínimos cuadrados móviles con los datos más cercanos.

        Reproduce exactamente un campo lineal y no se sale del intervalo de los datos cercanos.
        """
        self._comprobar_lugar(x)
        k = min(VECINOS, len(self.T))
        d, i = cKDTree(self.points).query(x, k)
        salida = np.empty(len(x))
        for s in range(0, len(x), 50_000):
            lote = slice(s, s + 50_000)
            salida[lote] = self._ajustar(x[lote], d[lote], i[lote])
        return salida

    def _ajustar(self, x, d, i):
        h = np.maximum(d[:, -1:], 1e-9 * self.talla) * 1.0001
        w = (1 - (d / h) ** 2) ** 2 / ((d / h) ** 2 + 1e-10)
        T = self.T[i]
        # En ejes centrados en cada nodo, el valor buscado es el término independiente.
        A = np.concatenate([np.ones((*i.shape, 1)), (self.points[i] - x[:, None]) / h[..., None]], -1)
        AtA = np.einsum("nkp,nk,nkq->npq", A, w, A, optimize=True)
        b = np.einsum("nkp,nk,nk->np", A, w, T, optimize=True)
        media = (w * T).sum(1) / w.sum(1)
        # Con datos en un plano o una línea la pendiente que falta no se conoce: la pseudoinversa la deja en cero.
        valor = np.einsum("npq,nq->np", np.linalg.pinv(AtA, rcond=1e-9, hermitian=True), b)[:, 0]
        bajo, alto = T.min(1), T.max(1)
        holgura = 0.1 * (alto - bajo)
        valor = np.where(np.isfinite(valor), valor, media)
        return np.clip(valor, bajo - holgura, alto + holgura)

    def _comprobar_lugar(self, x):
        """Que los puntos ocupen el lugar del sólido: si no, casi siempre son otras unidades."""
        a0, a1, b0, b1 = self.points.min(0), self.points.max(0), x.min(0), x.max(0)
        talla = float(np.linalg.norm(b1 - b0))
        fuera = np.maximum(np.maximum(a0 - b0, b1 - a1), 0).max()
        if fuera <= 0.1 * talla and self.talla <= 3 * talla:
            if fuera > 0.02 * talla:
                informar(f"Warning: the solid extends {fuera:.3g} beyond the points of {self.origen}")
            return

        def caja(p, q):
            return "(" + ", ".join(f"{v:.4g}" for v in p) + ") to (" + ", ".join(f"{v:.4g}" for v in q) + ")"

        texto = (
            f"the points of {self.origen} do not cover the solid. The points go from {caja(a0, a1)} and the solid from "
            f"{caja(b0, b1)}"
        )
        razon = talla / self.talla
        for escala in (1e-3, 1e3, 0.0254, 1 / 0.0254, 1e-2, 1e2, 1e-1, 10.0):
            if abs(razon / escala - 1) < 0.1:
                raise ModelError(f"{texto}. The units seem to differ: try scale={escala:.6g}")
        raise ModelError(texto)


def leer(ruta, nodes=None, scale=1.0):
    """`Nube` de un archivo de texto, o `ThermalResults` de un archivo de Myon-X."""
    if not (isinstance(scale, (int, float, np.number)) and math.isfinite(scale) and scale > 0):
        raise ModelError(f"scale must be a number greater than zero, and it is {scale!r}")
    ruta = localizar(ruta)
    with open(ruta, "rb") as f:
        es_nuestro = f.read(4) == b"PK\x03\x04"
    if es_nuestro:
        if nodes is not None:
            raise ModelError("nodes is only used with listings that have no coordinates")
        from .salida import leer_termico

        r = leer_termico(ruta)
        if scale != 1:
            r.mesh.nodes = r.mesh.nodes * scale
        informar(f"{ruta.name}: thermal result of Myon-X, {len(r.mesh.nodes)} nodes, {len(r.times)} time point(s)")
        return r
    lectura = _Lectura(ruta)
    if nodes is not None:
        lectura.nodos.update(_Lectura(localizar(nodes), solo_nodos=True).nodos)
    p, T = lectura.puntos()
    nube = Nube(p * scale, T, ruta.name)
    informar(f"{ruta.name}: {lectura.formato}, {len(T)} points, temperature {T.min():.5g} to {T.max():.5g} {lectura.unidad}".rstrip())
    return nube


class _Lectura:
    """Lee un archivo de texto renglón por renglón.

    Entiende tablas con encabezado (exportación de Ansys Mechanical, CFD-Post y otros), listados de Ansys
    APDL (NLIST y PRNSOL,TEMP, juntos o en dos archivos) y tablas de solo números.
    """

    def __init__(self, ruta, solo_nodos=False):
        self.nombre, self.solo_nodos = ruta.name, solo_nodos
        self.nodos, self.T = {}, {}  # {número de nodo: posición o temperatura}
        self.sueltos = []  # [(x, y, z, T)] de los que no traen número
        self.formato, self.unidad = "table of points", ""
        texto = leer_texto(ruta)
        self._leer(texto.splitlines())
        if solo_nodos and not self.nodos:
            raise ModelError(f"{self.nombre} has no node coordinates; it must have the columns NODE, X, Y, Z")

    def _leer(self, renglones):
        columnas, ancho = None, 0  # {"node", "x", "y", "z", "T": posición} del encabezado que manda
        con_tabulador = False
        for k, renglon in enumerate(renglones, 1):
            x = renglon.strip()
            if not x or x[0] in "#!%[*":
                continue
            nuevo = self._encabezado(renglon)
            if nuevo:
                (columnas, ancho), con_tabulador = nuevo, "\t" in x or ";" in x
                continue
            if "\t" in x or ";" in x:
                x = x.replace(",", ".") if ("\t" in x and "." not in x) or ";" in x else x
            if not _NUMEROS.fullmatch(x):
                continue
            v = [float(n.replace("d", "e").replace("D", "e")) for n in re.findall(_N, x)]
            if columnas is None:
                self._sin_encabezado(v, k)
            elif len(v) > ancho:
                raise ModelError(f"{self.nombre}, line {k}: there are {len(v)} numbers for {ancho} columns")
            elif len(v) > max(columnas.values()):
                self._fila({c: v[j] for c, j in columnas.items()})
            elif con_tabulador:
                raise ModelError(f"{self.nombre}, line {k}: some columns are empty")

    def _encabezado(self, renglon):
        """(qué columna es cada cosa, cuántas hay), si el renglón es un encabezado; None si no lo es."""
        # Con tabuladores o comas cada título puede llevar espacios; en los listados de APDL, no.
        partes = re.split(r"[\t,;]", renglon.strip()) if re.search(r"[\t,;]", renglon.strip()) else renglon.split()
        r = {}
        for j, p in enumerate(partes):
            q = p.strip().strip('"').lower()
            nombre = re.split(r"[(\[]", q)[0].strip()
            if nombre in ("node", "node number", "nodenumber", "node id", "nodeid", "nodo", "número de nodo"):
                r["node"] = j
            elif g := re.fullmatch(r"(?:loc\w*[ _]?|pos\w*[ _]?|ubicación )?([xyz])(?:[ _-]?(?:loc\w*|coord\w*|pos\w*))?", nombre):
                r[g[1]] = j
            elif nombre in ("t", "temp", "nt11") or nombre.startswith(("temperatur", "total temperatur", "static temperatur")):
                if "T" not in r:
                    r["T"] = j
                    u = re.search(r"[(\[]\s*(.*?)\s*[)\]]", q)
                    self.unidad = {"k": "K"}.get(u[1], u[1].replace("c", "C").replace("f", "F")) if u else ""
        xyz = all(c in r for c in "xyz")
        if xyz and "T" in r:
            self.formato = "table with coordinates and temperatures"
            return {c: r[c] for c in ("node", "x", "y", "z", "T") if c in r}, len(partes)
        if xyz and "node" in r:
            return {c: r[c] for c in ("node", "x", "y", "z")}, len(partes)
        if "node" in r and "T" in r:
            self.formato = "nodal temperature listing"
            return {"node": r["node"], "T": r["T"]}, len(partes)
        return None

    def _sin_encabezado(self, v, k):
        """Tablas de solo números: x y z T, o nodo x y z T. En la de coordenadas, nodo x y z."""
        if self.solo_nodos:
            if len(v) >= 4 and v[0] == int(v[0]):
                self.nodos[int(v[0])] = v[1:4]
            return
        if len(v) == 4:
            self.sueltos.append(v)
        elif len(v) == 5 and v[0] == int(v[0]):
            self.sueltos.append(v[1:])
        elif len(v) == 2 and v[0] == int(v[0]):
            self.T[int(v[0])] = v[1]
        else:
            raise ModelError(
                f"{self.nombre}, line {k}: without a header, each row must be x, y, z, temperature or node, x, y, z, "
                "temperature"
            )

    def _fila(self, f):
        if "node" not in f:
            self.sueltos.append([f[c] for c in "xyzT"])
            return
        n = int(f["node"])
        if "x" in f:
            self.nodos[n] = [f[c] for c in "xyz"]
        if "T" in f and not self.solo_nodos:
            self.T[n] = f["T"]

    def puntos(self):
        filas = [list(f) for f in self.sueltos]
        faltan = [n for n in self.T if n not in self.nodos]
        if self.T and len(faltan) == len(self.T):
            raise ModelError(
                f"{self.nombre} has temperatures by node but no coordinates. Export it with the node locations included, "
                "or give the file with the node coordinates (NLIST in Ansys APDL) in nodes"
            )
        if faltan:
            raise ModelError(f"{len(faltan)} nodes of {self.nombre} have no coordinates, for example node {faltan[0]}")
        filas += [[*self.nodos[n], t] for n, t in self.T.items()]
        if not filas:
            raise ModelError(
                f"no temperatures were found in {self.nombre}. It needs columns with x, y, z and temperature, or an Ansys "
                "listing of nodal temperatures"
            )
        d = np.array(filas, float)
        if not np.isfinite(d).all():
            raise ModelError(f"{self.nombre} has values that are not finite numbers")
        return d[:, :3], d[:, 3]


def es_ruta(x):
    return isinstance(x, (str, Path))
