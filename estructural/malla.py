"""Malla de sólidos, independiente del programa que la genera."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .errores import ErrorModelo
from .formas import FORMAS


TIPOS_VTK = {"tet4": 10, "tet10": 24, "hex8": 12, "hex20": 25, "pri6": 13, "pri15": 26, "pir5": 14, "pir13": 27}
# VTK ordena distinto algunos nodos intermedios.
ORDEN_VTK = {
    "tet10": [0, 1, 2, 3, 4, 5, 6, 7, 9, 8],
    "hex20": [*range(8), 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15],
    "pri15": [*range(6), 6, 9, 7, 12, 14, 13, 8, 10, 11],
    "pir13": [*range(5), 5, 8, 10, 6, 7, 9, 11, 12],
}


@dataclass
class Bloque:
    """Elementos del mismo tipo en un mismo cuerpo."""

    tipo: str
    con: np.ndarray  # (elementos, nodos), índices desde 0
    cuerpo: int = 1


@dataclass
class Malla:
    """Nodos y elementos. `caras`, `aristas` y `vertices` los enlazan con la geometría."""

    nodos: np.ndarray
    bloques: list[Bloque]
    caras: dict[int, list[tuple[str, np.ndarray]]] = field(default_factory=dict)
    aristas: dict[int, np.ndarray] = field(default_factory=dict)
    vertices: dict[int, int] = field(default_factory=dict)
    calidad: dict = field(default_factory=dict)

    def __post_init__(self):
        self.nodos = np.asarray(self.nodos, float)
        for b in self.bloques:
            b.con = np.asarray(b.con, int)
            if b.tipo not in FORMAS or not FORMAS[b.tipo].caras:
                raise ErrorModelo(f"tipo de elemento desconocido: {b.tipo!r}")
            if b.con.ndim != 2 or b.con.shape[1] != len(FORMAS[b.tipo].puntos):
                raise ErrorModelo(f"cada {b.tipo} lleva {len(FORMAS[b.tipo].puntos)} nodos")
            if b.con.min(initial=0) < 0 or b.con.max(initial=0) >= len(self.nodos):
                raise ErrorModelo("un elemento usa un nodo que no existe")

    @property
    def elementos(self):
        return sum(len(b.con) for b in self.bloques)

    def tamano(self):
        return float(np.linalg.norm(np.ptp(self.nodos, axis=0)))

    def enderezar(self):
        """Pone rectas las aristas de los elementos cuadráticos que se invierten al curvarse.

        Pasa donde la superficie es muy curva para el tamaño de los elementos, como en la
        punta de un cono. Devuelve cuántos elementos corrigió.
        """
        corregidos = 0
        for _ in range(20):
            malos = 0
            for b in self.bloques:
                f = FORMAS[b.tipo]
                if not f.aristas:
                    continue
                con, minimo, maximo = b.con, np.inf, 0.0
                for dN in f.dN(np.vstack([f.puntos, f.integracion[0]])):
                    det = np.linalg.det(np.einsum("eni,nj->eij", self.nodos[con], dN))
                    minimo, maximo = np.minimum(minimo, det), np.maximum(maximo, np.abs(det))
                con = con[minimo <= 0.02 * maximo]
                n = len(f.esquinas)
                for k, (i, j) in enumerate(f.aristas):
                    recto = (self.nodos[con[:, i]] + self.nodos[con[:, j]]) / 2
                    malos += int(np.abs(recto - self.nodos[con[:, n + k]]).max(initial=0) > 0)
                    self.nodos[con[:, n + k]] = recto
                corregidos += len(con)
            if not malos:
                break
        return corregidos

    def caras_de_elementos(self):
        """Esquinas de todas las caras de los elementos.

        Devuelve (claves, elemento, centro): las claves son las esquinas ordenadas,
        con -1 de relleno en los triángulos.
        """
        claves, dueno, centros, inicio = [], [], [], 0
        for b in self.bloques:
            f = FORMAS[b.tipo]
            c = self.nodos[b.con[:, : len(f.esquinas)]].mean(1)
            for cara in f.caras:
                k = np.sort(b.con[:, cara], axis=1)
                if k.shape[1] == 3:
                    k = np.hstack([np.full((len(k), 1), -1), k])
                claves.append(k)
                dueno.append(inicio + np.arange(len(k)))
                centros.append(c)
            inicio += len(b.con)
        return np.vstack(claves), np.concatenate(dueno), np.vstack(centros)

    def escribir_vtk(self, a):
        """Escribe la malla en un archivo abierto, en el formato de ParaView."""
        a.write("# vtk DataFile Version 3.0\nestructural\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        a.write(f"POINTS {len(self.nodos)} double\n")
        np.savetxt(a, self.nodos, "%.10g")
        a.write(f"CELLS {self.elementos} {sum(b.con.size + len(b.con) for b in self.bloques)}\n")
        for b in self.bloques:
            con = b.con[:, ORDEN_VTK.get(b.tipo, slice(None))]
            np.savetxt(a, np.hstack([np.full((len(con), 1), con.shape[1]), con]), "%d")
        a.write(f"CELL_TYPES {self.elementos}\n")
        for b in self.bloques:
            np.savetxt(a, np.full(len(b.con), TIPOS_VTK[b.tipo]), "%d")
        a.write(f"CELL_DATA {self.elementos}\nSCALARS cuerpo int 1\nLOOKUP_TABLE default\n")
        for b in self.bloques:
            np.savetxt(a, np.full(len(b.con), b.cuerpo), "%d")
