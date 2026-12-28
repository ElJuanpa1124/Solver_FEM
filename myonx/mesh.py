"""Malla de sólidos, independiente del programa que la genera."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .conversion import con_nombres_viejos
from .errores import ModelError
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

    kind: str
    con: np.ndarray  # (elementos, nodos), índices desde 0
    body: int = 1


@con_nombres_viejos
@dataclass
class Malla:
    """Nodos y elementos. `caras`, `aristas` y `vertices` los enlazan con la geometría."""

    nodes: np.ndarray
    bloques: list[Bloque]
    faces: dict[int, list[tuple[str, np.ndarray]]] = field(default_factory=dict)
    edges: dict[int, np.ndarray] = field(default_factory=dict)
    vertices: dict[int, int] = field(default_factory=dict)
    quality: dict = field(default_factory=dict)

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, float)
        for b in self.bloques:
            b.con = np.asarray(b.con, int)
            if b.kind not in FORMAS or not FORMAS[b.kind].faces:
                raise ModelError(f"unknown element type: {b.kind!r}")
            if b.con.ndim != 2 or b.con.shape[1] != len(FORMAS[b.kind].points):
                raise ModelError(f"each {b.kind} has {len(FORMAS[b.kind].points)} nodes")
            if b.con.min(initial=0) < 0 or b.con.max(initial=0) >= len(self.nodes):
                raise ModelError("an element uses a node that does not exist")

    @property
    def elements(self):
        return sum(len(b.con) for b in self.bloques)

    def size(self):
        return float(np.linalg.norm(np.ptp(self.nodes, axis=0)))

    def enderezar(self):
        """Pone rectas las aristas de los elementos cuadráticos que se invierten al curvarse.

        Pasa donde la superficie es muy curva para el tamaño de los elementos, como en la
        punta de un cono. Devuelve cuántos elementos corrigió.
        """
        corregidos = 0
        for _ in range(20):
            malos = 0
            for b in self.bloques:
                f = FORMAS[b.kind]
                if not f.edges:
                    continue
                con, min_size, maximum = b.con, np.inf, 0.0
                for dN in f.dN(np.vstack([f.points, f.integracion[0]])):
                    det = np.linalg.det(np.einsum("eni,nj->eij", self.nodes[con], dN))
                    min_size, maximum = np.minimum(min_size, det), np.maximum(maximum, np.abs(det))
                con = con[min_size <= 0.02 * maximum]
                n = len(f.esquinas)
                for k, (i, j) in enumerate(f.edges):
                    recto = (self.nodes[con[:, i]] + self.nodes[con[:, j]]) / 2
                    malos += int(np.abs(recto - self.nodes[con[:, n + k]]).max(initial=0) > 0)
                    self.nodes[con[:, n + k]] = recto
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
            f = FORMAS[b.kind]
            c = self.nodes[b.con[:, : len(f.esquinas)]].mean(1)
            for cara in f.faces:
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
        a.write("# vtk DataFile Version 3.0\nMyon-X\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        a.write(f"POINTS {len(self.nodes)} double\n")
        np.savetxt(a, self.nodes, "%.10g")
        a.write(f"CELLS {self.elements} {sum(b.con.size + len(b.con) for b in self.bloques)}\n")
        for b in self.bloques:
            con = b.con[:, ORDEN_VTK.get(b.kind, slice(None))]
            np.savetxt(a, np.hstack([np.full((len(con), 1), con.shape[1]), con]), "%d")
        a.write(f"CELL_TYPES {self.elements}\n")
        for b in self.bloques:
            np.savetxt(a, np.full(len(b.con), TIPOS_VTK[b.kind]), "%d")
        a.write(f"CELL_DATA {self.elements}\nSCALARS body int 1\nLOOKUP_TABLE default\n")
        for b in self.bloques:
            np.savetxt(a, np.full(len(b.con), b.body), "%d")
