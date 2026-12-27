"""Malla de sólidos, independiente del programa que la genera."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .errores import ErrorModelo
from .formas import FORMAS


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
