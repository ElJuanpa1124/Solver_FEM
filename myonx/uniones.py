"""Uniones entre mallas que no comparten nodos: los de un lado se mueven con los elementos del otro.

Cada nodo unido deja de ser incógnita: su desplazamiento es el del punto más cercano del otro lado más el
giro de ese lugar por la distancia que los separa. Un movimiento rígido lo cumple exactamente, así que
la unión no agrega ni pierde fuerzas ni momentos, aunque haya una holgura.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .errores import ModelError
from .formas import FORMAS
from .informe import informar


@dataclass
class Pareja:
    """Las dos partes de una unión en la malla. `nodos` son los de cada lado; `caras`, las facetas."""

    nodos: tuple
    caras: tuple  # None en el lado que solo puede ser el unido, como una arista
    maxima: float  # holgura que se acepta; infinito si cualquiera
    texto: str
    de_frente: bool = True  # los dos lados son caras, y solo cuentan las que miran una hacia la otra


class Uniones:
    """Matriz que da el movimiento de todos los nodos a partir de los que siguen libres."""

    def __init__(self, mesh, parejas):
        self.mesh, self.n, self.parejas = mesh, len(mesh.nodes), parejas
        self._fijo = None

    def preparar(self, fijo):
        """Elige qué lado sigue al otro. `fijo` dice qué valores están impuestos, por nodo o por nodo y dirección."""
        fijo = fijo.reshape(self.n, -1)
        if self._fijo is not None and self._fijo.shape == fijo.shape and (self._fijo == fijo).all():
            return
        self._fijo = fijo.copy()
        self.unidos = np.zeros(self.n, bool)
        self._T = sp.identity(3 * self.n, format="csr")
        self._t = sp.identity(self.n, format="csr")
        self.de = np.zeros((0, 2), int)  # (nodo unido, elemento al que se une), para saber qué piezas se sujetan
        duenos = _Duenos(self.mesh)
        for p in self.parejas:
            self._agregar(p, duenos)

    def _agregar(self, p, duenos):
        opciones = []
        for lado in (0, 1):
            if p.caras[1 - lado] is not None:
                opciones.append(_Proyeccion(self.mesh, p.nodos[lado], p.caras[1 - lado], p.maxima, duenos, p.caras[lado] if p.de_frente else None))
        # Se unen los nodos del lado que tiene más frente al otro: es el de malla más fina.
        pr = max(opciones, key=lambda x: len(x.nodos))
        if not len(pr.nodos):
            cerca = min(x.cerca for x in opciones)
            falta = f"; the closest points are {cerca:.3g} apart" if np.isfinite(cerca) else ""
            raise ModelError(f"{p.texto}: no part of one side faces the other" + (falta if np.isfinite(p.maxima) else ""))
        pr = self._segun_apoyos(p, pr, opciones)
        propios = _nodos_de(pr.caras)
        libres = ~self.unidos[pr.nodos] & ~np.isin(pr.nodos, propios)
        if not libres.any():
            if np.isin(pr.nodos, propios).all():
                raise ModelError(f"{p.texto}: both sides are already bonded")
            informar(f"{p.texto}: its nodes were already joined by another tie")
            return
        filas = pr.filas(libres, duenos)
        nodos, (M, m, primero) = pr.nodos[libres], filas
        # Los que siguen a nodos ya unidos siguen a los que mueven a esos.
        M, m = (M @ self._T).tocsr(), (m @ self._t).tocsr()
        # Si dos nodos se siguen uno a otro, uno de ellos queda libre.
        nuevo = np.zeros(self.n, bool)
        nuevo[nodos] = True
        while True:
            propias = np.abs(m[:, np.flatnonzero(nuevo)]).sum(1) > 1e-12
            malos = np.asarray(propias).ravel() & nuevo[nodos]
            if not malos.any():
                break
            nuevo[nodos[malos]] = False
        si = nuevo[nodos]
        nodos = nodos[si]
        if not len(nodos):
            return
        self._T = _sustituir(self._T, (3 * nodos[:, None] + np.arange(3)).ravel(), M[np.repeat(si, 3)])
        self._t = _sustituir(self._t, nodos, m[si])
        self.unidos[nodos] = True
        self.de = np.vstack([self.de, np.column_stack([nodos, primero[si]])])
        informar(f"{p.texto}: {len(nodos)} nodes tied" + (f", largest gap {pr.d[libres][si].max():.3g}" if pr.d.max() > pr.tol else ""))

    def _segun_apoyos(self, p, pr, opciones):
        """Un valor impuesto en el lado que sigue al otro no pasaría a ese otro: entonces manda el lado que lo tiene."""
        def perdidos(x):
            """Cuántos nodos tienen impuesto algo que no está impuesto en el lugar al que siguen."""
            pierde = np.zeros(len(x.nodos), bool)
            for ig, (kind, con) in enumerate(x.caras):
                s = np.flatnonzero(x.grupo == ig)
                N = FORMAS[kind].N(x.xi[s])
                libre = np.einsum("en,end->ed", np.abs(N), 1.0 - self._fijo[con[x.faceta[s]]])
                pierde[s] = (self._fijo[x.nodos[s]] & (libre > 0.5)).any(1)
            return pierde.sum() / max(len(pierde), 1)

        pierde = perdidos(pr)
        if not pierde:
            return pr

        def ancho(x):
            return np.linalg.norm(np.ptp(self.mesh.nodes[x.nodos], axis=0)) if len(x.nodos) else -1.0

        for x in opciones:
            if x is not pr and ancho(x) >= 0.6 * ancho(pr) and (otro := perdidos(x)) < pierde:
                pr, pierde = x, otro
        if pierde > 0.2:
            raise ModelError(
                f"{p.texto}: a support or temperature prescribed on one side of the joint would not reach the other body. "
                "Prescribe it on both sides, use smaller elements on the other side, or use bond"
            )
        if pierde:
            informar(f"{p.texto}: {pierde:.0%} of its nodes keep the value prescribed on them and are not joined in that direction")
        return pr

    def mecanica(self, Q, fijo):
        """(P, nodos y ejes que ya no son incógnita) en los ejes de cada nodo.

        Un nodo unido que además tiene apoyo lo conserva, y sigue a la otra parte en las demás direcciones.
        """
        self.preparar(fijo)
        n = self.n
        axes = sp.bsr_matrix((Q, np.arange(n), np.arange(n + 1)), (3 * n, 3 * n)).tocsr()
        quita = self.unidos[:, None] & ~fijo
        P = _sustituir(sp.identity(3 * n, format="csr"), np.flatnonzero(quita), (axes.T @ self._T @ axes).tocsr()[quita.ravel()], False)
        return P, quita

    def termica(self, fijo):
        """(P, nodos que ya no son incógnita) para las temperaturas."""
        self.preparar(fijo)
        quita = self.unidos & ~fijo
        return _sustituir(sp.identity(self.n, format="csr"), np.flatnonzero(quita), self._t[quita], False), quita


def _sustituir(T, filas, nuevas, en_las_demas=True):
    """T con unas filas cambiadas. Con `en_las_demas`, también donde las otras filas nombraban a esas incógnitas."""
    n = T.shape[0]
    quedan = np.ones(n)
    quedan[filas] = 0
    pone = sp.csr_matrix((np.ones(len(filas)), (filas, np.arange(len(filas)))), (n, len(filas)))
    C = sp.diags(quedan) @ sp.identity(n, format="csr") + pone @ nuevas
    return (T @ C if en_las_demas else C).tocsr()


def _nodos_de(caras):
    return np.unique(np.concatenate([c.ravel() for _, c in caras]))


class _Duenos:
    """Encuentra el elemento al que pertenece una faceta."""

    def __init__(self, mesh):
        self.mesh = mesh
        self._tabla = None
        self.inicio = np.cumsum([0] + [len(b.con) for b in mesh.bloques])

    def __call__(self, kind, con):
        """(posición del bloque, elemento) de cada faceta."""
        if self._tabla is None:
            claves, dueno, _ = self.mesh.caras_de_elementos()
            orden = np.lexsort(claves.T[::-1])
            self._tabla = claves[orden], dueno[orden]
        claves, dueno = self._tabla
        ne = len(FORMAS[kind].esquinas)
        k = np.sort(con[:, :ne], axis=1)
        if ne == 3:
            k = np.hstack([np.full((len(k), 1), -1), k])
        from .solidos import _como_registro

        e = dueno[np.searchsorted(_como_registro(claves), _como_registro(k))]
        b = np.searchsorted(self.inicio, e, side="right") - 1
        return b, e - self.inicio[b]


class _Proyeccion:
    """Punto de unas facetas más cercano a cada nodo, si está frente a ellas."""

    def __init__(self, mesh, nodos, caras, maxima, duenos, propias=None):
        """`propias` son las facetas de los nodos; con ellas, solo cuentan las que miran hacia afuera, unas a otras."""
        self.mesh, self.caras = mesh, caras
        x = mesh.nodes[nodos]
        n = len(nodos)
        d, grupo, faceta, xi = np.full(n, np.inf), np.full(n, -1), np.zeros(n, int), np.zeros((n, 2))
        self.tol = 1e-6 * max(np.linalg.norm(np.ptp(mesh.nodes[c[:, :3]], axis=1), axis=1).max() for _, c in caras)
        self.cerca = np.inf
        suyas = None if propias is None else _normales_por_nodo(mesh, nodos, propias, duenos)
        for ig, (kind, con) in enumerate(caras):
            f = FORMAS[kind]
            X = mesh.nodes[con]
            centro = X.mean(1)
            radio = np.linalg.norm(X - centro[:, None], axis=2).max(1)
            arbol = cKDTree(centro)
            afuera = None if propias is None else _hacia_afuera(mesh, kind, con, duenos)
            # Primero las de centro más cercano; después, para los que no quedaron frente a ninguna, más de ellas.
            for k in (8, 60):
                falta = np.flatnonzero(~np.isfinite(d))
                if not falta.size:
                    break
                vecinos = arbol.query(x[falta], min(k, len(con)))[1].reshape(len(falta), -1)
                for j in range(vecinos.shape[1]):
                    e = vecinos[:, j]
                    q = _acercar(f, X[e], x[falta])
                    p = np.einsum("en,eni->ei", f.N(q), X[e])
                    t = np.einsum("eni,enj->eij", X[e], f.dN(q))
                    normal = np.cross(t[..., 0], t[..., 1])
                    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
                    r = x[falta] - p
                    h = np.abs(np.einsum("ei,ei->e", r, normal))
                    lado = np.linalg.norm(r - np.einsum("ei,ei->e", r, normal)[:, None] * normal, axis=1)
                    de_frente = lado <= 0.02 * radio[e]
                    if suyas is not None:
                        # Las normales se oponen y lo que las separa está afuera; un traslape pequeño se acepta.
                        encima = np.maximum(0.1 * radio[e], maxima if np.isfinite(maxima) else 0)
                        de_frente &= np.einsum("eki,ei->ek", suyas[falta], afuera[e]).min(1) < -0.1
                        de_frente &= np.einsum("ei,ei->e", r, afuera[e]) >= -encima - self.tol
                    if de_frente.any():
                        self.cerca = min(self.cerca, float(h[de_frente].min()))
                    total = np.linalg.norm(r, axis=1)
                    si = de_frente & (h <= maxima * (1 + 1e-6) + self.tol) & (total < d[falta])
                    i = falta[si]
                    d[i], grupo[i], faceta[i], xi[i] = total[si], ig, e[si], q[si]
                if len(con) <= 8:
                    break
        si = np.isfinite(d)
        self.nodos, self.d, self.grupo, self.faceta, self.xi = np.asarray(nodos)[si], d[si], grupo[si], faceta[si], xi[si]

    def filas(self, cuales, duenos):
        """(matriz de desplazamientos, matriz de temperaturas, elemento de cada uno) de los nodos elegidos."""
        nodos = self.nodos[cuales]
        n, m = len(self.mesh.nodes), len(nodos)
        i3, j3, v3, i1, j1, v1, primero = [], [], [], [], [], [], np.zeros(m, int)
        posicion = np.flatnonzero(cuales)
        for ig, (kind, con) in enumerate(self.caras):
            s = np.flatnonzero(self.grupo[posicion] == ig)
            if not s.size:
                continue
            k = posicion[s]
            con, q = con[self.faceta[k]], self.xi[k]
            N = FORMAS[kind].N(q)
            p = np.einsum("en,eni->ei", N, self.mesh.nodes[con])
            r = self.mesh.nodes[nodos[s]] - p
            de, elemento = duenos(kind, con)
            primero[s] = duenos.inicio[de] + elemento
            i1.append(np.repeat(s, con.shape[1])), j1.append(con.ravel()), v1.append(N.ravel())
            lejos = np.linalg.norm(r, axis=1) > self.tol
            for si, bloque in [(~lejos, None), *((lejos, b) for b in range(len(self.mesh.bloques)))]:
                if not si.any():
                    continue
                c, NN, G, rr, fila = con[si], N[si], None, r[si], s[si]
                if bloque is not None:
                    esta, e = de[si] == bloque, elemento[si]
                    if not esta.any():
                        continue
                    b = self.mesh.bloques[bloque]
                    f, ce, rr, fila = FORMAS[b.kind], b.con[e[esta]], rr[esta], fila[esta]
                    # Lugar de la faceta dentro del elemento, por los nodos que comparten.
                    lugar = (ce[:, None, :] == c[esta][:, :, None]).argmax(2)
                    z = np.einsum("en,eni->ei", NN[esta], f.points[lugar])
                    NN, dN = f.N(z), f.dN(z)
                    J = np.einsum("eni,enj->eij", self.mesh.nodes[ce], dN)
                    G, c = np.einsum("enj,eji->eni", dN, np.linalg.inv(J)), ce
                B = NN[:, :, None, None] * np.eye(3)
                if G is not None:  # el giro del lugar, la mitad del rotacional, por la distancia
                    B = B + (np.einsum("eni,ei->en", G, rr)[..., None, None] * np.eye(3) - np.einsum("eni,ej->enij", G, rr)) / 2
                nn = c.shape[1]
                f3 = 3 * np.repeat(fila, nn)[:, None, None] + np.arange(3)[None, :, None]
                c3 = 3 * c.ravel()[:, None, None] + np.arange(3)[None, None, :]
                forma = (len(fila) * nn, 3, 3)
                i3.append(np.broadcast_to(f3, forma).ravel()), j3.append(np.broadcast_to(c3, forma).ravel()), v3.append(B.reshape(forma).ravel())
        M = sp.coo_matrix((np.concatenate(v3), (np.concatenate(i3), np.concatenate(j3))), (3 * m, 3 * n)).tocsr()
        t = sp.coo_matrix((np.concatenate(v1), (np.concatenate(i1), np.concatenate(j1))), (m, n)).tocsr()
        for A in (M, t):  # el redondeo de las funciones de forma solo llenaría la matriz
            A.data[np.abs(A.data) < 1e-12] = 0
            A.eliminate_zeros()
        return M, t, primero


def _hacia_afuera(mesh, kind, con, duenos):
    """Normal de cada faceta, en su centro, hacia afuera del elemento que la tiene."""
    f, X = FORMAS[kind], mesh.nodes[con]
    q = np.tile(np.mean(f.esquinas, axis=0), (len(con), 1)).astype(float)
    t = np.einsum("eni,enj->eij", X, f.dN(q))
    n = np.cross(t[..., 0], t[..., 1])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    de, elemento = duenos(kind, con)
    dentro = np.zeros((len(con), 3))
    for b, bloque in enumerate(mesh.bloques):
        s = de == b
        dentro[s] = mesh.nodes[bloque.con[elemento[s]]].mean(1)
    return n * np.where(np.einsum("ei,ei->e", X.mean(1) - dentro, n) < 0, -1.0, 1.0)[:, None]


def _normales_por_nodo(mesh, nodos, caras, duenos):
    """(nodos, k, 3): las normales de las facetas que tienen a cada nodo, repetidas hasta completar k."""
    quien = np.concatenate([con.ravel() for _, con in caras])
    n = np.vstack([np.repeat(_hacia_afuera(mesh, kind, con, duenos), con.shape[1], axis=0) for kind, con in caras])
    orden = np.argsort(quien, kind="stable")
    quien, n = quien[orden], n[orden]
    desde, hasta = np.searchsorted(quien, nodos), np.searchsorted(quien, nodos, side="right")
    cuantas = np.maximum(hasta - desde, 1)
    return n[np.minimum(desde[:, None] + np.arange(cuantas.max()) % cuantas[:, None], len(n) - 1)]


def _dentro(f, q):
    """Lleva unos puntos naturales al interior de la faceta."""
    if f.name.startswith("cua"):
        return np.clip(q, -1, 1)
    q = np.maximum(q, 0)
    exceso = q.sum(1) - 1
    # Al lado oblicuo se llega en perpendicular; si se pasa de una esquina, a la esquina.
    fuera = exceso > 0
    q[fuera] -= exceso[fuera, None] / 2
    q = np.clip(q, 0, 1)
    return q / np.maximum(q.sum(1), 1)[:, None]


def _acercar(f, X, x):
    """Coordenadas naturales del punto de cada faceta más cercano a cada punto x."""
    q = np.tile(np.mean(f.esquinas, axis=0), (len(x), 1)).astype(float)
    for _ in range(12):
        N, dN = f.N(q), f.dN(q)
        r = x - np.einsum("en,eni->ei", N, X)
        J = np.einsum("eni,enj->eij", X, dN)
        A = np.einsum("eki,ekj->eij", J, J)
        d = np.linalg.solve(A + 1e-14 * np.trace(A, axis1=1, axis2=2)[:, None, None] * np.eye(2), np.einsum("eki,ek->ei", J, r)[..., None])[..., 0]
        nuevo = _dentro(f, q + d)
        cambio = np.abs(nuevo - q).max()
        q = nuevo
        if cambio < 1e-12:
            break
    return q
