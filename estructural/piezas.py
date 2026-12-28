"""Malla lineal repartida por punto, arista, cara y volumen de la geometría.

Es la que guarda cada sólido entre un paso de mallado y el siguiente. Gmsh solo la recibe
cuando hace falta: así un sólido se puede mallar sin tocar los demás.
"""

from __future__ import annotations

from functools import cached_property

import gmsh
import numpy as np

from .errores import ErrorModelo
from .formas import FORMAS

# Número de tipo de Gmsh -> elemento propio
LINEALES = {1: "lin2", 2: "tri3", 3: "cua4", 4: "tet4", 5: "hex8", 6: "pri6", 7: "pir5"}
_NUMERO = {t: n for n, t in LINEALES.items()}


class NoSePuede(Exception):
    """El método pedido no sirve para un volumen."""

    def __init__(self, volumen, motivo):
        super().__init__(motivo)
        self.volumen, self.motivo = volumen, motivo


class Topologia:
    """Qué toca a qué en la geometría del modelo activo de Gmsh."""

    def __init__(self):
        m = gmsh.model

        def frontera(d, i):
            return [abs(t) for _, t in m.getBoundary([(d, i)], False, False) if abs(t) not in puntas or d != 2]

        # La punta de un cono es una arista sin longitud, y no lleva malla.
        caja = np.array(m.getBoundingBox(-1, -1))
        nada = 1e-10 * float(np.linalg.norm(caja[3:] - caja[:3]))
        puntas = {i for _, i in m.getEntities(1) if m.occ.getMass(1, i) <= nada}

        self.caras = {i: list(dict.fromkeys(frontera(3, i))) for _, i in m.getEntities(3)}
        # Con repetidos: la costura de un cilindro aparece dos veces en su cara.
        self.lados_repetidos = {i: frontera(2, i) for _, i in m.getEntities(2)}
        # Caras cerradas sobre sí mismas o que terminan en punta: la esfera, el toro, el cono.
        self.puntas = {
            i: {p for _, e in m.getBoundary([(2, i)], False, False) if abs(e) in puntas for p in frontera(1, abs(e))}
            for i in self.lados_repetidos
        }
        self.cerradas = {
            i for i, x in self.lados_repetidos.items() if self.puntas[i] or all(x.count(e) > 1 for e in x)
        }
        self.lados = {i: list(dict.fromkeys(x)) for i, x in self.lados_repetidos.items()}
        self.extremos = {i: frontera(1, i) for _, i in m.getEntities(1)}
        self.volumenes = {f: [v for v, x in self.caras.items() if f in x] for f in self.lados}
        self._largos = {}

    def aristas(self, volumen):
        return list(dict.fromkeys(e for f in self.caras[volumen] for e in self.lados[f]))

    def entidades(self, volumenes, dims=(0, 1, 2, 3)):
        """Entidades (dimensión, número) de unos volúmenes y su frontera, sin repetir."""
        r = {}
        for v in volumenes:
            r[3, v] = None
            for f in self.caras[v]:
                r[2, f] = None
                for e in self.lados[f]:
                    r[1, e] = None
                    r.update({(0, p): None for p in self.extremos[e]})
        return [x for x in sorted(r) if x[0] in dims]

    @cached_property
    def puntos(self):
        return {i: np.array(gmsh.model.getValue(0, i, [])) for _, i in gmsh.model.getEntities(0)}

    def largo(self, arista):
        """Parámetros de la arista y el avance de cada uno, de 0 a 1 según la longitud."""
        if arista not in self._largos:
            (a,), (b,) = gmsh.model.getParametrizationBounds(1, arista)
            t = np.linspace(a, b, 2001)
            x = np.array(gmsh.model.getValue(1, arista, t)).reshape(-1, 3)
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
            self._largos[arista] = t, s / s[-1], s[-1]
        return self._largos[arista]


def parametros(dim, i, x):
    """Coordenadas paramétricas de unos puntos que están sobre una arista o una cara."""
    if dim not in (1, 2) or not len(x):
        return np.empty(0)
    return np.array(gmsh.model.getParametrization(dim, i, np.ravel(x)))


def proyectar(dim, i, x):
    """Punto de la arista o la cara más cercano a cada uno."""
    if dim not in (1, 2) or not len(x):
        return x
    return np.array(gmsh.model.getClosestPoint(dim, i, np.ravel(x))[0]).reshape(-1, 3)


class _Nodos(dict):
    """Una entidad pequeña puede tener malla y ningún nodo propio."""

    def __missing__(self, _):
        return np.empty(0, int), np.empty((0, 3)), np.empty(0)


class Piezas:
    """Nodos y elementos lineales de cada entidad (dimensión, número)."""

    def __init__(self):
        self.nodos = _Nodos()  # {entidad: (etiquetas, posiciones, parámetros)}
        self.elementos = {}  # {entidad: {tipo: conectividad}}
        self.capas = []  # de cada grupo de capas: (etiquetas, de qué nodo de la cara salen, nivel)
        self.siguiente = 1
        self.malla = None  # la que se armó con estas piezas

    def copiar(self):
        p = Piezas()
        p.nodos, p.elementos = _Nodos(self.nodos), dict(self.elementos)
        p.capas, p.siguiente = list(self.capas), self.siguiente
        return p

    @property
    def volumenes(self):
        return {i for d, i in self.elementos if d == 3}

    def recortar(self, volumenes, topologia):
        """Copia con solo esos volúmenes y su frontera."""
        p, quedan = self.copiar(), set(topologia.entidades(volumenes))
        p.nodos = _Nodos({k: v for k, v in self.nodos.items() if k in quedan})
        p.elementos = {k: v for k, v in self.elementos.items() if k in quedan}
        return p

    def agregar_nodos(self, entidad, x, parametro=None):
        """Suma nodos a una entidad y devuelve sus etiquetas."""
        x = np.asarray(x, float).reshape(-1, 3)
        nuevas = np.arange(self.siguiente, self.siguiente + len(x))
        self.siguiente += len(x)
        if parametro is None:
            parametro = parametros(*entidad, x)
        if entidad in self.nodos:
            t, y, q = self.nodos[entidad]
            self.nodos[entidad] = np.concatenate([t, nuevas]), np.vstack([y, x]), np.concatenate([q, parametro])
        else:
            self.nodos[entidad] = nuevas, x, parametro
        return nuevas

    def mover_nodos(self, entidad, x):
        t = self.nodos[entidad][0]
        self.nodos[entidad] = t, x, parametros(*entidad, x)

    def agregar_elementos(self, entidad, tipo, con):
        if len(con):
            e = self.elementos[entidad] = dict(self.elementos.get(entidad, {}))
            e[tipo] = np.vstack([e[tipo], con]) if tipo in e else np.asarray(con, int)

    def posiciones(self):
        """Posición de cada etiqueta, como una tabla que se consulta por etiqueta."""
        x = np.full((self.siguiente, 3), np.nan)
        for t, y, _ in self.nodos.values():
            x[t] = y
        return x

    def vertice(self, i):
        return int(self.nodos[0, i][0][0])

    def secuencia(self, arista):
        """Nodos de una arista en orden, con los de sus extremos."""
        con = self.elementos[1, arista]["lin2"]
        return np.concatenate([con[:1, 0], con[:, 1]])

    # ---- ida y vuelta a Gmsh ----------------------------------------------------
    def poner(self, entidades):
        """Entrega a Gmsh la malla de unas entidades."""
        m = gmsh.model.mesh
        entidades = [k for k in entidades if k in self.nodos or k in self.elementos]
        for k in entidades:
            t, x, q = self.nodos[k]
            if len(t):
                if k[0] == 1:  # Gmsh los espera en el orden de la arista
                    orden = np.argsort(q)
                    t, x, q = t[orden], x[orden], q[orden]
                m.addNodes(*k, t, x.ravel(), q)
        for d, i in entidades:
            for tipo, con in self.elementos.get((d, i), {}).items():
                m.addElementsByType(i, _NUMERO[tipo], [], con.ravel())

    def tomar(self, dim, ids, conocidos):
        """Lee de Gmsh la malla recién hecha de unas entidades de la misma dimensión.

        `conocidos` son pares (etiqueta en Gmsh, etiqueta propia) de los nodos que ya estaban.
        """
        m = gmsh.model.mesh
        leidos = {i: m.getNodes(dim, i, False, dim < 3) for i in ids}
        elementos = {i: m.getElements(dim, i) for i in ids}
        mayor = max([0, *(int(c.max()) for x in elementos.values() for c in x[2] if len(c))])
        tabla = np.full(mayor + 1, -1)
        a, b = conocidos
        tabla[a[a <= mayor]] = b[a <= mayor]
        for i in ids:
            t, x, q = leidos[i]
            t = t.astype(int)
            usado = t <= mayor
            nuevas = np.arange(self.siguiente, self.siguiente + len(t))
            self.siguiente += len(t)
            tabla[t[usado]] = nuevas[usado]
            self.nodos[dim, i] = nuevas, np.array(x).reshape(-1, 3), np.array(q)
        for i in ids:
            r = {}
            for tipo, _, con in zip(*elementos[i]):
                r[LINEALES[tipo]] = tabla[con.astype(int)].reshape(-1, m.getElementProperties(tipo)[3])
            self.elementos[dim, i] = r


# ---- orden de los nodos de cada elemento ------------------------------------------------
def determinantes(tipo, con, x):
    """El menor y el mayor determinante de cada elemento lineal, en sus esquinas."""
    f = FORMAS[tipo]
    p = f.puntos if tipo != "pir5" else np.vstack([f.puntos[:4], [[0, 0, 0.99]]])
    d = np.stack([np.linalg.det(np.einsum("eni,nj->eij", x[con], dN)) for dN in f.dN(p)])
    return d.min(0), d.max(0)


def orientar_volumen(tipo, con, x):
    """Voltea los elementos que quedaron de adentro hacia afuera."""
    centro = FORMAS[tipo].integracion[0].mean(0)
    al_reves = np.linalg.det(np.einsum("eni,nj->eij", x[con], FORMAS[tipo].dN(centro)[0])) < 0
    n = con.shape[1] // 2
    con = con.copy()
    con[al_reves] = np.roll(con[al_reves], n, axis=1) if tipo != "tet4" else con[al_reves][:, [1, 0, 2, 3]]
    return con


def orientar_cara(cara, con, x):
    """Ordena los nodos para que su normal sea la de la cara, como hace Gmsh."""
    if not len(con):
        return con
    q = x[con]
    normal = np.cross(q[:, 1] - q[:, 0], q[:, -1] - q[:, 0])
    geometrica = np.array(gmsh.model.getNormal(cara, parametros(2, cara, q.mean(1)))).reshape(-1, 3)
    al_reves = (normal * geometrica).sum(1) < 0
    con = con.copy()
    con[al_reves] = con[al_reves][:, ::-1]
    return con


def mismos_elementos(a, b):
    """Si dos listas de elementos usan los mismos nodos, en cualquier orden."""
    return a.shape == b.shape and np.array_equal(*(np.unique(np.sort(x, 1), axis=0) for x in (a, b)))


def comprobar(p, volumen, motivo):
    """Error si algún elemento de un volumen quedó invertido o aplastado."""
    con = p.elementos[3, volumen]
    x = p.posiciones()
    for tipo, c in con.items():
        bajo, alto = determinantes(tipo, c, x)
        if (bajo <= 1e-6 * np.abs(alto)).any():
            raise NoSePuede(volumen, motivo)


def gmsh_sin_errores(paso):
    """Corre un paso de Gmsh y convierte lo que escribió en su registro en un error."""
    gmsh.logger.start()
    try:
        paso()
        errores = [t for t in gmsh.logger.get() if t.startswith("Error")]
    except Exception as e:
        errores = [str(e)]
    finally:
        gmsh.logger.stop()
    if errores:
        raise ErrorModelo(f"no se pudo mallar ({errores[0]}). Prueba con otro tamaño de elemento")
