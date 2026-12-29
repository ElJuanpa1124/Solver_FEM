"""Busca en la geometría lo que conviene arreglar antes de mallar. Nada de aquí cambia el modelo.

Cada búsqueda devuelve una lista de `Finding`. Las operaciones que los corrigen están en `SolidModel`.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass

import gmsh
import numpy as np


CERO = 2e-7  # distancia a la que OpenCASCADE ya considera que dos caras se tocan


@dataclass(frozen=True, eq=False)
class Finding:
    """Something found in the geometry: the bodies and faces (or edges) involved and a measure of it."""

    kind: str  # contact, interference, duplicate, gap, hole, connection, y los de `Revision.detalles` y `Sueltas`
    bodies: tuple
    faces: object  # Selection; None si lo encontrado son aristas o superficies sueltas
    value: float  # área, volumen, distancia o radio, según el caso
    text: str
    shown: object = None  # las caras que mejor lo señalan, si no son todas; por ejemplo, la menor de las que se tocan
    matched: bool = False  # en un contacto, si las dos caras ya tienen el mismo contorno
    problem: str = ""  # por qué no se puede corregir, si se sabe
    edges: object = None  # Selection
    surfaces: object = None  # superficies importadas (Surfaces) a las que pertenece
    pieces: tuple = ()  # posiciones de sus caras en `surfaces`
    lines: tuple = ()  # aristas de `surfaces` que lo señalan
    closes: int = 0  # cuántos sólidos se cierran al coser esas superficies
    tolerance: float = 0.0  # la que hace falta para coserlas
    point: tuple = ()  # lugar de un punto de soldadura, o uno dentro de una cavidad
    drawing: tuple = ()  # (puntos, triángulos) de lo que no es una cara del modelo

    def __repr__(self):
        return f"<{self.kind}: {self.text}>"


def _caja(dim, i):
    c = np.array(gmsh.model.occ.getBoundingBox(dim, i))
    return c[:3], c[3:]


def _cerca(a, b, d):
    return bool((a[0] <= b[1] + d).all() and (b[0] <= a[1] + d).all())


def _comun(dim, a, b, mover=None):
    """Volumen o área que comparten dos entidades. Trabaja con copias, que después se borran.

    Con `mover`, la segunda se desplaza antes ese vector.
    """
    o = gmsh.model.occ
    copias = o.copy([(dim, a)]), o.copy([(dim, b)])
    if mover is not None:
        o.translate(copias[1], *mover)
    sobran = []
    try:
        sobran = o.intersect(*copias)[0]
        return sum(o.getMass(d, i) for d, i in sobran if d == dim)
    except Exception:
        sobran = [x for c in copias for x in c]
        return 0.0
    finally:
        vivos = set(o.getEntities())
        o.remove([x for x in sobran if x in vivos], recursive=True)


def caras_de(v):
    return sorted({int(t) for t in gmsh.model.getAdjacencies(3, v)[1]})


def aristas_de(v):
    return sorted({int(t) for f in caras_de(v) for t in gmsh.model.getAdjacencies(2, f)[1]})


def distancia(a, b):
    """(distancia, vector que lleva el primero al segundo) entre dos entidades (dim, id)."""
    d, *p = gmsh.model.occ.getDistance(*a, *b)
    return d, np.array(p[3:]) - np.array(p[:3])


def _sobre(f):
    """Puntos repartidos en una cara curva, sin contar los que caen en un hueco de ella."""
    g = gmsh.model
    (u0, t0), (u1, t1) = g.getParametrizationBounds(2, f)
    uv = [[u0 + (i + 0.5) / 6 * (u1 - u0), t0 + (j + 0.5) / 6 * (t1 - t0)] for i in range(6) for j in range(6)]
    p = [list(g.getValue(2, f, q)) for q in uv]
    return [x for x in p if g.isInside(2, f, x)]


def sin_caras(v, caras):
    """Copia del volumen `v` sin esas caras, extendiendo las de alrededor. None si OpenCASCADE no lo logra."""
    o, tipo = gmsh.model.occ, gmsh.model.getType
    pedidas = [(o.getMass(2, i), np.array(o.getCenterOfMass(2, i))) for i in caras]
    curvas = [(tipo(2, i), _sobre(i)) for i in caras if tipo(2, i) != "Plane"]
    caja = _caja(3, v)
    tol = 1e-6 * float(np.linalg.norm(caja[1] - caja[0]))
    try:
        r = o.defeature([v], caras, removeVolume=False)
    except Exception:
        return None
    o.synchronize()
    nuevos = [t for d, t in r if d == 3 and t != v]

    def esta(f, x):
        # isInside proyecta el punto sobre la superficie: hay que ver también si está en ella.
        cerca = np.array(gmsh.model.getClosestPoint(2, f, x)[0])
        return np.linalg.norm(cerca - x) <= tol and gmsh.model.isInside(2, f, x)

    def sigue(f):
        """A veces OpenCASCADE no avisa que dejó una de las caras, igual o con otro contorno."""
        a, p = o.getMass(2, f), np.array(o.getCenterOfMass(2, f))
        if any(abs(a - s) <= tol * math.sqrt(s) and np.linalg.norm(p - q) <= tol for s, q in pedidas):
            return True
        return any(t == tipo(2, f) and any(esta(f, x) for x in puntos) for t, puntos in curvas)

    if len(nuevos) == 1 and not any(sigue(f) for f in caras_de(nuevos[0])):
        return nuevos[0]
    o.remove([(3, t) for t in nuevos], recursive=True)
    o.synchronize()
    return None


class Revision:
    """Los volúmenes de un modelo, cada uno con el cuerpo más pequeño que lo contiene."""

    def __init__(self, modelo):
        modelo._activar()
        self.m = modelo
        self.vivos = [c for c in modelo.bodies if c.ids]
        self.de = {}
        for c in sorted(self.vivos, key=lambda c: len(c.ids)):
            for i in c.ids:
                self.de.setdefault(i, c)
        self.cajas = {i: _caja(3, i) for i in self.de}
        self.talla = 0.0
        if self.cajas:
            c = np.array(list(self.cajas.values()))
            self.talla = float(np.linalg.norm(c[:, 1].max(0) - c[:, 0].min(0)))
        self.tol = 1e-6 * self.talla
        self.pegados = modelo._pares()

    def cuerpos(self, bodies):
        """Volúmenes en que se busca: los de esos cuerpos, o todos."""
        if not bodies:
            return set(self.de)
        return set().union(*(c.ids for c in self.m._lista(bodies)))

    def pares(self, bodies, d):
        """Parejas de volúmenes de cuerpos distintos, sin unir, cuyas cajas están a menos de `d`."""
        for a, b in itertools.combinations(sorted(self.cuerpos(bodies)), 2):
            if self.de[a] is not self.de[b] and frozenset((a, b)) not in self.pegados:
                if _cerca(self.cajas[a], self.cajas[b], d):
                    yield a, b

    def caras(self, ids, cuerpos, dim=2):
        """Selección de esas caras o aristas. Las reconoce por su lugar y su medida: sus números cambian con otras operaciones."""
        from .geometria import Selection

        def datos(fs):
            o = gmsh.model.occ
            return np.array([(o.getMass(dim, f), *o.getCenterOfMass(dim, f)) for f in fs]).reshape(-1, 4)

        pedidas, tol = datos(sorted(ids)), self.tol
        area = np.maximum(tol * np.sqrt(pedidas[:, 0]) if dim == 2 else tol, 1e-9 * pedidas[:, 0])

        def buscar():
            fs = sorted({f for c in cuerpos for v in c.ids for f in (caras_de(v) if dim == 2 else aristas_de(v))})
            if not fs:
                return set()
            d = np.abs(datos(fs)[:, None] - pedidas[None])
            return {f for f, si in zip(fs, ((d[..., 0] <= area) & (d[..., 1:] <= tol).all(-1)).any(1)) if si}

        s = Selection(self.m, dim, buscar, f"{len(pedidas)} {'faces' if dim == 2 else 'edges'}")
        s.lugar = pedidas[:, 1:], cuerpos  # para que una soldadura siga a sus cuerpos si se mueven
        return s

    def juntar(self, hallados, kind, texto, valor=sum):
        """Un hallazgo por pareja de cuerpos, aunque se toquen en varios de sus volúmenes."""
        r = {}
        for a, b, v, caras, *senal in hallados:
            k = self.de[a], self.de[b]
            k = k if k in r or k[::-1] not in r else k[::-1]
            r.setdefault(k, []).append((v, caras, senal[0] if senal else caras))
        salida = []
        for k, x in r.items():
            v = valor(t for t, *_ in x)
            texto_k = f"{k[0].name} and {k[1].name}: {texto(v)}"
            caras, senal = (self.caras(set().union(*(t[i] for t in x)), k) for i in (1, 2))
            salida.append(Finding(kind, k, caras, v, texto_k, senal))
        return salida

    def encimados(self, a, b):
        """Volumen que ocupan los dos a la vez; cero si solo se tocan."""
        (a1, a2), (b1, b2) = self.cajas[a], self.cajas[b]
        if (np.minimum(a2, b2) - np.maximum(a1, b1)).min() <= 2 * CERO:
            return 0.0  # las cajas, que OpenCASCADE agranda un poco, solo se tocan
        v = _comun(3, a, b)
        menor = min(gmsh.model.occ.getMass(3, a), gmsh.model.occ.getMass(3, b))
        return v if v > 1e-9 * menor else 0.0

    # ---- búsquedas ------------------------------------------------------------------
    def interferencias(self, bodies):
        masa, hallados, iguales = gmsh.model.occ.getMass, [], []
        for a, b in self.pares(bodies, 0):
            if v := self.encimados(a, b):
                x = a, b, v, {*caras_de(a), *caras_de(b)}, set(caras_de(min(a, b, key=lambda i: masa(3, i))))
                uno = len(self.de[a].ids) == len(self.de[b].ids) == 1
                mismo = uno and all(math.isclose(v, masa(3, i), rel_tol=1e-6) for i in (a, b))
                (iguales if mismo else hallados).append(x)
        return [
            *self.juntar(iguales, "duplicate", lambda v: "they are the same body twice"),
            *self.juntar(hallados, "interference", lambda v: f"overlapping volume {v:.4g}"),
        ]

    def contactos(self, bodies):
        hallados, iguales, masa, ya = [], {}, gmsh.model.occ.getMass, self._ya_unidos()
        for a, b in self.pares(bodies, CERO):
            if frozenset((id(self.de[a]), id(self.de[b]))) in ya:
                continue
            pares = [
                (f, g, x) for f, g in self._caras_cercanas(a, b, CERO) if (x := _comun(2, f, g)) > self._minima(f, g)
            ]
            if pares and not self.encimados(a, b):
                hallados.append((a, b, sum(x for *_, x in pares), {i for f, g, _ in pares for i in (f, g)}, self._menores(pares)))
                iguales[a, b] = all(math.isclose(x, masa(2, i), rel_tol=1e-6) for f, g, x in pares for i in (f, g))
        r = self.juntar(hallados, "contact", lambda v: f"contact area {v:.4g}")
        for h in r:
            suyos = [si for (a, b), si in iguales.items() if {self.de[a], self.de[b]} == set(h.bodies)]
            object.__setattr__(h, "matched", all(suyos))
        return r

    @staticmethod
    def _minima(f, g):
        """Área desde la que dos caras se tocan de verdad, y no solo en un borde."""
        return 1e-6 * min(gmsh.model.occ.getMass(2, i) for i in (f, g))

    @staticmethod
    def _menores(pares):
        """La cara más pequeña de cada pareja: una placa grande puede tocar a muchos cuerpos con la misma cara."""
        return {min(p[:2], key=lambda f: gmsh.model.occ.getMass(2, f)) for p in pares}

    def _caras_cercanas(self, a, b, d):
        cajas = {f: _caja(2, f) for v in (a, b) for f in caras_de(v)}
        return [(f, g) for f in caras_de(a) for g in caras_de(b) if f != g and _cerca(cajas[f], cajas[g], d)]

    def holguras(self, bodies, mayor):
        hallados = []
        for a, b in self.pares(bodies, mayor):
            d, vector = distancia((3, a), (3, b))
            if CERO < d <= mayor:
                hasta = d * (1 + 1e-6) + CERO
                pares = [x for x in self._caras_cercanas(a, b, hasta) if distancia((2, x[0]), (2, x[1]))[0] <= hasta]
                # Las que quedarían en contacto; las de los lados solo comparten el borde más cercano.
                frente = [x for x in pares if _comun(2, *x, mover=-vector) > self._minima(*x)]
                caras = {i for x in frente or pares for i in x}
                hallados.append((a, b, d, caras, self._menores(frente or pares)))
        return self.juntar(hallados, "gap", lambda v: f"gap {v:.4g}", min)

    def enfrentadas(self, a, b, mayor):
        """Parejas de caras de dos cuerpos que se tocan, o que están frente a frente a no más de esa distancia."""
        return [x for v in sorted(a.ids) for w in sorted(b.ids) if v != w for x in self._frente(v, w, mayor)]

    def _frente(self, v, w, mayor):
        r = []
        if _cerca(self.cajas[v], self.cajas[w], mayor):
            en_v = set(caras_de(v))
            for f, g in self._caras_cercanas(v, w, mayor + CERO):
                f, g = (f, g) if f in en_v else (g, f)
                if self._de_frente(f, g, mayor + CERO):
                    r.append((f, g))
        return r

    def _de_frente(self, f, g, mayor):
        """Si las dos caras miran una hacia la otra y alguna parte de ellas está a menos de esa distancia."""
        d, vector = distancia((2, f), (2, g))
        if d > mayor:
            return False
        tipo, o = gmsh.model.getType, gmsh.model
        if tipo(2, f) == tipo(2, g) == "Plane":
            nf, ng = (np.array(o.getNormal(i, [0.5, 0.5])) for i in (f, g))
            if np.linalg.norm(np.cross(nf, ng)) > 1e-3:
                return False
            # Lo que las separa en la dirección de su normal; de lado pueden no estar encimadas.
            separa = (np.array(gmsh.model.occ.getCenterOfMass(2, g)) - np.array(gmsh.model.occ.getCenterOfMass(2, f))) @ nf
            return abs(separa) <= mayor and _comun(2, f, g, mover=-separa * nf) > self._minima(f, g)
        for a, b in ((f, g), (g, f)):
            for x in _sobre(a):
                cerca = np.array(o.getClosestPoint(2, b, x)[0])
                h = cerca - x
                lejos = np.linalg.norm(h)
                if lejos > mayor or not o.isInside(2, b, cerca):
                    continue
                n = [np.array(o.getNormal(i, o.getParametrization(2, i, p))) for i, p in ((a, x), (b, cerca))]
                if abs(n[0] @ n[1]) > 0.9 and (lejos <= CERO or abs(h @ n[0]) > 0.9 * lejos):
                    return True
        return False

    def uniones(self, bodies):
        ids = self.cuerpos(bodies)
        hallados = []
        for f, (a, b) in self.m._interiores(ids).items():
            if self.de[a] is not self.de[b]:
                hallados.append((a, b, gmsh.model.occ.getMass(2, f), {f}))
        return self.juntar(hallados, "connection", lambda v: f"bonded area {v:.4g}")

    # ---- volumen interior ----
    def _formas(self):
        """{volumen: sólido de OCP}"""
        from . import reparacion

        todo = reparacion.desde_gmsh()
        return {v: reparacion.Pieza(v, todo).solido for v in sorted(self.de)}

    def huecos(self, bodies):
        """[(volúmenes que lo encierran, `Cavidad`)]: los de cada cuerpo y los que cierran varios juntos."""
        from . import cavidades

        ids = sorted(self.cuerpos(bodies))
        self.solidos = self._formas()
        salida = [((v,), c) for v in ids for c in cavidades.buscar(self.solidos[v])]
        # Los grupos de cuerpos que se tocan.
        grupos = [{v} for v in ids]
        for a, b in itertools.combinations(ids, 2):
            if _cerca(self.cajas[a], self.cajas[b], CERO) and distancia((3, a), (3, b))[0] <= CERO:
                juntos = [g for g in grupos if a in g or b in g]
                grupos = [g for g in grupos if g not in juntos] + [set().union(*juntos)]
        for g in grupos:
            if len(g) < 2:
                continue
            try:
                fundidos = cavidades.fundir([self.solidos[v] for v in sorted(g)])
            except Exception:  # OpenCASCADE no pudo unirlos
                continue
            for s in fundidos:
                for c in cavidades.buscar(s):
                    if not any(
                        math.isclose(c.volumen, x.volumen, rel_tol=1e-6) and np.linalg.norm(c.centro - x.centro) <= self.tol for _, x in salida
                    ):
                        salida.append((tuple(sorted(g)), c))
        return salida

    def adentro(self, hueco):
        """Los sólidos que ocupan parte de un hueco."""
        from . import cavidades, reparacion

        r = []
        for s in self.solidos.values():
            v = sum(reparacion.volumen(x) for x in cavidades.comun(hueco.solido, s))
            if v > 1e-6 * min(hueco.volumen, reparacion.volumen(s)):
                r.append(s)
        return r

    def cavidades(self, bodies):
        from . import cavidades, reparacion

        salida = []
        for ids, c in sorted(self.huecos(bodies), key=lambda x: -x[1].volumen):
            ocupado = sum(reparacion.volumen(x) for s in self.adentro(c) for x in cavidades.comun(c.solido, s))
            if ocupado > (1 - 1e-6) * c.volumen:
                continue  # ya hay un cuerpo que lo llena
            cs = tuple(dict.fromkeys(self.de[v] for v in ids))
            quienes = cs[0].name if len(cs) == 1 else f"{len(cs)} bodies"
            como = "closed void" if not c.bocas else f"{c.bocas} opening{'s' * (c.bocas > 1)}"
            texto = f"{quienes}: volume {c.volumen - ocupado:.4g}, {como}"
            punto = tuple(float(f"{v:.6g}") + 0.0 for v in c.punto)
            salida.append(Finding("cavity", cs, None, c.volumen, texto, point=punto, drawing=cavidades.dibujar(c.solido, self.talla)))
        return salida

    # ---- uniones --------
    def por_unir(self, bodies, mayor):
        ya = self._ya_unidos()
        hallados = []
        for a, b in self.pares(bodies, mayor):
            if frozenset((id(self.de[a]), id(self.de[b]))) in ya:
                continue
            pares = self._frente(a, b, mayor)
            if pares:
                d = distancia((3, a), (3, b))[0]
                hallados.append((a, b, 0.0 if d <= CERO else d, {i for p in pares for i in p}, self._menores(pares)))
        return self.juntar(hallados, "tie", lambda v: f"gap {v:.4g}" if v else "in contact", min)

    def _ya_unidos(self):
        """Parejas de cuerpos con una unión entre mallas distintas: `tie`, puntos o cordones."""
        def dueno(x):
            if x in self.vivos:
                return id(x)
            c = next((c for c in self.vivos if x.dim == 2 and x.ids and x.ids <= self.m._caras_de(c)), None)
            return id(c)

        return {frozenset(dueno(x) for x in u[:2]) for u in self.m._uniones}

    def puntos_de_soldadura(self, bodies, diametro, paso, borde, mayor):
        from . import soldadura

        salida, hechos = [], set()
        for a, b in self.pares(bodies, mayor):
            for f, g in self._frente(a, b, mayor):
                if not (soldadura.plano(f) and soldadura.plano(g)):
                    continue
                n = soldadura.plano(f)[1]
                for p in soldadura.repartir(f, g, diametro, paso, borde):
                    lugar = tuple(float(f"{v:.6g}") + 0.0 for v in p)
                    if (a, b, lugar) in hechos:
                        continue
                    hechos.add((a, b, lugar))
                    k = self.de[a], self.de[b]
                    texto = f"{k[0].name} and {k[1].name}: spot at ({', '.join(f'{v:.4g}' for v in lugar)})"
                    salida.append(Finding("spot weld", k, None, diametro, texto, point=lugar, drawing=soldadura.disco(p, n, diametro)))
        return salida

    def cordones(self, bodies, mayor):
        from . import soldadura

        salida, ids = [], {v for x, *_ in self.m._cordones for v in x.ids}
        cordones = [f for v in ids for f in caras_de(v)]
        for a, b in self.pares(bodies, mayor):
            if {a, b} & ids:
                continue
            caras = {v: set(caras_de(v)) for v in (a, b)}
            for v, r in soldadura.rincones(caras, a, b, self._frente(a, b, mayor), mayor + CERO):
                medio = self.m._muestra(1, r.arista)[4]
                if any(np.linalg.norm(np.array(gmsh.model.getClosestPoint(2, f, list(medio))[0]) - medio) <= self.tol for f in cordones):
                    continue  # ya tiene su cordón
                k = (self.de[a], self.de[b]) if v == a else (self.de[b], self.de[a])
                largo = gmsh.model.occ.getMass(1, r.arista)
                falla = "" if gmsh.model.getType(1, r.arista) in ("Line", "Circle") else "a bead follows only straight or circular edges"
                texto = f"{k[0].name} on {k[1].name}: length {largo:.4g}"
                salida.append(Finding("weld", k, None, largo, texto, edges=self.caras({r.arista}, k[:1], 1), problem=falla))
        return salida

    # ---- vigas ----------
    def vigas(self, bodies):
        """Cuerpos rectos de sección constante, al menos tres veces más largos que anchos."""
        from . import vigas

        salida = []
        for c in self.vivos if not bodies else self.m._lista(bodies):
            if len(c.ids) != 1:
                continue
            (v,) = c.ids
            t = vigas.tramo(v, calcular=False)
            if t is None or t.largo < 3 * t.ancho:
                continue
            m = next(iter(self.m.materials.values())) if len(self.m.materials) == 1 else self.m.materials.get(self.m._material_de.get(v))
            sin = v not in self.m._material_de and len(self.m.materials) != 1
            texto = f"{c.name}: length {t.largo:.4g}, section area {t.propiedades.A:.4g}"
            falla = "assign a material to it first" if sin else ""
            if m and not falla and (m.E is None or not (m.E.constante and m.nu.constante)):
                falla = "its material needs a constant E and nu"
            salida.append(Finding("beam", (c,), self.caras(caras_de(v), (c,)), t.largo, texto, problem=falla))
        return salida

    # ---- agujeros ---------------------------------------------------------------------
    def agujeros(self, bodies, mayor):
        salida = []
        partidos = {i for p in self.pegados for i in p}
        for v in sorted(self.cuerpos(bodies)):
            c = self.de[v]
            for caras, radio in self._agujeros_de(v):
                if mayor is not None and radio > mayor * (1 + 1e-6):
                    continue
                falla = ""
                if v in partidos or len(c.ids) != 1:
                    falla = "fill it before splitting or bonding the body"
                elif (r := sin_caras(v, sorted(caras))) is None:
                    falla = "it cannot be filled on its own, because of the shape around it"
                else:
                    gmsh.model.occ.remove([(3, r)], recursive=True)
                    gmsh.model.occ.synchronize()
                texto = f"{c.name}: hole, diameter {2 * radio:.4g}"
                salida.append(Finding("hole", (c,), self.caras(caras, (c,)), radio, texto, problem=falla))
        return salida

    @staticmethod
    def _cilindro(v, f):
        """(punto del eje, dirección, radio, puntos en sus dos lados y en medio) si la cara es el interior de un agujero."""
        g = gmsh.model
        (u0, t0), (u1, t1) = g.getParametrizationBounds(2, f)
        uv = [[u0 + x * (u1 - u0), (t0 + t1) / 2] for x in (0.3, 0.6)]
        p = np.array([g.getValue(2, f, q) for q in uv])
        n = np.array([g.getNormal(f, q) for q in uv])
        a, b = g.getPrincipalCurvatures(f, uv[0])[:2]
        curva = max(abs(a[0]), abs(b[0]))
        if curva <= 0:
            return None
        r = 1 / curva
        # Hacia el eje, los dos puntos llegan al mismo lugar; hacia afuera, no.
        signo = min((1, -1), key=lambda s: np.linalg.norm((p[0] + s * r * n[0]) - (p[1] + s * r * n[1])))
        dentro = signo * n[0]
        if g.isInside(3, v, list(p[0] + 1e-3 * r * dentro)):
            return None  # hay material hacia el eje: es una saliente o un redondeo hacia afuera
        eje = np.array(g.getDerivative(2, f, uv[0])[3:])
        medio = np.array(g.getValue(2, f, [(u0 + u1) / 2, (t0 + t1) / 2]))
        return p[0] + r * dentro, eje / np.linalg.norm(eje), r, (medio, abs(u1 - u0))

    @staticmethod
    def _da_la_vuelta(c, tramos):
        """Si los tramos (punto medio, ángulo) cubren el círculo completo alrededor del eje de `c`."""
        x = tramos[0][0] - c[0]
        x = x - (x @ c[1]) * c[1]
        x /= np.linalg.norm(x)
        y = np.cross(c[1], x)
        medios = [(math.atan2((p - c[0]) @ y, (p - c[0]) @ x), a / 2 + 1e-6) for p, a in tramos]
        return all(
            any(abs((t - m + math.pi) % (2 * math.pi) - math.pi) <= a for m, a in medios)
            for t in np.linspace(-math.pi, math.pi, 721)
        )

    def _sigue_el_eje(self, v, f, c):
        """Si es una cara cónica o redondeada alrededor del eje, con el hueco hacia adentro."""
        g = gmsh.model
        if g.getType(2, f) == "Plane":
            return False
        (u0, t0), (u1, t1) = g.getParametrizationBounds(2, f)
        for x, y in ((0.2, 0.3), (0.5, 0.6), (0.8, 0.5)):
            uv = [u0 + x * (u1 - u0), t0 + y * (t1 - t0)]
            p, n = np.array(g.getValue(2, f, uv)), np.array(g.getNormal(f, uv))
            radial = p - c[0] - ((p - c[0]) @ c[1]) * c[1]
            r = np.linalg.norm(radial)
            if r <= self.tol or abs(np.cross(radial / r, n) @ c[1]) > 1e-4:
                return False
            if g.isInside(3, v, list(p - 1e-3 * radial)):
                return False
        return True

    def _agujeros_de(self, v):
        """[(caras, radio mayor)] de los agujeros redondos de un volumen, con su fondo, escalones y avellanados."""
        caras = caras_de(v)
        aristas = {f: {int(t) for t in gmsh.model.getAdjacencies(2, f)[1]} for f in caras}
        veces = {}
        for s in aristas.values():
            for e in s:
                veces[e] = veces.get(e, 0) + 1
        # Un cilindro puede estar partido en varias caras: cuentan juntas las del mismo eje y radio que se tocan.
        partes = []
        for f in caras:
            if gmsh.model.getType(2, f) == "Cylinder" and (c := self._cilindro(v, f)):
                partes.append(({f}, c))
        grupos = []  # (caras, radio, eje)
        while partes:
            juntas, c = partes.pop()
            tramos, crece = [c[3]], True
            while crece:
                crece = False
                for x in list(partes):
                    fs, k = x
                    fuera = np.linalg.norm(np.cross(k[0] - c[0], c[1]))
                    mismo = abs(k[2] / c[2] - 1) < 1e-4 and fuera < 1e-4 * c[2] and abs(k[1] @ c[1]) > 1 - 1e-6
                    if mismo and any(aristas[i] & aristas[j] for i in juntas for j in fs):
                        juntas, crece = juntas | fs, True
                        tramos.append(k[3])
                        partes = [y for y in partes if y is not x]
            if self._da_la_vuelta(c, tramos):
                grupos.append((juntas, c[2], c))
        usadas = {f for g, *_ in grupos for f in g}
        cambia = True
        while cambia:
            cambia = False
            for f in caras:
                suyas = {e for e in aristas[f] if veces[e] > 1}
                if f in usadas or not suyas:
                    continue
                tocan = [g for g in grupos if any(suyas & aristas[i] for i in g[0])]
                # El fondo y los escalones son las caras cuyas aristas son todas de los agujeros (o solo suyas).
                if tocan and (
                    suyas <= {e for g in tocan for i in g[0] for e in aristas[i]} or self._sigue_el_eje(v, f, tocan[0][2])
                ):
                    grupos = [g for g in grupos if not any(g is t for t in tocan)]
                    grupos.append(({f}.union(*(g[0] for g in tocan)), max(g[1] for g in tocan), tocan[0][2]))
                    usadas.add(f)
                    cambia = True
        return [(g, r) for g, r, _ in grupos]

    # ---- detalles de cada cuerpo ---------------------------------------------------------
    def detalles(self, bodies, kind, medir, texto, corregir, dim=1, valor=max):
        """Hallazgos dentro de cada cuerpo.

        `medir(sólido, pieza)` devuelve [(formas, valor, *otros)] y `corregir(sólido, formas)` prueba si se puede.
        """
        from . import reparacion

        ids = sorted(self.cuerpos(bodies))
        if not ids:
            return []
        forma, salida, inicio = reparacion.desde_gmsh(), [], time.monotonic()

        def falla_al_corregir(s, formas):
            try:
                return corregir(s, formas) is None
            except Exception:  # un error de OpenCASCADE en un detalle no debe esconder los demás
                return True

        partidos = {i for p in self.pegados for i in p}
        for v in ids:
            c, p = self.de[v], reparacion.Pieza(v, forma)
            for k, (formas, medida, *otros) in enumerate(medir(p.solido, p)):
                falla = ""
                if v in partidos or len(c.ids) != 1:
                    falla = "fix it before splitting or bonding the body"
                elif k < 100 and time.monotonic() - inicio < PRUEBAS and falla_al_corregir(p.solido, formas):
                    falla = "it cannot be fixed on its own, because of the shape around it"
                sel = self.caras(p.ids(formas, dim), (c,), dim)
                salida.append(Finding(
                    kind, (c,), sel if dim == 2 else None, medida, f"{c.name}: {texto(medida, len(formas), *otros)}",
                    problem=falla, edges=sel if dim == 1 else None,
                ))  # fmt: skip
        return salida

    def chico(self, pieza, pedido):
        """Tamaño desde el que un detalle es pequeño: 1% del modelo, sin pasar del 10% del grueso del cuerpo."""
        return min(0.01 * self.talla, 0.1 * pieza.espesor) if pedido is None else pedido

    def aristas_cortas(self, bodies, mayor):
        from . import reparacion as r

        def medir(s, p):
            return r.cortas_juntas(s, self.chico(p, mayor))

        def texto(x, n):
            return f"edge of length {x:.4g}" if n == 1 else f"{n} edges at the ends of a sliver, length {x:.4g}"

        return self.detalles(bodies, "short edge", medir, texto, r.colapsar_aristas)

    def caras_chicas(self, bodies, mayor):
        from . import reparacion as r

        def medir(s, p):
            return [([f], x) for f, x in r.chicas(s, self.chico(p, mayor))]

        return self.detalles(bodies, "small face", medir, lambda x, n: f"face of width {x:.4g}", r.quitar_caras_chicas, 2)

    def aristas_partidas(self, bodies):
        from . import reparacion as r

        def medir(s, p):
            return [(g, sum(r.medida(e, 1)[0] for e in g)) for g in r.partidas(s)]

        return self.detalles(bodies, "split edge", medir, lambda x, n: f"edge of length {x:.4g} in {n} parts", r.unir_aristas)

    def aristas_sobrantes(self, bodies):
        from . import reparacion as r

        def medir(s, p):
            return [(g, sum(r.medida(e, 1)[0] for e in g)) for g, _ in r.sobrantes(s)]

        def texto(x, n):
            return f"{n} edge{'s' * (n > 1)} inside one surface, length {x:.4g}"

        return self.detalles(bodies, "extra edge", medir, texto, r.quitar_aristas)

    def aristas_imprecisas(self, bodies, menor):
        from . import reparacion as r

        def medir(s, p):
            return [([e], x) for e, x in r.imprecisas(s, 1e-6 * self.talla if menor is None else menor)]

        return self.detalles(bodies, "inexact edge", medir, lambda x, n: f"edge {x:.3g} away from its faces", r.precisar_aristas)

    def caras_danadas(self, bodies):
        from . import reparacion as r

        def medir(s, p):
            return [([f], r.ancho_de(f)) for f in r.danadas(s)]

        return self.detalles(bodies, "bad face", medir, lambda x, n: "face with a geometric error", r.reparar_caras, 2)

    def caras_suaves(self, bodies, angulo):
        from . import reparacion as r

        def medir(s, p):
            return r.suaves(s, angulo)

        def corregir(s, fs):
            return r.unir_caras(s, fs, DESVIO * self.talla)

        return self.detalles(bodies, "smooth faces", medir, lambda x, n: f"two faces that meet at {x:.3g} degrees", corregir, 2)


PRUEBAS = 15  # segundos que una búsqueda dedica a probar si cada detalle se puede corregir
DESVIO = 0.005  # cuánto puede separarse de las originales una cara que reemplaza a varias, respecto al tamaño del modelo


class Sueltas:
    """Búsquedas en las superficies importadas que todavía no forman un sólido."""

    def __init__(self, modelo):
        self.m = modelo

    def _cada_una(self):
        for s in self.m.surfaces:
            if s.pieces:
                ks = sorted(s.pieces)
                yield s, ks, [s.pieces[k] for k in ks]

    def costuras(self, tolerancia):
        from . import reparacion as r

        salida = []
        for s, ks, caras in self._cada_una():
            antes = {frozenset(g) for g in s.groups()}
            for mapa, solidos, abiertos in r.coser(caras, tolerancia or s.tolerance):
                suyas = tuple(ks[k] for k in mapa)
                if not solidos and (len(suyas) == 1 or frozenset(suyas) in antes):
                    continue
                n = f"{len(suyas)} face{'s' * (len(suyas) > 1)}"
                que = f"that join, with {len(abiertos)} open edges"
                if solidos:
                    que = "that close a solid" if len(solidos) == 1 else f"that close {len(solidos)} solids"
                falla = "" if solidos or abiertos else "its faces cross or overlap, and do not enclose a volume"
                salida.append(Finding("stitch", (), None, len(suyas), f"{s.name}: {n} {que}", problem=falla, surfaces=s,
                                      pieces=suyas, closes=len(solidos)))  # fmt: skip
        return salida

    def rendijas(self, mayor):
        from . import reparacion as r

        salida = []
        for s, ks, caras in self._cada_una():
            for a, b, d, aristas, t in r.rendijas(caras, s.tolerance, 0.01 * s.size if mayor is None else mayor):
                salida.append(Finding("surface gap", (), None, d, f"{s.name}: gap {d:.4g} between two faces", surfaces=s,
                                      pieces=tuple(dict.fromkeys((ks[a], ks[b]))), lines=tuple(aristas), tolerance=1.05 * t))  # fmt: skip
        return salida

    def repetidas(self):
        from . import reparacion as r

        return [
            Finding("duplicate face", (), None, r.medida(caras[j], 2)[0], f"{s.name}: face repeated in the same place",
                    surfaces=s, pieces=(ks[j],))
            for s, ks, caras in self._cada_una() for _, j in r.repetidas(caras, s.tolerance)
        ]  # fmt: skip
