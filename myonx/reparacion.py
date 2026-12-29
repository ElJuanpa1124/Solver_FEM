"""Repara sólidos y superficies importadas con OpenCASCADE (paquete OCP), que Gmsh solo ofrece en parte.

Los cuerpos pasan de Gmsh a OCP en un archivo BREP y vuelven igual. Aquí no se conoce el modelo:
todo recibe y devuelve formas de OpenCASCADE. Las correcciones devuelven None si no se pudieron hacer.
"""

from __future__ import annotations

import itertools
import tempfile
from pathlib import Path

import gmsh
import numpy as np

try:
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_Copy,
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeVertex,
        BRepBuilderAPI_MakeWire,
        BRepBuilderAPI_Sewing,
    )
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepLib import BRepLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeFilling
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Shape
    from OCP.GeomAPI import GeomAPI_IntSS, GeomAPI_PointsToBSpline, GeomAPI_ProjectPointOnCurve, GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.GProp import GProp_GProps
    from OCP.ShapeBuild import ShapeBuild_ReShape
    from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Shape, ShapeFix_Solid
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.collections import Array1_gp_Pnt
    from OCP.TopAbs import TopAbs_Orientation, TopAbs_ShapeEnum
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
except ImportError as e:  # pragma: no cover
    raise ImportError(f"the repair tools need the package cadquery-ocp-novtk: {e}") from None

SOLIDO, CASCARA, CARA, CONTORNO, ARISTA, VERTICE = (
    getattr(TopAbs_ShapeEnum, f"TopAbs_{n}") for n in ("SOLID", "SHELL", "FACE", "WIRE", "EDGE", "VERTEX")
)
DIRECTA = TopAbs_Orientation.TopAbs_FORWARD


# ---- lo básico --------------------------------------------------------------------
class Mapa:
    """Diccionario de formas que no distingue su orientación."""

    def __init__(self, pares=()):
        self._d = {}
        for k, v in pares:
            self[k] = v

    def _caja(self, s):
        return self._d.setdefault(hash(s.Oriented(DIRECTA)), [])

    def __setitem__(self, s, v):
        caja = self._caja(s)
        for x in caja:
            if x[0].IsSame(s):
                x[1] = v
                return
        caja.append([s, v])

    def get(self, s, defecto=None):
        return next((v for x, v in self._d.get(hash(s.Oriented(DIRECTA)), ()) if x.IsSame(s)), defecto)

    def __getitem__(self, s):
        r = self.get(s, self)
        if r is self:
            raise KeyError(s)
        return r

    def __contains__(self, s):
        return self.get(s, self) is not self

    def items(self):
        return [tuple(x) for c in self._d.values() for x in c]

    def __len__(self):
        return sum(map(len, self._d.values()))


def partes(s, clase):
    """Las subformas de una clase, sin repetir, en el orden en que aparecen."""
    e, vistas, r = TopExp_Explorer(s, clase), Mapa(), []
    while e.More():
        x = e.Current()
        if x not in vistas:
            vistas[x] = True
            r.append(x)
        e.Next()
    return r


def aristas_de(s):
    return [e for e in partes(s, ARISTA) if not BRep_Tool.Degenerated_s(TopoDS.Edge(e))]


def juntar(formas):
    b, c = BRep_Builder(), TopoDS_Compound()
    b.MakeCompound(c)
    for x in formas:
        b.Add(c, x)
    return c


def medida(s, dim):
    """(longitud, área o volumen; centro)."""
    p = GProp_GProps()
    {1: BRepGProp.LinearProperties_s, 2: BRepGProp.SurfaceProperties_s, 3: BRepGProp.VolumeProperties_s}[dim](s, p)
    c = p.CentreOfMass()
    return p.Mass(), np.array([c.X(), c.Y(), c.Z()])


def volumen(s):
    return medida(s, 3)[0]


def _xyz(p):
    return np.array([p.X(), p.Y(), p.Z()])


def puntos_de(arista, n=9):
    c = BRepAdaptor_Curve(TopoDS.Edge(arista))
    return np.array([_xyz(c.Value(t)) for t in np.linspace(c.FirstParameter(), c.LastParameter(), n)])


def lugar(vertice):
    return _xyz(BRep_Tool.Pnt_s(TopoDS.Vertex(vertice)))


def vecinas(s, de, a):
    """Mapa {subforma de clase `de`: [las de clase `a` que la contienen]}."""
    r = Mapa()
    for x in partes(s, a):
        for y in partes(x, de):
            r[y] = [*r.get(y, []), x]
    return r


def leer(ruta):
    s = TopoDS_Shape()
    if not BRepTools.Read_s(s, str(ruta), BRep_Builder()):
        raise OSError(f"could not read {ruta}")
    return s


def escribir(s, ruta):
    BRepTools.Write_s(s, str(ruta))


def copia(s):
    """Copia que no comparte nada con la original."""
    return BRepBuilderAPI_Copy(s).Shape()


def sana(s):
    return BRepCheck_Analyzer(s).IsValid()


# ---- ida y vuelta con Gmsh ------------------------------------------------------------
def _rasgos(formas, dim):
    def uno(s):
        if dim == 1:
            c = BRepAdaptor_Curve(TopoDS.Edge(s))
            medio = _xyz(c.Value((c.FirstParameter() + c.LastParameter()) / 2))
            return [medida(s, 1)[0], *medio]
        m, c = medida(s, dim)
        return [m, *c]

    return np.array([uno(s) for s in formas]).reshape(-1, 4)


def _rasgos_gmsh(ids, dim):
    def uno(i):
        c = gmsh.model.occ.getCenterOfMass(dim, i)
        if dim == 1:
            (a,), (b,) = gmsh.model.getParametrizationBounds(1, i)
            c = gmsh.model.getValue(1, i, [(a + b) / 2])
        return [gmsh.model.occ.getMass(dim, i), *c]

    return np.array([uno(i) for i in ids]).reshape(-1, 4)


def emparejar(formas, ids, dim):
    """Mapa {forma: número de Gmsh}. Las reconoce por su medida y su lugar."""
    from scipy.optimize import linear_sum_assignment

    if not formas or not ids:
        return Mapa()
    a, b = _rasgos(formas, dim), _rasgos_gmsh(ids, dim)
    raiz = {1: 1.0, 2: 0.5, 3: 1 / 3}[dim]
    for x in (a, b):
        x[:, 0] = np.abs(x[:, 0]) ** raiz
    d = np.abs(a[:, None] - b[None]).max(2)
    return Mapa((formas[i], ids[j]) for i, j in zip(*linear_sum_assignment(d)))


def desde_gmsh():
    """La forma completa del modelo actual de Gmsh."""
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / "m.brep"
        gmsh.write(str(ruta))
        return leer(ruta)


def a_gmsh(s):
    """Agrega un sólido al modelo actual y devuelve su número."""
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / "s.brep"
        escribir(s, ruta)
        r = gmsh.model.occ.importShapes(str(ruta))
    (v,) = [t for dim, t in r if dim == 3]
    try:
        gmsh.model.occ.synchronize()
    except Exception:
        gmsh.model.occ.remove([(3, v)], recursive=True)
        gmsh.model.occ.synchronize()
        raise
    return v


class Pieza:
    """Un volumen de Gmsh con su forma en OCP y la correspondencia de caras y aristas."""

    def __init__(self, v, forma=None):
        todas = partes(forma or desde_gmsh(), SOLIDO)
        a, b = _rasgos(todas, 3), _rasgos_gmsh([v], 3)
        for x in (a, b):
            x[:, 0] = np.cbrt(np.abs(x[:, 0]))
        self.v, self.solido = v, todas[int(np.abs(a - b).max(1).argmin())]
        fs = sorted({int(t) for t in gmsh.model.getAdjacencies(3, v)[1]})
        es = sorted({int(t) for f in fs for t in gmsh.model.getAdjacencies(2, f)[1]})
        self.caras = emparejar(partes(self.solido, CARA), fs, 2)
        self.aristas = emparejar(aristas_de(self.solido), es, 1)

    def formas(self, ids, dim):
        mapa = self.caras if dim == 2 else self.aristas
        return [s for s, i in mapa.items() if i in ids]

    def ids(self, formas, dim):
        mapa = self.caras if dim == 2 else self.aristas
        return {mapa[s] for s in formas if s in mapa}

    @property
    def espesor(self):
        """Medida del grueso del sólido, que no depende de cómo esté girado."""
        return 2 * abs(volumen(self.solido)) / max(medida(self.solido, 2)[0], 1e-300)


def terminar(s, original, cambio=0.02):
    """El sólido corregido, si quedó cerrado, válido y con un volumen parecido al original; si no, None."""
    try:
        arreglo = ShapeFix_Shape(s)
        arreglo.Perform()
        solidos = partes(arreglo.Shape(), SOLIDO)
        if len(solidos) != 1:
            return None
        s = solidos[0]
        BRepLib.SameParameter_s(s, 1e-7, False)
    except Exception:  # OpenCASCADE encontró una arista o una cara sin tamaño
        return None
    antes, v = abs(volumen(original)), volumen(s)
    if v < 0:
        s, v = s.Reversed(), -v
    if any(len(c) != 2 for a, c in _lados(s)) or not sana(s) or abs(v - antes) > cambio * antes:
        return None
    return s


def _lados(s):
    """[(arista, caras a sus lados)]; una costura cuenta dos veces la suya."""
    r = Mapa()
    for f in partes(s, CARA):
        e = TopExp_Explorer(f, ARISTA)
        while e.More():
            if not BRep_Tool.Degenerated_s(TopoDS.Edge(e.Current())):
                r[e.Current()] = [*r.get(e.Current(), []), f]
            e.Next()
    return r.items()


# ---- aristas partidas y sobrantes -------------------------------------------------------
def _unificar(s, aristas, caras, conservar=()):
    u = ShapeUpgrade_UnifySameDomain(s, aristas, caras, False)
    for x in conservar:
        u.KeepShape(x)
    u.Build()
    return u.Shape(), u.History()


def _unidos(h, formas):
    """Grupos de dos o más formas que el historial convierte en la misma."""
    r = Mapa()
    for x in formas:
        for y in h.Modified(x):
            r[y] = [*r.get(y, []), x]
    return [g for _, g in r.items() if len(g) > 1]


def partidas(s):
    """Grupos de aristas que son una sola, partida por vértices que no hacen falta."""
    return _unidos(_unificar(s, True, False)[1], aristas_de(s))


def _conservar(s, si):
    """Los vértices que no cumplen `si(aristas que llegan a él)`."""
    return [v for v, es in vecinas(s, VERTICE, ARISTA).items() if not si(es)]


def unir_aristas(s, elegidas):
    """Quita los vértices que están entre dos aristas elegidas."""
    m = Mapa((e, True) for e in elegidas)
    r = _unificar(s, True, False, _conservar(s, lambda es: len(es) <= 2 and all(e in m for e in es)))[0]
    return terminar(r, s) if len(aristas_de(r)) < len(aristas_de(s)) else None


def sobrantes(s):
    """Grupos de aristas que separan caras de la misma superficie: [(aristas, caras a sus lados)]."""
    h = _unificar(s, False, True)[1]
    grupos = []
    for caras in _unidos(h, partes(s, CARA)):
        suyas = Mapa((f, True) for f in caras)
        for e, lados in _lados(s):
            if len(lados) == 2 and not lados[0].IsSame(lados[1]) and all(f in suyas for f in lados):
                par = [g for g in grupos if all(any(f.IsSame(x) for x in g[1]) for f in lados)]
                if par:
                    par[0][0].append(e)
                else:
                    grupos.append(([e], lados))
    return grupos


def misma_superficie(s, caras):
    """Si unas caras vecinas están en la misma superficie."""
    return any(all(any(f.IsSame(x) for x in lados) for f in caras) for _, lados in sobrantes(s))


def quitar_aristas(s, elegidas):
    """Une las caras a los lados de esas aristas, que deben ser de la misma superficie."""
    m = Mapa((e, True) for e in elegidas)
    tocados = Mapa((v, True) for e in elegidas for v in partes(e, VERTICE))
    conservar = [e for e in aristas_de(s) if e not in m]
    # Los vértices en que terminaban esas aristas también sobran; los demás se quedan.
    conservar += [v for v in partes(s, VERTICE) if v not in tocados]
    r = _unificar(s, False, True, conservar)[0]
    if len(partes(r, CARA)) >= len(partes(s, CARA)):
        return None
    limpio = _unificar(r, True, False, [v for v in partes(r, VERTICE) if v not in tocados])[0]
    return terminar(limpio, s) or terminar(r, s)


# ---- detalles pequeños ---------------------------------------------------------------------
def _grupos_de_aristas(aristas):
    """Aristas agrupadas por los vértices que comparten: [(aristas, vértices)]."""
    grupos = []
    for e in aristas:
        vs = partes(e, VERTICE)
        tocan = [g for g in grupos if any(v in g[1] for v in vs)]
        nuevo = [e], Mapa((v, True) for v in vs)
        for g in tocan:
            nuevo[0].extend(g[0])
            for v, _ in g[1].items():
                nuevo[1][v] = True
        grupos = [g for g in grupos if not any(g is t for t in tocan)] + [nuevo]
    return grupos


def _vertice(p, tol):
    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()
    BRep_Builder().UpdateVertex(v, float(tol))
    return v


def _colapsar(ctx, aristas):
    """Pide a `ctx` cambiar cada cadena de aristas por un solo vértice en su centro."""
    for es, vs in _grupos_de_aristas(aristas):
        p = np.array([lugar(v) for v, _ in vs.items()])
        lejos = np.vstack([puntos_de(e) for e in es])
        centro = p.mean(0)
        nuevo = _vertice(centro, 1.001 * np.linalg.norm(lejos - centro, axis=1).max() + 1e-7)
        for e in es:
            ctx.Remove(e)
        for v, _ in vs.items():
            ctx.Replace(v.Oriented(DIRECTA), nuevo.Oriented(DIRECTA))


def _tiras(s, ancho):
    """Reemplaza cada cara que quedó entre dos cadenas de aristas casi iguales por una de ellas. None si no puede."""
    while True:
        tira = next((f for f in partes(s, CARA) if ancho_de(f) <= ancho and _dos_lados(f)), None)
        if tira is None:
            return s
        una, otra = sorted(_dos_lados(tira), key=len)
        if len(una) != 1:
            return None
        ctx = ShapeBuild_ReShape()
        ctx.Remove(tira)
        _cambiar_arista(ctx, una[0], otra, ancho)
        s = ctx.Apply(s)


def _dos_lados(f):
    """Las dos cadenas de aristas que forman el contorno de una tira, o None."""
    contornos = [aristas_de(w) for w in partes(f, CONTORNO)]
    if len(contornos) == 2:
        return contornos if all(contornos) else None
    if len(contornos) != 1 or len(contornos[0]) < 2:
        return None
    es = contornos[0]
    vs = [v for v, _ in vecinas(juntar(es), VERTICE, ARISTA).items()]
    if len(es) == 2:
        return [es[:1], es[1:]]
    # Los extremos de la tira son los dos vértices más alejados.
    a, b = max(itertools.combinations(vs, 2), key=lambda p: np.linalg.norm(lugar(p[0]) - lugar(p[1])))
    cadenas = _grupos_sin(es, (a, b))
    return cadenas if len(cadenas) == 2 else None


def _grupos_sin(aristas, cortes):
    """Cadenas de aristas que quedan al separarlas en los vértices de `cortes`."""
    grupos = []
    for e in aristas:
        vs = [v for v in partes(e, VERTICE) if not any(v.IsSame(c) for c in cortes)]
        tocan = [g for g in grupos if any(v.IsSame(x) for v in vs for x in g[1])]
        grupos = [g for g in grupos if not any(g is t for t in tocan)]
        grupos.append((sum((g[0] for g in tocan), [e]), sum((g[1] for g in tocan), vs)))
    return [g[0] for g in grupos]


def _cambiar_arista(ctx, vieja, nuevas, tol):
    """Pide a `ctx` poner `nuevas` en lugar de `vieja`, con el sentido que le toca."""
    a = puntos_de(vieja)
    for e in nuevas:  # la que queda pasa a servir a la superficie de la otra
        BRep_Builder().UpdateEdge(TopoDS.Edge(e), float(tol))
    if len(nuevas) == 1:
        b = puntos_de(nuevas[0])
        mismo = np.linalg.norm(a - b, axis=1).sum() <= np.linalg.norm(a - b[::-1], axis=1).sum()
        va, vb = (partes(x, VERTICE) for x in (vieja, nuevas[0]))
        if len(va) == len(vb) == 1 and not va[0].IsSame(vb[0]):
            ctx.Replace(va[0].Oriented(DIRECTA), vb[0].Oriented(DIRECTA))
        nueva = nuevas[0].Oriented(DIRECTA)
        ctx.Replace(vieja.Oriented(DIRECTA), nueva if mismo else nueva.Reversed())
        return
    w = BRepBuilderAPI_MakeWire()
    faltan, fin = list(nuevas), a[0]
    while faltan:  # en orden, desde el principio de la vieja
        e, al_reves = min(
            ((e, r) for e in faltan for r in (False, True)),
            key=lambda x: np.linalg.norm(puntos_de(x[0])[-1 if x[1] else 0] - fin),
        )
        faltan = [x for x in faltan if x is not e]
        fin = puntos_de(e)[0 if al_reves else -1]
        w.Add(TopoDS.Edge(e.Oriented(DIRECTA).Reversed() if al_reves else e.Oriented(DIRECTA)))
    ctx.Replace(vieja.Oriented(DIRECTA), w.Wire())


def ancho_de(f):
    """Ancho medio de una cara: el doble de su área entre su perímetro."""
    largo = sum(medida(e, 1)[0] for e in aristas_de(f))
    return 2 * abs(medida(f, 2)[0]) / largo if largo else 0.0


def cortas(s, mayor):
    """[(arista, longitud)] de las que no pasan de `mayor`."""
    r = [(e, medida(e, 1)[0]) for e in aristas_de(s)]
    return [x for x in r if x[1] <= mayor]


def colapsar_aristas(s, elegidas):
    """Convierte cada arista elegida en un punto. Las caras que se quedan sin ancho desaparecen."""
    ctx = ShapeBuild_ReShape()
    _colapsar(ctx, elegidas)
    largo = max(medida(e, 1)[0] for e in elegidas)
    r = _tiras(ctx.Apply(s), 1.5 * largo)
    return r and terminar(r, s)


def chicas(s, mayor):
    """[(cara, ancho)] de las que no pasan de `mayor`."""
    r = [(f, ancho_de(f)) for f in partes(s, CARA)]
    return [x for x in r if x[1] <= mayor]


def quitar_caras_chicas(s, elegidas):
    """Quita caras diminutas o muy angostas y junta las de alrededor."""
    ctx, colapsan, tiras = ShapeBuild_ReShape(), Mapa(), []
    for f in elegidas:
        ancho, es = ancho_de(f), aristas_de(f)
        cortos = [e for e in es if medida(e, 1)[0] <= 3 * ancho]
        for e in cortos:
            colapsan[e] = True
        if len(cortos) < len(es):
            tiras.append(1.5 * ancho)
        else:
            ctx.Remove(f)
    _colapsar(ctx, [e for e, _ in colapsan.items()])
    r = ctx.Apply(s)
    if tiras:
        r = _tiras(r, max(tiras))
    if r is None or len(partes(r, CARA)) > len(partes(s, CARA)) - len(elegidas):
        return None
    return terminar(r, s)


# ---- aristas imprecisas ---------------------------------------------------------------------
def _a_superficie(sup, p):
    """(punto de la superficie más cercano, normal) o None."""
    q = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), sup)
    if not q.NbPoints():
        return None
    u, v = q.LowerDistanceParameters()
    a, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    sup.D1(u, v, a, du, dv)
    n = np.cross(_xyz(du), _xyz(dv))
    largo = np.linalg.norm(n)
    return _xyz(a), n / largo if largo else n


def _a_varias(sups, p):
    """El punto más cercano a `p` que está en todas esas superficies a la vez (mínimos cuadrados)."""
    p = np.array(p, float)
    for _ in range(30):
        q = [x for s in sups if (x := _a_superficie(s, p)) is not None]
        if not q:
            return p
        N, b = np.array([n for _, n in q]), np.array([n @ (a - p) for a, n in q])
        paso = np.linalg.lstsq(N, b, rcond=1e-4)[0]
        p += paso
        if np.linalg.norm(paso) < 1e-12 * (1 + np.linalg.norm(p)):
            break
    return p


def _superficie(f):
    return BRep_Tool.Surface_s(TopoDS.Face(f))


def desvio(arista, caras):
    """Cuánto se separa una arista de sus caras: de la superficie, de su curva sobre ella y de sus vértices."""
    e = TopoDS.Edge(arista)
    p = puntos_de(e, 11)
    r = max((min(np.linalg.norm(p[[0, -1]] - lugar(v), axis=1)) for v in partes(e, VERTICE)), default=0.0)
    for f in caras:
        sup = _superficie(f)
        for x in p:
            q = _a_superficie(sup, x)
            if q is not None:
                r = max(r, float(np.linalg.norm(q[0] - x)))
        plana = BRep_Tool.CurveOnSurface_s(e, TopoDS.Face(f), 0.0, 0.0)
        if plana is not None:
            uv = [plana.Value(t) for t in np.linspace(*_rango(e), 11)]
            r = max(r, float(np.linalg.norm([_xyz(sup.Value(a.X(), a.Y())) for a in uv] - p, axis=1).max()))
    return float(r)


def _rango(e):
    c = BRepAdaptor_Curve(TopoDS.Edge(e))
    return c.FirstParameter(), c.LastParameter()


def imprecisas(s, menor):
    """[(arista, desvío)] de las que no están en el cruce exacto de sus dos caras."""
    r = [(e, desvio(e, c)) for e, c in _lados(s)]
    return [x for x in r if x[1] > menor]


def _cruce(sups, a, b, medio, tol):
    """(curva, inicio, fin) del cruce de dos superficies, de `a` a `b` pasando cerca de `medio`."""
    x = GeomAPI_IntSS(*sups, 1e-7)
    mejor = None
    for k in range(1, x.NbLines() + 1 if x.IsDone() else 1):
        c, t, lejos = x.Line(k), [], 0.0
        for p in (a, medio, b):
            q = GeomAPI_ProjectPointOnCurve(gp_Pnt(*map(float, p)), c)
            if not q.NbPoints():
                break
            t.append(q.LowerDistanceParameter())
            lejos = max(lejos, q.LowerDistance())
        if len(t) == 3 and lejos <= tol and (mejor is None or lejos < mejor[0]):
            mejor = lejos, c, t
    if mejor is None:
        return None
    _, c, (t0, tm, t1) = mejor
    if c.IsPeriodic():
        # El tramo que pasa por el punto medio, en el sentido de la arista.
        T = c.Period()
        adelante = (tm - t0) % T
        total = (t1 - t0) % T or T
        if adelante > total:
            c = c.Reversed()
            t0, tm, t1 = (-t for t in (t0, tm, t1))
            t0 = _en_rango(c, t0, T)
            total = (_en_rango(c, t1, T) - t0) % T or T
        return c, t0, t0 + total
    if t0 > t1:
        t0, t1 = c.ReversedParameter(t0), c.ReversedParameter(t1)
        c = c.Reversed()
    return (c, t0, t1) if t1 > t0 else None


def _en_rango(c, t, T):
    a = c.FirstParameter()
    return a + (t - a) % T


def _por_puntos(sups, puntos):
    """Curva que pasa por esos puntos llevados a las dos superficies."""
    p = [_a_varias(sups, x) for x in puntos]
    lista = Array1_gp_Pnt(1, len(p))
    for i, x in enumerate(p, 1):
        lista.SetValue(i, gp_Pnt(*map(float, x)))
    c = GeomAPI_PointsToBSpline(lista, 3, 8, GeomAbs_Shape.GeomAbs_C2, 1e-7).Curve()
    return c, c.FirstParameter(), c.LastParameter()


def precisar_aristas(s, elegidas):
    """Vuelve a calcular cada arista como el cruce de sus dos caras, y mueve sus vértices al cruce de todas."""
    lados, caras = Mapa(_lados(s)), vecinas(s, VERTICE, CARA)
    ctx, vertices = ShapeBuild_ReShape(), Mapa()
    for e in elegidas:
        for v in partes(e, VERTICE):
            if v not in vertices:
                nuevo = _a_varias([_superficie(f) for f in caras[v]], lugar(v))
                # Las otras aristas que llegan ahí terminan donde estaba.
                lejos = [
                    min(np.linalg.norm(puntos_de(x, 2) - nuevo, axis=1))
                    for x in vecinas(s, VERTICE, ARISTA)[v] if not any(x.IsSame(y) for y in elegidas)
                ]  # fmt: skip
                vertices[v] = _vertice(nuevo, max([1e-7, *(1.001 * d for d in lejos)])), nuevo
    for e in elegidas:
        directa = TopoDS.Edge(e.Oriented(DIRECTA))
        va, vb = TopExp.FirstVertex_s(directa), TopExp.LastVertex_s(directa)
        (na, a), (nb, b) = vertices[va], vertices[vb]
        sups = [_superficie(f) for f in lados[e]]
        p = puntos_de(directa, 25)
        largo = medida(e, 1)[0]
        d = max(desvio(e, lados[e]), 1e-7)
        c = _cruce(sups, a, b, _a_varias(sups, p[12]), 1e-3 * largo + d) or _por_puntos(sups, [a, *p[1:-1], b])
        # Un vértice puede no quedar exactamente en la curva: su tolerancia lo cubre.
        for v, punto, t in ((na, a, c[1]), (nb, b, c[2])):
            BRep_Builder().UpdateVertex(v, float(max(BRep_Tool.Tolerance_s(v), 1.001 * np.linalg.norm(_xyz(c[0].Value(t)) - punto))))
        hecha = BRepBuilderAPI_MakeEdge(c[0], na, nb, float(c[1]), float(c[2]))
        if not hecha.IsDone():
            return None
        ctx.Replace(directa, hecha.Edge().Oriented(DIRECTA))
    for v, (nuevo, _) in vertices.items():
        ctx.Replace(v.Oriented(DIRECTA), nuevo.Oriented(DIRECTA))
    r = terminar(ctx.Apply(s), s)
    if r is None:
        return None
    # Tiene que haber mejorado.
    antes, d = max(x for _, x in [(e, desvio(e, lados[e])) for e in elegidas]), len(aristas_de(s))
    return r if len(aristas_de(r)) == d and len(imprecisas(r, 0.1 * antes)) <= len(imprecisas(s, 0.1 * antes)) - len(elegidas) else None


# ---- caras dañadas y caras por unir --------------------------------------------------------------
def danadas(s):
    """Las caras que OpenCASCADE considera mal formadas."""
    a = BRepCheck_Analyzer(s)
    return [] if a.IsValid() else [f for f in partes(s, CARA) if not a.IsValid(f)]


def reparar_caras(s, elegidas):
    """Corrige esas caras; las que no se dejan, se vuelven a construir sobre su contorno."""
    otras = Mapa((f, True) for f in danadas(s))
    for f in elegidas:
        otras[f] = False
    quedan = sum(v for _, v in otras.items())

    def sirve(r):
        return r if r is not None and len(danadas(r)) <= quedan else None

    def corregida(f):
        x = ShapeFix_Face(TopoDS.Face(f))
        x.Perform()
        x.FixOrientation()
        return x.Result()

    def aplicar(*maneras):
        ctx = ShapeBuild_ReShape()
        for f in elegidas:
            nueva = next((n for m in maneras if (n := m(f)) is not None), None)
            if nueva is None:
                return None
            ctx.Replace(f.Oriented(DIRECTA), nueva.Oriented(DIRECTA))
        return sirve(_terminar_reparado(ctx.Apply(s), s, quedan))

    # Si la superficie no pasa por su contorno, corregirla solo taparía el error con una tolerancia mayor.
    tol = 1e-5 * abs(volumen(s)) ** (1 / 3)
    lejos = Mapa((f, max(desvio(e, [f]) for e in aristas_de(f)) > tol) for f in elegidas)
    return (
        aplicar(lambda f: _sobre_contorno(f) if lejos[f] else None, corregida)
        or aplicar(corregida)
        or aplicar(_sobre_contorno)
    )


def _terminar_reparado(s, original, quedan):
    if not quedan:
        # El volumen de un sólido con una cara mala no es confiable: solo se pide que quede cerrado y válido.
        return terminar(s, original, cambio=np.inf)
    solidos = partes(s, SOLIDO)
    return solidos[0] if len(solidos) == 1 else None


def _sobre_contorno(f):
    """Cara nueva con el mismo contorno: plana si se puede y, si no, una superficie que pasa por sus aristas."""
    contornos = partes(f, CONTORNO)
    fuera = BRepTools.OuterWire_s(TopoDS.Face(f))
    if fuera.IsNull():
        return None
    plana = BRepBuilderAPI_MakeFace(fuera, True)
    if plana.IsDone():
        for w in contornos:
            if not w.IsSame(fuera):
                plana.Add(TopoDS.Wire(w))
        return plana.Face()
    if len(contornos) > 1:
        return None
    return _relleno(fuera, [])


def _relleno(contorno, puntos):
    x = BRepOffsetAPI_MakeFilling()
    for e in aristas_de(contorno):
        x.Add(TopoDS.Edge(e), GeomAbs_Shape.GeomAbs_C0, True)
    for p in puntos:
        x.Add(gp_Pnt(*map(float, p)))
    try:
        x.Build()
        if not x.IsDone():
            return None
        (cara,) = partes(x.Shape(), CARA)
    except Exception:
        return None
    nueva = BRepBuilderAPI_MakeFace(_superficie(cara), TopoDS.Wire(contorno), True)
    return nueva.Face() if nueva.IsDone() else None


def _interior(f, n=5):
    """Puntos y normales repartidos en una cara."""
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.gp import gp_Pnt2d
    from OCP.TopAbs import TopAbs_State

    s = BRepAdaptor_Surface(TopoDS.Face(f))
    r = []
    for u in s.FirstUParameter() + (np.arange(n) + 0.5) / n * (s.LastUParameter() - s.FirstUParameter()):
        for v in s.FirstVParameter() + (np.arange(n) + 0.5) / n * (s.LastVParameter() - s.FirstVParameter()):
            if BRepClass_FaceClassifier(TopoDS.Face(f), gp_Pnt2d(u, v), 1e-9).State() == TopAbs_State.TopAbs_IN:
                r.append(_xyz(s.Value(u, v)))
    return r


def _lazo(aristas):
    """Contorno cerrado que forman todas esas aristas, o None."""
    w, faltan, fin = BRepBuilderAPI_MakeWire(), list(aristas), None
    while faltan:
        e = next((x for x in faltan if fin is None or any(v.IsSame(fin) for v in partes(x, VERTICE))), None)
        if e is None:
            return None
        w.Add(TopoDS.Edge(e))
        if not w.IsDone():
            return None
        faltan = [x for x in faltan if x is not e]
        fin = next((v for v in partes(e, VERTICE) if fin is None or not v.IsSame(fin)), fin)
    return w.Wire() if w.IsDone() and w.Wire().Closed() else None


def unir_caras(s, elegidas, desvio_mayor):
    """Cambia un grupo de caras vecinas por una sola. Devuelve (sólido, cuánto se separa de las anteriores) o None."""
    m = Mapa((f, True) for f in elegidas)
    lados = _lados(s)
    dentro = [e for e, c in lados if len(c) == 2 and all(f in m for f in c) and not c[0].IsSame(c[1])]
    if r := quitar_aristas(s, dentro) if dentro else None:
        if len(partes(r, CARA)) == len(partes(s, CARA)) - len(elegidas) + 1:
            return r, 0.0
    borde = [e for e, c in lados if sum(f in m for f in c) == 1]
    contorno = _lazo(borde)
    if contorno is None:
        return None  # hay huecos, o las caras no son vecinas
    puntos = [p for f in elegidas for p in _interior(f)]
    nueva = _relleno(contorno, puntos)
    if nueva is None:
        return None
    sup = _superficie(nueva)
    lejos = max((float(np.linalg.norm(q[0] - p)) for p in puntos if (q := _a_superficie(sup, p))), default=0.0)
    if lejos > desvio_mayor:
        return None
    ctx = ShapeBuild_ReShape()
    ctx.Replace(elegidas[0], nueva)
    for f in elegidas[1:]:
        ctx.Remove(f)
    r = terminar(ctx.Apply(s), s)
    return (r, lejos) if r is not None and len(partes(r, CARA)) == len(partes(s, CARA)) - len(elegidas) + 1 else None


def angulo(arista, caras):
    """Mayor ángulo entre las normales de dos caras a lo largo de su arista, en grados."""
    r = 0.0
    for p in puntos_de(arista, 5):
        q = [_a_superficie(_superficie(f), p) for f in caras]
        if None in q:
            return 180.0
        n = [x[1] * (-1 if f.Orientation() != DIRECTA else 1) for x, f in zip(q, caras)]
        r = max(r, float(np.degrees(np.arccos(np.clip(n[0] @ n[1], -1, 1)))))
    return r


def suaves(s, mayor):
    """Parejas de caras vecinas que se siguen casi sin quiebre: [(caras, ángulo)]."""
    r = []
    for e, c in _lados(s):
        if len(c) == 2 and not c[0].IsSame(c[1]) and (a := angulo(e, c)) <= mayor:
            r.append((c, a))
    return r


# ---- superficies sueltas -------------------------------------------------------------------------
def coser(caras, tolerancia):
    """Une las caras por sus bordes. Devuelve [({posición: cara nueva}, sólido o None, bordes libres)] por grupo.

    Las posiciones son las de la lista `caras`.
    """
    x = BRepBuilderAPI_Sewing(float(tolerancia))
    for f in caras:
        x.Add(f)
    x.Perform()
    nuevas = [x.ModifiedSubShape(f) if x.IsModifiedSubShape(f) else f for f in caras]
    grupos = []
    for k, f in enumerate(nuevas):
        suyas = aristas_de(f)
        tocan = [g for g in grupos if any(e in g[1] for e in suyas)]
        nuevo = [k], Mapa((e, True) for e in suyas)
        for g in tocan:
            nuevo[0].extend(g[0])
            for e, _ in g[1].items():
                nuevo[1][e] = True
        grupos = [g for g in grupos if not any(g is t for t in tocan)] + [nuevo]
    cascaras = partes(x.SewedShape(), CASCARA)
    r = []
    for ks, _ in grupos:
        mapa = {k: nuevas[k] for k in sorted(ks)}
        s, abiertos = None, libres(list(mapa.values()))
        if not abiertos:
            suya = [c for c in cascaras if any(f.IsSame(nuevas[ks[0]]) for f in partes(c, CARA))]
            s = _solido(suya[0]) if suya else None
        r.append((mapa, s, abiertos))
    return r


def _solido(cascara):
    s = ShapeFix_Solid().SolidFromShell(TopoDS.Shell(cascara))
    arreglo = ShapeFix_Shape(s)
    arreglo.Perform()
    solidos = partes(arreglo.Shape(), SOLIDO)
    if len(solidos) != 1:
        return None
    s = solidos[0]
    if volumen(s) < 0:
        s = s.Reversed()
    return s


def libres(caras):
    """[(arista, posición de su cara)] de las que solo tienen una cara a un lado."""
    r = Mapa()
    for k, f in enumerate(caras):
        e = TopExp_Explorer(f, ARISTA)
        while e.More():
            if not BRep_Tool.Degenerated_s(TopoDS.Edge(e.Current())):
                r[e.Current()] = [*r.get(e.Current(), []), k]
            e.Next()
    return [(e, ks[0]) for e, ks in r.items() if len(ks) == 1]


def a_curva(arista, puntos):
    """Distancia de cada punto a una arista."""
    ini, fin = 0.0, 0.0
    c = BRepAdaptor_Curve(TopoDS.Edge(arista))
    ini, fin = c.FirstParameter(), c.LastParameter()
    curva = BRep_Tool.Curve_s(TopoDS.Edge(arista), ini, fin)
    r = []
    for p in puntos:
        q = GeomAPI_ProjectPointOnCurve(gp_Pnt(*map(float, p)), curva, ini, fin)
        d = [q.LowerDistance()] if q.NbPoints() else []
        r.append(min(d + [np.linalg.norm(_xyz(curva.Value(t)) - p) for t in (ini, fin)]))
    return np.array(r)


def _cajas(formas):
    p = [puntos_de(e) for e in formas]
    return np.array([x.min(0) for x in p]), np.array([x.max(0) for x in p])


def rendijas(caras, menor, mayor):
    """Bordes libres que casi coinciden: [(cara, cara, separación, aristas)], una por pareja de caras."""
    bordes = libres(caras)
    if not bordes:
        return []
    minimo, maximo = _cajas([e for e, _ in bordes])
    r = {}
    for i, j in itertools.combinations(range(len(bordes)), 2):
        (e, f), (g, h) = bordes[i], bordes[j]
        if (minimo[i] > maximo[j] + 2 * mayor).any() or (minimo[j] > maximo[i] + 2 * mayor).any():
            continue
        corta, larga = sorted((e, g), key=lambda x: medida(x, 1)[0])
        if medida(corta, 1)[0] <= 2 * mayor:
            continue  # tan corta como la rendija: no dice nada
        d = a_curva(larga, puntos_de(corta, 11)[1:-1])
        if menor < d.max() <= mayor:
            k = min(f, h), max(f, h)
            antes = r.get(k, (0.0, []))
            r[k] = max(antes[0], float(d.max())), [*antes[1], e, g]
    return [(a, b, d, es) for (a, b), (d, es) in sorted(r.items())]


def repetidas(caras, tol):
    """[(posición que se queda, posición que sobra)] de caras que ocupan el mismo lugar."""
    m = [medida(f, 2) for f in caras]
    r, sobran = [], set()
    for i, j in itertools.combinations(range(len(caras)), 2):
        if i in sobran or j in sobran or abs(m[i][0] - m[j][0]) > 1e-6 * abs(m[i][0]) + tol * abs(m[i][0]) ** 0.5:
            continue
        if np.linalg.norm(m[i][1] - m[j][1]) > tol:
            continue
        sup = _superficie(caras[j])
        q = [(_a_superficie(sup, p), p) for p in _interior(caras[i], 4)]
        borde = np.vstack([puntos_de(e) for e in aristas_de(caras[i])])
        suyas = aristas_de(caras[j])
        if all(x and np.linalg.norm(x[0] - p) <= tol for x, p in q) and (
            np.min([a_curva(e, borde) for e in suyas], axis=0) <= tol
        ).all():
            r.append((i, j))
            sobran.add(j)
    return r


def dibujar(caras, talla):
    """(puntos, triángulos, cara de cada uno, segmentos, arista de cada uno, [(arista, caras)]) para la vista."""
    todo = juntar(caras)
    BRepMesh_IncrementalMesh(todo, 2e-3 * talla, False, 0.3, False)
    puntos, triangulos, de, n = [], [], [], 0
    for k, f in enumerate(caras):
        loc = TopLoc_Location()
        t = BRep_Tool.Triangulation_s(TopoDS.Face(f), loc)
        if t is None:
            continue
        mueve = loc.Transformation()
        puntos += [_xyz(t.Node(i).Transformed(mueve)) for i in range(1, t.NbNodes() + 1)]
        tri = [t.Triangle(i).Get() for i in range(1, t.NbTriangles() + 1)]
        triangulos += [[n + a - 1, n + b - 1, n + c - 1] for a, b, c in tri]
        de += [k] * len(tri)
        n += t.NbNodes()
    segmentos, arista, cuales = [], [], aristas_de(todo)
    for k, e in enumerate(cuales):
        p = puntos_de(e, 2 if BRepAdaptor_Curve(TopoDS.Edge(e)).GetType().name == "GeomAbs_Line" else 25)
        puntos += list(p)
        segmentos += [[n + i, n + i + 1] for i in range(len(p) - 1)]
        arista += [k] * (len(p) - 1)
        n += len(p)
    return (
        np.array(puntos).reshape(-1, 3), np.array(triangulos, int).reshape(-1, 3), np.array(de, int),
        np.array(segmentos, int).reshape(-1, 2), np.array(arista, int), cuales,
    )  # fmt: skip
