"""Espacios interiores de una pieza, o de varias que se tocan: huecos cerrados, agujeros y conductos.

Un hueco abierto se cierra con tapas: la misma superficie de la cara donde sale, sobre el contorno de la boca.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d, BRepClass3d_SolidClassifier
from OCP.BRepTools import BRepTools
from OCP.collections import List_TopoDS_Shape
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.gp import gp_Pnt, gp_Vec
from OCP.ShapeFix import ShapeFix_Face
from OCP.TopAbs import TopAbs_Orientation, TopAbs_State
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shape

from . import reparacion as rep
from .reparacion import CARA, CASCARA, CONTORNO, SOLIDO, Mapa, aristas_de, medida, partes, puntos_de, sana, vecinas, volumen

DENTRO = TopAbs_State.TopAbs_IN


@dataclass
class Cavidad:
    solido: TopoDS_Shape
    volumen: float
    centro: np.ndarray
    bocas: int  # cuántas tapas la cierran; 0 si es un hueco cerrado
    punto: np.ndarray  # uno cualquiera de su interior


def fundir(solidos):
    """Los cuerpos como si fueran uno solo. Los que no se tocan quedan aparte, en una lista de sólidos."""
    if len(solidos) == 1:
        return solidos
    a, b = List_TopoDS_Shape(), List_TopoDS_Shape()
    a.Append(solidos[0])
    for s in solidos[1:]:
        b.Append(s)
    f = BRepAlgoAPI_Fuse()
    f.SetArguments(a)
    f.SetTools(b)
    f.SetFuzzyValue(1e-7)
    f.Build()
    if not f.IsDone():
        return []
    f.SimplifyResult()
    return partes(f.Shape(), SOLIDO)


def _estado(s, p, tol=1e-9):
    return BRepClass3d_SolidClassifier(s, gp_Pnt(*map(float, p)), tol).State()


def _normal(cara, p):
    """Normal hacia afuera del sólido en el punto de la cara más cercano a p."""
    q = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), BRep_Tool.Surface_s(TopoDS.Face(cara)))
    u, v = q.LowerDistanceParameters()
    x, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    BRepAdaptor_Surface(TopoDS.Face(cara)).D1(u, v, x, du, dv)
    n = np.cross([du.X(), du.Y(), du.Z()], [dv.X(), dv.Y(), dv.Z()])
    n /= np.linalg.norm(n)
    return -n if cara.Orientation() == TopAbs_Orientation.TopAbs_REVERSED else n


def _es_boca(s, cara, lazo, tapa):
    """Si por ese contorno interior de la cara se entra a un hueco; el pie de una saliente también es un contorno."""
    e = max(aristas_de(lazo), key=lambda a: medida(a, 1)[0])
    p = puntos_de(e, 7)
    t = p[4] - p[2]
    n = _normal(cara, p[3])
    d = np.cross(n, t / np.linalg.norm(t))
    perimetro = sum(medida(a, 1)[0] for a in aristas_de(lazo))
    paso = 0.01 * min(np.linalg.norm(np.ptp(np.vstack([puntos_de(a) for a in aristas_de(lazo)]), axis=0)), 4 * medida(tapa, 2)[0] / perimetro)
    en_cara = BRepClass_FaceClassifier(TopoDS.Face(cara), gp_Pnt(*map(float, p[3] + paso * d)), 0.1 * paso).State() == DENTRO
    if en_cara:
        d = -d
    # Junto a la orilla y apenas por fuera de la cara: aire si es una boca, material si es una saliente.
    return _estado(s, p[3] + paso * d + 0.01 * paso * n) != DENTRO


def _tapa(cara, lazo, girada=False):
    """La parte de la superficie de una cara que encierra el contorno."""
    try:
        superficie = BRep_Tool.Surface_s(TopoDS.Face(cara))
        if girada:  # con la costura del lado opuesto, para que no cruce el contorno
            superficie = superficie.Rotated(_eje(cara), math.pi)
        f = BRepBuilderAPI_MakeFace(superficie, TopoDS.Wire(lazo), True)
        if not f.IsDone():
            return None
        f = f.Face()
        if not sana(f):  # le faltan las curvas del contorno en la superficie girada
            arreglo = ShapeFix_Face(f)
            arreglo.Perform()
            f = arreglo.Face()
        return f if sana(f) and 0 < abs(medida(f, 2)[0]) < 1e100 else None
    except Exception:  # OpenCASCADE no pudo cerrar ese contorno
        return None


def _eje(cara):
    a = BRepAdaptor_Surface(TopoDS.Face(cara))
    x = getattr(a, a.GetType().name.removeprefix("GeomAbs_"))()  # Cylinder, Cone, Sphere o Torus
    return x.Axis() if hasattr(x, "Axis") else x.Position().Axis()


def _cruzan_la_costura(f):
    """Contornos de los agujeros de una cara cerrada, como la de un cilindro, que pasan por su costura.

    Ahí el agujero no es un contorno aparte: se confunde con la orilla de la cara.
    """
    veces = Mapa()
    e = TopExp_Explorer(f, rep.ARISTA)
    while e.More():
        veces[e.Current()] = veces.get(e.Current(), 0) + 1
        e.Next()
    if all(n == 1 for _, n in veces.items()):
        return []
    propias = Mapa((a, True) for w in partes(f, CONTORNO) if not w.IsSame(BRepTools.OuterWire_s(TopoDS.Face(f))) for a in aristas_de(w))
    faltan = [a for a, n in veces.items() if n == 1 and a not in propias and not BRep_Tool.Degenerated_s(TopoDS.Edge(a))]
    try:
        eje = _eje(f)
    except (AttributeError, TypeError):
        return []
    c, d = rep._xyz(eje.Location()), rep._xyz(eje.Direction())
    r = []
    while faltan:
        lazo, crece = [faltan.pop()], True
        while crece:
            v = [x for a in lazo for x in partes(a, rep.VERTICE)]
            crece = [a for a in faltan if any(x.IsSame(y) for x in partes(a, rep.VERTICE) for y in v)]
            faltan = [a for a in faltan if not any(a is b for b in crece)]
            lazo += crece
        # La orilla de la cara da la vuelta al eje; un agujero, no.
        w = rep._lazo(lazo)
        if w is None:
            continue
        u = np.cross(d, np.eye(3)[np.abs(d).argmin()])
        x = [(puntos_de(a, 33) - c) @ np.array([u, np.cross(d, u)]).T for a in lazo]
        todos = np.vstack(x)
        abre = np.sort(np.arctan2(todos[:, 1], todos[:, 0]))
        if np.diff(np.r_[abre, abre[0] + 2 * math.pi]).max() > math.radians(20):
            r.append(w)
    return r


def _bocas(s):
    """[(cara, contorno interior, tapa)] de los contornos por los que se entra a un hueco."""
    r = []
    for f in partes(BRepClass3d.OuterShell_s(TopoDS.Solid(s)), CARA):
        for w in _cruzan_la_costura(f):
            tapa = _tapa(f, w, True)
            if tapa is not None and _es_boca(s, f, w, tapa):
                r.append((f, w, tapa))
        lazos = partes(f, CONTORNO)
        if len(lazos) < 2:
            continue
        fuera = BRepTools.OuterWire_s(TopoDS.Face(f))
        for w in lazos:
            if w.IsSame(fuera) or not aristas_de(w):
                continue
            tapa = _tapa(f, w)
            if tapa is not None and _es_boca(s, f, w, tapa):
                r.append((f, w, tapa))
    return r


def _separar(externa, caras, bocas):
    """(grupo de cada cara, cuántos hay, boca de cada arista): las caras que se recorren sin cruzar una boca."""
    corte = Mapa((e, k) for k, (_, w, _) in enumerate(bocas) for e in aristas_de(w))
    lados, grupo, numero = vecinas(externa, rep.ARISTA, CARA), Mapa(), 0
    for f in caras:
        if f in grupo:
            continue
        cola = [f]
        grupo[f] = numero
        while cola:
            for e in aristas_de(cola.pop()):
                for g in () if e in corte else lados.get(e, ()):
                    if g not in grupo:
                        grupo[g] = numero
                        cola.append(g)
        numero += 1
    return grupo, numero, corte


def buscar(s):
    """Las `Cavidad` de un sólido."""
    salida = []
    externa = BRepClass3d.OuterShell_s(TopoDS.Solid(s))
    for c in partes(s, CASCARA):
        if not c.IsSame(externa):
            _agregar(salida, s, rep._solido(rep.copia(c)), 0)
    bocas, caras = _bocas(s), partes(externa, CARA)
    puntos = [np.vstack([puntos_de(e) for e in aristas_de(f)] or [np.zeros((1, 3))]) for f in caras]
    todos = np.vstack(puntos)
    lejos = np.linalg.norm(todos - (todos.min(0) + todos.max(0)) / 2, axis=1).argmax()
    # La cara a la que pertenece el punto más alejado del centro está afuera.
    exterior = caras[int(np.searchsorted(np.cumsum([len(p) for p in puntos]), lejos, side="right"))]
    while True:
        grupo, numero, corte = _separar(externa, caras, bocas)
        # Un hueco que da a otro es parte de él: solo se tapan las bocas que salen al exterior.
        quedan = [x for x in bocas if grupo[x[0]] == grupo[exterior]]
        if len(quedan) == len(bocas):
            break
        bocas = quedan
    for g in range(numero):
        suyas = [f for f in caras if grupo[f] == g]
        borde = {corte[e] for f in suyas for e in aristas_de(f) if e in corte}
        if g == grupo[exterior] or not borde:
            continue
        piezas = [rep.copia(f) for f in suyas] + [bocas[k][2] for k in borde]
        talla = max(np.linalg.norm(np.ptp(np.vstack([puntos_de(e) for e in aristas_de(f)]), axis=0)) for f in piezas)
        try:
            hechos = [x for _, solidos, _ in rep.coser(piezas, 1e-6 * talla) for x in solidos]
        except Exception:
            continue
        for x in hechos:
            _agregar(salida, s, x, len(borde))
    return salida


def _agregar(salida, s, x, bocas):
    if x is None or not sana(x):
        return
    v, c = medida(x, 3)
    if v < 0:
        x, v = x.Reversed(), -v
    p = interior(x, c)
    if p is not None and _estado(s, p) != DENTRO:
        ruido = 1e-9 * v ** (1 / 3)
        salida.append(Cavidad(x, v, c, bocas, np.where(np.abs(p) < ruido, 0.0, p)))


def interior(x, centro):
    """Un punto de adentro del sólido: su centro, o si queda afuera, uno a media distancia entre dos de sus caras."""
    if _estado(x, centro) == DENTRO:
        return centro
    puntos = [p for f in partes(x, CARA) for p in rep._interior(f, 3)]
    mejor = None
    for i, p in enumerate(puntos[:60]):
        for q in puntos[i + 1 : 60]:
            m = (p + q) / 2
            d = np.linalg.norm(p - q)
            if (mejor is None or d < mejor[0]) and d > 0 and _estado(x, m) == DENTRO:
                mejor = d, m
    return None if mejor is None else mejor[1]


def contiene(cavidad, p):
    return _estado(cavidad.solido, p) == DENTRO


def comun(a, b):
    return partes(BRepAlgoAPI_Common(a, b).Shape(), SOLIDO)


def libre_de(cavidad, solidos):
    """El hueco sin lo que ocupen otros cuerpos: [sólidos]."""
    r = [cavidad.solido]
    for s in solidos:
        r = [y for x in r for y in partes(BRepAlgoAPI_Cut(x, s).Shape(), SOLIDO)]
    return [x for x in r if volumen(x) > 1e-9 * cavidad.volumen]


def dibujar(solido, talla):
    puntos, triangulos, *_ = rep.dibujar(partes(solido, CARA), talla)
    return puntos, triangulos
