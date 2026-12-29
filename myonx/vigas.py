"""Convierte sólidos alargados en vigas: su línea, su sección y los nudos donde se encuentran."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import gmsh
import numpy as np

from . import seccion
from .errores import ModelError
from .informe import informar

RECTO = 1e-6  # seno del ángulo que se perdona al comparar direcciones


@dataclass
class Tramo:
    """Un sólido de sección constante, cortado en cada extremo por un plano cualquiera."""

    volumen: int
    extremos: np.ndarray  # del eje, que pasa por el centroide de la sección
    propiedades: seccion.Propiedades
    y: np.ndarray  # dirección del peralte: la sección es más rígida al flexionarse en ese plano
    circular: bool

    @property
    def eje(self):
        d = self.extremos[1] - self.extremos[0]
        return d / np.linalg.norm(d)

    @property
    def largo(self):
        return float(np.linalg.norm(self.extremos[1] - self.extremos[0]))

    @property
    def ancho(self):
        """La mayor medida de la sección."""
        c = np.vstack(self.propiedades.contorno)
        return float(np.ptp(c, axis=0).max())


def _normales(f):
    """Normales de una cara en una cuadrícula de puntos, y si es plana."""
    g = gmsh.model
    (u0, v0), (u1, v1) = g.getParametrizationBounds(2, f)
    n = 1 if g.getType(2, f) == "Plane" else 7
    uv = [t for i in range(n) for j in range(n) for t in (u0 + (i + 0.5) / n * (u1 - u0), v0 + (j + 0.5) / n * (v1 - v0))]
    return np.array(g.getNormal(f, uv)).reshape(-1, 3), n == 1


def _direcciones(v):
    """Direcciones que podría tener el eje: las de las aristas rectas y las de los cilindros, de la más larga a la más corta."""
    from .revision import aristas_de, caras_de

    g, r = gmsh.model, []
    for a in aristas_de(v):
        if g.getType(1, a) == "Line":
            (t0,), (t1,) = g.getParametrizationBounds(1, a)
            p = np.array(g.getValue(1, a, [t0, t1])).reshape(2, 3)
            r.append(p[1] - p[0])
    for f in caras_de(v):
        if g.getType(2, f) == "Cylinder":
            (u0, v0), (u1, v1) = g.getParametrizationBounds(2, f)
            uv = [(u0 + u1) / 2, v0, (u0 + u1) / 2, v1]
            p = np.array(g.getValue(2, f, uv)).reshape(2, 3)
            r.append(p[1] - p[0])
    r.sort(key=lambda d: -np.linalg.norm(d))
    unicas = []
    for d in r:
        d = d / np.linalg.norm(d)
        if all(np.linalg.norm(np.cross(d, u)) > RECTO for u in unicas):
            unicas.append(d)
    return unicas


def tramo(v, calcular=True):
    """El `Tramo` de un volumen, o None si no es un prisma. Sin `calcular`, sus propiedades solo traen el área."""
    from .revision import caras_de

    caras = [(f, *_normales(f)) for f in caras_de(v)]
    for d in _direcciones(v):
        tapas = [(f, n[0], plana) for f, n, plana in caras if np.abs(n @ d).max() > RECTO]
        if len(tapas) == 2 and all(p and abs(n @ d) > 0.05 for _, n, p in tapas):
            if t := _cortar(v, d, tapas, calcular):
                return t
    return None


def _cortar(v, d, tapas, calcular):
    """Corta el volumen a lo ancho, donde no llegan sus tapas, y mide la sección."""
    o, g = gmsh.model.occ, gmsh.model
    puntos = [np.array(o.getCenterOfMass(2, f)) for f, *_ in tapas]
    if (puntos[1] - puntos[0]) @ d < 0:
        d = -d
    rangos = []
    for f, *_ in tapas:
        c = np.array(o.getBoundingBox(2, f)).reshape(2, 3)
        esquinas = np.array(list(itertools.product(*c.T)))
        # Los puntos de la tapa están en su plano; la caja solo limita hasta dónde llega.
        x = esquinas @ d
        aristas = [abs(a) for _, a in g.getBoundary([(2, f)], False, False)]
        p = np.vstack([_puntos_de(a, 9) for a in aristas]) @ d
        rangos.append((max(x.min(), p.min()), min(x.max(), p.max())))
    if rangos[0][1] >= rangos[1][0]:
        return None  # las tapas se cruzan: es muy corto para tener una sección completa
    centro = np.array(o.getCenterOfMass(3, v))
    en = centro + d * ((rangos[0][1] + rangos[1][0]) / 2 - centro @ d)
    caja = np.array(o.getBoundingBox(3, v)).reshape(2, 3)
    lado = 2 * float(np.linalg.norm(caja[1] - caja[0]))
    plano = o.addDisk(*en, lado, lado, zAxis=list(d))
    copia = o.copy([(3, v)])
    corte = []
    try:
        corte = o.intersect([(2, plano)], copia)[0]
        o.synchronize()
        corte = [x for x in corte if x[0] == 2]
        if len(corte) != 1:
            return None
        return _medir(v, d, corte[0][1], tapas, puntos, calcular)
    finally:
        vivos = set(o.getEntities())
        o.remove([x for x in (*corte, *copia, (2, plano)) if x in vivos], recursive=True)
        o.synchronize()


def _puntos_de(a, n):
    g = gmsh.model
    if g.getType(1, a) == "Line":
        n = 2
    (t0,), (t1,) = g.getParametrizationBounds(1, a)
    return np.array(g.getValue(1, a, list(np.linspace(t0, t1, n)))).reshape(-1, 3)


def _medir(v, d, f, tapas, puntos, calcular):
    o, g = gmsh.model.occ, gmsh.model
    A, c = o.getMass(2, f), np.array(o.getCenterOfMass(2, f))
    # El eje pasa por el centroide del corte y llega a los planos de las tapas.
    extremos = np.array([c + d * ((p - c) @ n) / (d @ n) for (_, n, _), p in zip(tapas, puntos)])
    largo = (extremos[1] - extremos[0]) @ d
    if not (largo > 0 and math.isclose(A * largo, o.getMass(3, v), rel_tol=1e-5)):
        return None
    lazos, circulos = [], True
    for vuelta in o.getCurveLoops(f)[1]:
        aristas = [int(a) for a in vuelta]
        circulos &= len(aristas) == 1 and g.getType(1, aristas[0]) == "Circle"
        lazos.append(_encadenar([_puntos_de(abs(a), 97 if len(vuelta) == 1 else 33) for a in aristas]))
    lazos.sort(key=lambda x: -np.linalg.norm(np.ptp(x, axis=0)))
    # Ejes de la sección: primero unos cualesquiera, y después los principales.
    y = np.cross(d, np.eye(3)[np.abs(d).argmin()])
    y /= np.linalg.norm(y)
    z = np.cross(d, y)
    planos = [np.column_stack([(x - c) @ y, (x - c) @ z]) for x in lazos]
    Ap, _, I = seccion.momentos(planos)
    Iz, Iy, giro = seccion.principales(*I)
    giro += math.pi / 2 if Iy > Iz * (1 + 1e-6) else 0.0
    y = math.cos(giro) * y + math.sin(giro) * z
    # De los dos sentidos del peralte, el que va hacia arriba o hacia un eje positivo.
    fuerte = np.abs(y).argmax()
    if (y[2] if abs(y[2]) > RECTO else y[fuerte]) < 0:
        y = -y
    z = np.cross(d, y)
    planos = [np.column_stack([(x - c) @ y, (x - c) @ z]) for x in lazos]
    if circulos and np.ptp([x.mean(0) for x in planos], axis=0).max(initial=0) > 1e-6 * math.sqrt(A):
        circulos = False
    if calcular:
        p = seccion.propiedades(planos)
        # El contorno es un polígono; con el área exacta se corrige lo que recortan sus lados en las curvas.
        e = A / Ap
        p.A, p.Asy, p.Asz, p.Iy, p.Iz, p.J, p.giro = A, p.Asy * e, p.Asz * e, p.Iy * e**2, p.Iz * e**2, p.J * e**2, 0.0
    else:
        p = seccion.Propiedades(A, 0, 0, 0, 0, 0, 0, planos)
    return Tramo(v, extremos, p, y, circulos)


def _encadenar(trozos):
    """Une las polilíneas de un lazo, que pueden venir en cualquier orden y sentido."""
    faltan, r = trozos[1:], [trozos[0]]
    while faltan:
        fin = r[-1][-1]
        d = [(np.linalg.norm(t[lado] - fin), k, lado) for k, t in enumerate(faltan) for lado in (0, -1)]
        _, k, lado = min(d)
        t = faltan.pop(k)
        r.append(t if lado == 0 else t[::-1])
    if len(r) > 1 and np.linalg.norm(r[0][0] - r[-1][-1]) > np.linalg.norm(r[0][-1] - r[1][0]) + np.linalg.norm(r[0][0] - r[-1][-1]):
        r[0] = r[0][::-1]
    return np.vstack([t[:-1] for t in r])


def armar(modelo, tramos, tocan, materiales, shear, nombres):
    """Un `FrameModel` con los tramos. `tocan` son las parejas de posiciones cuyos sólidos se tocan."""
    from .model import FrameModel

    r = FrameModel()
    tol = 1e-6 * float(np.linalg.norm(np.ptp(np.vstack([t.extremos for t in tramos]), axis=0)))
    juntas, enlaces, sueltos = [[] for _ in tramos], [], []  # de cada tramo, (lugar en su eje, margen)
    for i, j in tocan:
        a, b = tramos[i], tramos[j]
        ta, tb = _cercanos(a, b)
        # Mientras más inclinada llega una a la otra, más lejos de su extremo quedan los ejes más cerca.
        seno = max(np.linalg.norm(np.cross(a.eje, b.eje)), 0.05) if abs(a.eje @ b.eje) < 1 - 1e-6 else 1.0
        margen = 0.75 * (a.ancho + b.ancho) / seno
        if not (-margen <= ta <= a.largo + margen and -margen <= tb <= b.largo + margen):
            sueltos.append((i, j))
            continue
        juntas[i].append((ta, 0.75 * b.ancho / seno))
        juntas[j].append((tb, 0.75 * a.ancho / seno))
        enlaces.append((i, ta, j, tb))
    nodos = []

    def nodo(k, t):
        p = tramos[k].extremos[0] + tramos[k].eje * t
        for n, q in nodos:
            if np.linalg.norm(p - q) <= tol:
                return n
        nodos.append((r.node(*(float(v) for v in np.where(np.abs(p) < 1e-3 * tol, 0.0, p))), p))
        return nodos[-1][0]

    for n in dict.fromkeys(materiales):
        m = modelo.materials[n]
        if m.E is None or not (m.E.constante and m.nu.constante):
            raise ModelError(f"a frame model needs a constant E and nu in {n}")
        r.material(n, float(m.E.y[0]), float(m.nu.y[0]))
    usadas, secciones = [], []
    for t in tramos:
        s = next((n for n, p, c in usadas if c == t.circular and _iguales(p, t.propiedades)), None)
        if s is None:
            s = f"section {len(usadas) + 1}"
            r._perfil(s, t.propiedades, shear, t.circular)
            usadas.append((s, t.propiedades, t.circular))
        secciones.append(s)
    for k, t in enumerate(tramos):
        # Una junta cerca de un extremo lo reemplaza: la viga llega al eje de la otra, no a su cara.
        ts = [x for x, _ in juntas[k]]
        ts += [0.0] * all(x > m for x, m in juntas[k]) + [t.largo] * all(x < t.largo - m for x, m in juntas[k])
        if len(ts) < 2:
            ts += [0.0] if ts[0] > t.largo / 2 else [t.largo]
        n = list(dict.fromkeys(nodo(k, x) for x in sorted(ts)))
        for a, b in zip(n, n[1:]):
            r.beam(a, b, materiales[k], secciones[k], y_axis=tuple(float(f"{v:.9g}") for v in t.y))
    largos = 0
    for i, ta, j, tb in enlaces:
        a, b = nodo(i, ta), nodo(j, tb)
        if a != b:
            # Los ejes no se cortan: los une un tramo con la sección más grande de los dos.
            k = max((i, j), key=lambda k: tramos[k].propiedades.A)
            r.beam(a, b, materiales[k], secciones[k])
            largos += 1
    informar(f"Frame model: {len(tramos)} bodies, {len(r.nodes)} nodes, {len(r.elements)} beams, {len(usadas)} sections"
             + (f"; {largos} short beams join axes that do not intersect" if largos else ""))  # fmt: skip
    for i, j in sueltos:
        informar(f"Warning: {nombres[i]} and {nombres[j]} touch along their length, so their beams were not connected. "
                 "Unite them first, or keep them as solids")
    return r


def _iguales(a, b):
    # La constante de torsión depende un poco de la malla con que se calculó.
    if any(abs(getattr(a, k) - getattr(b, k)) > t * abs(getattr(a, k)) for k, t in (("A", 1e-6), ("Iy", 1e-6), ("Iz", 1e-6), ("J", 1e-3))):
        return False
    x, y = np.vstack(a.contorno), np.vstack(b.contorno)
    d = np.linalg.norm(x[:, None] - y[None], axis=2)
    return max(d.min(0).max(), d.min(1).max()) < 1e-3 * math.sqrt(a.A)


def _cercanos(a, b):
    """Lugar, a lo largo de cada eje, donde los dos están más cerca. Si son paralelos, los extremos más próximos."""
    u, v, w = a.eje, b.eje, b.extremos[0] - a.extremos[0]
    c = u @ v
    if 1 - c * c < 1e-6:
        d = np.linalg.norm(a.extremos[:, None] - b.extremos[None], axis=2)
        i, j = np.unravel_index(d.argmin(), d.shape)
        s = np.sort((b.extremos - a.extremos[0]) @ u)
        largo = min(s[1], a.largo) - max(s[0], 0.0)  # lo que van una al lado de la otra
        fuera = largo > 0.5 * (a.ancho + b.ancho) or np.linalg.norm(np.cross(u, w)) > 0.5 * (a.ancho + b.ancho) or d.min() > 0.5 * (a.ancho + b.ancho)
        return (math.inf, math.inf) if fuera else (i * a.largo, j * b.largo)
    return (w @ u - (w @ v) * c) / (1 - c * c), ((w @ u) * c - w @ v) / (1 - c * c)
