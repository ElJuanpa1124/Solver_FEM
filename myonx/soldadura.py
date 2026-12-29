"""Puntos y cordones de soldadura: dónde podrían ir y su geometría."""

from __future__ import annotations

import math

import gmsh
import numpy as np

from . import seccion
from .errores import ModelError
from .vigas import _encadenar, _puntos_de

MUCHOS = 400  # puntos de soldadura que se proponen entre dos cuerpos
CIRCULO = 32  # lados con que se dibuja un punto


def plano(f):
    """(punto, normal) de una cara plana, o None."""
    if gmsh.model.getType(2, f) != "Plane":
        return None
    p = np.array(gmsh.model.occ.getCenterOfMass(2, f))
    return p, np.array(gmsh.model.getNormal(f, [0.5, 0.5]))


def _encima(f, g):
    """Contornos de lo que comparten dos caras planas paralelas, vistos sobre la primera."""
    o = gmsh.model.occ
    p, n = plano(f)
    separa = (np.array(o.getCenterOfMass(2, g)) - p) @ n
    a, b = o.copy([(2, f)]), o.copy([(2, g)])
    o.translate(b, *(-separa * n))
    zonas = []
    comun = [*a, *b]
    try:
        comun = o.intersect(a, b)[0]
        o.synchronize()
        for _, i in (x for x in comun if x[0] == 2):
            zonas.append([
                _encadenar([_puntos_de(abs(int(e)), 65 if len(vuelta) == 1 else 17) for e in vuelta]) for vuelta in o.getCurveLoops(i)[1]
            ])  # fmt: skip
    except Exception:  # sin área en común
        pass
    finally:
        vivos = set(o.getEntities())
        o.remove([x for x in comun if x in vivos], recursive=True)
        o.synchronize()
    return zonas, n


def _dentro(x, lazos):
    """Si cada punto (n, 2) está dentro del primer lazo y fuera de los demás."""
    r = np.zeros(len(x), bool)
    for p in lazos:
        q = np.roll(p, -1, 0)
        cruza = (p[:, 1] > x[:, None, 1]) != (q[:, 1] > x[:, None, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            en = p[:, 0] + (x[:, None, 1] - p[:, 1]) * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1])
        r ^= (cruza & (x[:, None, 0] < en)).sum(1) % 2 == 1
    return r


def _al_borde(x, lazos):
    """Distancia de cada punto al contorno."""
    d = np.full(len(x), np.inf)
    for p in lazos:
        v = np.roll(p, -1, 0) - p
        t = np.clip(((x[:, None] - p) * v).sum(2) / np.maximum((v * v).sum(1), 1e-300), 0, 1)
        d = np.minimum(d, np.linalg.norm(x[:, None] - p - t[..., None] * v, axis=2).min(1))
    return d


def repartir(f, g, diametro, paso, borde):
    """Puntos en filas sobre la zona común de dos caras planas paralelas."""
    zonas, n = _encima(f, g)
    salida = []
    for lazos in zonas:
        lazos.sort(key=lambda x: -np.linalg.norm(np.ptp(x, axis=0)))
        c = lazos[0].mean(0)
        u = np.cross(n, np.eye(3)[np.abs(n).argmin()])
        u /= np.linalg.norm(u)
        w = np.cross(n, u)
        p = [np.column_stack([(x - c) @ u, (x - c) @ w]) for x in lazos]
        _, centro, I = seccion.momentos(p)
        # Las filas van a lo largo de la zona.
        Iz, Iy, giro = seccion.principales(*I)
        giro += math.pi / 2 if Iy > Iz else 0.0
        p = [seccion.girar(x - centro, giro) for x in p]
        (x0, y0), (x1, y1) = p[0].min(0), p[0].max(0)
        lejos = max(borde, diametro / 2)
        en_y = _filas(y0, y1, lejos, paso)
        if en_y is None:  # una pestaña angosta: una fila en medio
            en_y, lejos = [(y0 + y1) / 2], (y1 - y0) / 2 * 0.98
        en_x = _filas(x0, x1, max(borde, lejos), paso)
        if en_x is None or lejos < 0.51 * diametro:
            continue
        x = np.array([(a, b) for b in en_y for a in en_x])
        x = x[_dentro(x, p) & (_al_borde(x, p) >= lejos * (1 - 1e-6))]
        x = seccion.girar(x, -giro) + centro
        salida += list(c + x[:, :1] * u + x[:, 1:] * w)
        if len(salida) > MUCHOS:
            raise ModelError(f"more than {MUCHOS} spot welds fit between two bodies; use a larger spacing")
    return salida


def _filas(a, b, borde, paso):
    libre = b - a - 2 * borde
    if libre < -1e-9 * (b - a):
        return None
    n = int(max(libre, 0) / paso * (1 + 1e-9)) + 1
    return [(a + b) / 2] if n == 1 else list(np.linspace(a + borde, b - borde, n))


def disco(p, n, diametro):
    """(puntos, triángulos) para dibujar un punto de soldadura."""
    u = np.cross(n, np.eye(3)[np.abs(n).argmin()])
    u /= np.linalg.norm(u)
    a = np.arange(CIRCULO) * 2 * math.pi / CIRCULO
    x = p + diametro / 2 * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * np.cross(n, u))
    k = np.arange(CIRCULO)
    return np.vstack([p, x]), np.column_stack([np.zeros(CIRCULO, int), k + 1, np.roll(k, -1) + 1])


# ---- cordones --------------------------------------------------------------------
def _parametros(a, n):
    (t0,), (t1,) = gmsh.model.getParametrizationBounds(1, a)
    return t0 + (np.arange(n) + 0.5) / n * (t1 - t0)


def _normal(f, p):
    return np.array(gmsh.model.getNormal(f, gmsh.model.getParametrization(2, f, p)))


def _en_cara(f, p, tol):
    cerca = np.array(gmsh.model.getClosestPoint(2, f, list(p))[0])
    return np.linalg.norm(cerca - p) <= tol and bool(gmsh.model.isInside(2, f, list(cerca)))


class Rincon:
    """El rincón entre la cara libre de un cuerpo y la cara de otro, a lo largo de una arista del primero."""

    def __init__(self, arista, apoyada, libre, base):
        self.arista, self.apoyada, self.libre, self.base = arista, apoyada, libre, base

    def marco(self, t):
        """(punto de la arista, su proyección en la base, dirección por la cara libre, dirección por la base, tangente)."""
        g = gmsh.model
        p = np.array(g.getValue(1, self.arista, [t]))
        tangente = np.array(g.getDerivative(1, self.arista, [t]))
        tangente /= np.linalg.norm(tangente)
        q = np.array(g.getClosestPoint(2, self.base, list(p))[0])
        eps = 1e-4 * g.occ.getMass(1, self.arista)

        def hacia_adentro(f, x):
            d = np.cross(_normal(f, x), tangente)
            d /= np.linalg.norm(d)
            return d if _en_cara(f, x + eps * d, 0.1 * eps) else -d

        a = hacia_adentro(self.libre, p)
        contacto = hacia_adentro(self.apoyada, p)
        b = np.cross(_normal(self.base, q), tangente)
        b /= np.linalg.norm(b)
        return p, q, a, -b if b @ contacto > 0 else b, tangente

    def abierto(self, cateto=0.0):
        """Si ahí cabe un cordón: el rincón mide de 20 a 160 grados y la base sigue más allá de la arista."""
        eps = max(cateto, 1e-3 * gmsh.model.occ.getMass(1, self.arista))
        for t in _parametros(self.arista, 5):
            _, q, a, b, _ = self.marco(t)
            if not math.cos(math.radians(160)) < a @ b < math.cos(math.radians(20)):
                return False
            if not _en_cara(self.base, q + eps * b, 1e-3 * eps):
                return False
        return True


def rincones(caras_de, a, b, frente, maxima):
    """Rincones entre dos cuerpos. `frente` son las parejas de caras que se tocan o casi; `caras_de`, las de cada cuerpo."""
    r = []
    for f, g in frente:
        for apoyada, base, cuerpo in ((f, g, a), (g, f, b)):
            for e in {int(x) for x in gmsh.model.getAdjacencies(2, apoyada)[1]}:
                libres = [int(x) for x in gmsh.model.getAdjacencies(1, e)[0] if int(x) in caras_de[cuerpo] and int(x) != apoyada]
                if len(libres) != 1 or gmsh.model.occ.getMass(1, e) <= 0:
                    continue
                rincon = Rincon(e, apoyada, libres[0], base)
                d = np.linalg.norm(rincon.marco(_parametros(e, 1)[0])[1] - rincon.marco(_parametros(e, 1)[0])[0])
                if d <= maxima and rincon.abierto():
                    r.append((cuerpo, rincon))
    return r


def cordon(rincon, cateto):
    """Volumen del cordón, de sección triangular, a lo largo de la arista."""
    o, g = gmsh.model.occ, gmsh.model
    (t0,), (t1,) = g.getParametrizationBounds(1, rincon.arista)
    p, q, a, b, tangente = rincon.marco(t0 + 1e-9 * (t1 - t0))
    p = np.array(g.getValue(1, rincon.arista, [t0]))
    holgura = bool(np.linalg.norm(q - p) > 1e-6 * cateto)
    esquinas = [p, p + cateto * a, q + cateto * b] + [q] * holgura
    largo, tipo = o.getMass(1, rincon.arista), g.getType(1, rincon.arista)
    puntos = [o.addPoint(*x) for x in esquinas]
    cara = o.addPlaneSurface([o.addCurveLoop([o.addLine(i, j) for i, j in zip(puntos, puntos[1:] + puntos[:1])])])
    if tipo == "Line":
        r = o.extrude([(2, cara)], *(largo * tangente))
    elif tipo == "Circle":
        p1, p2 = (np.array(g.getValue(1, rincon.arista, [t0 + x * (t1 - t0)])) for x in (0.2, 0.4))
        radio = 1 / g.getCurvature(1, rincon.arista, [t0])[0]
        eje = np.cross(p1 - p, p2 - p)
        eje /= np.linalg.norm(eje)
        c = p + radio * np.cross(eje, tangente)
        angulo = largo / radio
        if angulo < 1.01 * math.pi:
            r = o.revolve([(2, cara)], *c, *eje, angulo)
        else:
            # En dos mitades: así ninguna cara se cierra sobre sí misma.
            otra = o.copy([(2, cara)])
            o.rotate(otra, *c, *eje, angulo / 2)
            mitades = [[x for x in o.revolve(s, *c, *eje, angulo / 2) if x[0] == 3] for s in ([(2, cara)], otra)]
            o.remove([(2, cara), *otra], recursive=True)
            r = o.fuse(*mitades)[0]
    else:
        raise ModelError("a weld bead follows straight or circular edges")
    o.synchronize()
    (v,) = (i for d, i in r if d == 3)
    if o.getMass(3, v) <= 0:
        raise ModelError("the weld bead could not be created")
    return v
