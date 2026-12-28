"""Malla por barrido: la malla de una cara se repite por capas hasta la cara opuesta."""

from __future__ import annotations

import math
from dataclasses import dataclass

import gmsh
import numpy as np
from scipy.spatial import cKDTree

from .piezas import NoSePuede, comprobar, mismos_elementos, orientar_cara, orientar_volumen, parametros, proyectar


@dataclass
class Movimiento:
    """Lleva la cara de origen a la opuesta: en línea recta, o girando si hay ángulo."""

    vector: np.ndarray  # desplazamiento, o eje unitario
    center: np.ndarray | None = None
    angle: float = 0.0

    def __call__(self, x, t):
        """Posición de `x` en el avance `t`, de 0 a 1."""
        if self.center is None:
            return x + t * self.vector
        u, r, a = self.vector, x - self.center, t * self.angle
        axis = (r @ u)[..., None] * u
        return self.center + axis + math.cos(a) * (r - axis) + math.sin(a) * np.cross(u, r)

    def avance(self, inicio, x):
        """Avance de unos puntos que salieron de `inicio`."""
        if self.center is None:
            return (x - inicio) @ self.vector / (self.vector @ self.vector)
        u = self.vector
        a, b = inicio - self.center, x - self.center
        a, b = a - (a @ u) * u, b - (b @ u)[:, None] * u
        g = np.arctan2(np.cross(a, b) @ u, b @ a) % (2 * math.pi)
        g[g > (self.angle + 2 * math.pi) / 2] = 0.0  # un cero que el redondeo volvió casi una vuelta
        return g / self.angle

    def largo(self, x):
        d = self(x, 0.5)
        return float(np.linalg.norm(d - x, axis=-1).max() * 2)


@dataclass
class Barrido:
    volume: int
    bajo: list  # caras de origen
    alto: list  # caras opuestas
    move: Movimiento
    subida: dict  # {arista lateral: 1 si empieza en el origen, -1 si termina ahí}
    destino: dict  # entidad del origen -> entidad opuesta
    camino: dict  # entidad del origen -> entidad por donde pasa

    @property
    def parejas(self):
        """Aristas del origen que tienen una opuesta propia: [(baja, alta)]."""
        d = [(a, b) for (n, a), (m, b) in self.destino.items() if n == m == 1]
        altas = [b for _, b in d]
        return [(a, b) for a, b in d if altas.count(b) == 1]


def _plano(cara):
    """(normal, distancia al origen) de una cara plana, o None."""
    if gmsh.model.getType(2, cara) != "Plane":
        return None
    a, b = gmsh.model.getParametrizationBounds(2, cara)
    q = [(x + y) / 2 for x, y in zip(a, b)]
    n = np.array(gmsh.model.getNormal(cara, q))
    return n, float(n @ gmsh.model.getValue(2, cara, q))


def _puntos(arista, *fracciones):
    (a,), (b,) = gmsh.model.getParametrizationBounds(1, arista)
    return np.array(gmsh.model.getValue(1, arista, [a + f * (b - a) for f in fracciones])).reshape(-1, 3)


def _movimiento(arista, desde_inicio):
    """Movimiento que sigue una arista lateral, recta o en arco."""
    p = _puntos(arista, 0, 0.5, 1)
    if not desde_inicio:
        p = p[::-1]
    a, b = p[1] - p[0], p[2] - p[0]
    n = np.cross(a, b)
    if np.linalg.norm(n) < 1e-9 * np.linalg.norm(a) ** 2:
        return Movimiento(b)
    center = p[0] + np.cross((a @ a) * b - (b @ b) * a, n) / (2 * (n @ n))
    r, s = p[0] - center, p[1] - center
    u = np.cross(r, s)
    u /= np.linalg.norm(u)
    return Movimiento(u, center, 2 * math.atan2(np.linalg.norm(np.cross(r, s)), r @ s))


def _sobre(arista, x, tol):
    """Si todos los puntos están sobre la arista, sin salirse de sus extremos."""
    if np.abs(proyectar(1, arista, x) - x).max() > tol:
        return False
    t = parametros(1, arista, x)
    (a,), (b,) = gmsh.model.getParametrizationBounds(1, arista)
    margen = 1e-6 * (b - a)
    if gmsh.model.getType(1, arista) in ("Circle", "Ellipse"):  # el ángulo puede venir con otra vuelta
        t = a + (t - a + margen) % (2 * math.pi) - margen
    return bool(((t >= a - margen) & (t <= b + margen)).all())


def buscar(topo, volume, source=()):
    """Todas las formas de barrer un volumen. Con `desde`, solo las que salen de esas caras."""
    faces = topo.faces[volume]
    planos = {f: p for f in faces if (p := _plano(f))}
    box = np.array(gmsh.model.getBoundingBox(3, volume))
    tol = 1e-6 * float(np.linalg.norm(box[3:] - box[:3]))
    # Cada extremo son una o más caras del mismo plano que se tocan. En media vuelta los dos extremos
    # están en el mismo plano, pero separados.
    grupos = []
    for f, (n, d) in planos.items():
        junto = [f]
        for g in list(grupos):
            m, e = planos[g[0]]
            s = 1 if n @ m > 0 else -1
            mismo = np.linalg.norm(n - s * m) < 1e-7 and abs(d - s * e) < tol
            if mismo and any(set(topo.lados[f]) & set(topo.lados[h]) for h in g):
                grupos.remove(g)
                junto += g
        grupos.append(junto)
    source = set(source) & set(faces)
    r = []
    for g in grupos:
        if not source or source <= set(g):
            for otro in grupos:
                if otro is not g and (b := _probar(topo, volume, g, otro, tol)):
                    r.append(b)
    return r


def _probar(topo, v, bajo, alto, tol):
    lados_b = {e for f in bajo for e in topo.lados[f]}
    lados_a = {e for f in alto for e in topo.lados[f]}
    if lados_a & lados_b:
        return None
    puntos_b = {p for e in lados_b for p in topo.ends[e]}
    puntos_a = {p for e in lados_a for p in topo.ends[e]}
    if puntos_a & puntos_b:
        return None
    laterales = [e for e in topo.edges(v) if e not in lados_a and e not in lados_b]
    subida = {}
    for e in laterales:
        a, b = topo.ends[e]
        if a in puntos_b and b in puntos_a:
            subida[e] = 1
        elif b in puntos_b and a in puntos_a:
            subida[e] = -1
        else:
            return None
    if not subida:
        return None
    e, s = next(iter(subida.items()))
    move = _movimiento(e, s > 0)
    if move is None:
        return None
    destino, camino = {}, {}
    for e, s in subida.items():
        a, b = topo.ends[e][::s]
        esperado = np.array([move(topo.points[a], t) for t in (0, 0.5, 1)])[::s]
        if not _sobre(e, esperado, tol) or np.linalg.norm(move(topo.points[a], 1.0) - topo.points[b]) > tol:
            return None
        if a in destino:
            return None
        destino[0, a], camino[0, a] = (0, b), (1, e)
    # Cada cara lateral va de una o más aristas del origen a una o más de la opuesta.
    lateral_de = {}
    for f in topo.faces[v]:
        if f not in bajo and f not in alto:
            abajo = [e for e in topo.lados[f] if e in lados_b]
            if not abajo or not any(e in lados_a for e in topo.lados[f]):
                return None
            lateral_de.update({e: f for e in abajo})
    internal = {e for e in lados_b if sum(e in topo.lados[f] for f in bajo) > 1}
    cubierto = {}
    for e in lados_b:
        q = _puntos(e, 0, 0.21, 0.5, 0.83, 1)
        q = move(q, 1.0)
        h = next((h for h in lados_a if _sobre(h, q, tol)), None)
        if h is not None:
            destino[1, e] = (1, h)
            cubierto[h] = cubierto.get(h, 0.0) + topo.largo(e)[2]
        elif e not in internal or len(alto) > 1:
            return None
        else:
            destino[1, e] = (2, alto[0])
        if e in lateral_de:
            f = camino[1, e] = (2, lateral_de[e])
            medio = move(_puntos(e, 0.4), 0.5)
            if np.linalg.norm(proyectar(*f, medio) - medio) > tol:
                return None
        elif e in internal:
            camino[1, e] = (3, v)
        else:
            return None
    if any(abs(cubierto.get(h, 0.0) - topo.largo(h)[2]) > 1e-5 * topo.largo(h)[2] for h in lados_a):
        return None
    for f in bajo:
        camino[2, f] = (3, v)
        if len(alto) == 1:
            destino[2, f] = (2, alto[0])
            continue
        suyas = {destino[1, e] for e in topo.lados[f]}
        g = next((g for g in alto if {(1, e) for e in topo.lados[g]} == suyas), None)
        if g is None:
            return None
        destino[2, f] = (2, g)
    area = [sum(gmsh.model.occ.getMass(2, f) for f in c) for c in (bajo, alto)]
    if abs(area[0] - area[1]) > 1e-5 * area[0]:
        return None
    for p in puntos_b:
        if (0, p) in destino:
            continue
        q = move(topo.points[p], 1.0)
        igual = next((a for a in puntos_a if np.linalg.norm(topo.points[a] - q) < tol), None)
        suyas = [e for e in lados_b if p in topo.ends[e]]
        altas = {destino[1, e] for e in suyas if destino[1, e][0] == 1}
        destino[0, p] = (0, igual) if igual is not None else next(iter(altas), (2, alto[0]))
        lados = {camino[1, e] for e in suyas if camino[1, e][0] == 2}
        if len(lados) > 1:
            return None
        camino[0, p] = next(iter(lados), (3, v))
    return Barrido(v, list(bajo), list(alto), move, subida, destino, camino)


def sweep_mesh(p, b, topo, firmes, mallar_origen, talla):
    """Malla un volumen por barrido. `firmes` son las entidades cuya malla ya no puede cambiar."""
    v, move = b.volume, b.move
    tol = 1e-4 * talla

    def distinta():
        return NoSePuede(
            v,
            "the mesh of a shared face cannot be repeated in layers through this body. Mesh it before its "
            "neighbor, or mesh both together",
        )

    # Si la arista opuesta ya está decidida, el origen la copia.
    for baja, alta in b.parejas:
        if (1, alta) in firmes and (1, baja) not in firmes:
            x = move(p.nodes[1, alta][1], -1.0)
            _copiar_arista(p, topo, baja, x)
    mallar_origen([f for f in b.bajo if (2, f) not in firmes])
    firmes.update(k for f in b.bajo for k in ((2, f), *((1, e) for e in topo.lados[f])))

    e, s = next(iter(b.subida.items()))
    fila = p.secuencia(e)[::s]
    x = p.posiciones()
    t = move.avance(x[fila[0]], x[fila])
    t[0], t[-1] = 0.0, 1.0
    n = len(t) - 1

    origen = topo.entidades([v], (0, 1, 2))
    origen = [k for k in origen if k in b.camino]
    lugar = np.full(p.siguiente, -1)
    entero = np.concatenate([p.nodes[k][0] for k in origen])
    lugar[entero] = np.arange(len(entero))
    tabla = np.full((len(entero), n + 1), -1)
    tabla[:, 0] = entero
    pedidos = {}
    for k in origen:
        nodes, y, _ = p.nodes[k]
        if len(nodes):
            for c in range(1, n + 1):
                donde = b.destino[k] if c == n else b.camino[k]
                pedidos.setdefault(donde, []).append((lugar[nodes], c, move(y, t[c])))
    for donde, lista in sorted(pedidos.items()):
        filas = np.concatenate([a for a, _, _ in lista])
        columnas = np.concatenate([np.full(len(a), c) for a, c, _ in lista])
        y = np.vstack([q for _, _, q in lista])
        if donde[0] == 0 or donde in firmes or (donde[0] == 1 and donde[1] in b.subida):
            etiquetas, hay, _ = p.nodes[donde]
            if len(hay) != len(y):
                raise distinta()
            d, i = cKDTree(hay).query(y)
            if d.max(initial=0) > tol or len(np.unique(i)) != len(i):
                raise distinta()
            nuevas = etiquetas[i]
        else:
            p.nodes.pop(donde, None)
            p.elements.pop(donde, None)
            nuevas = p.agregar_nodos(donde, y)
        tabla[filas, columnas] = nuevas
    x = p.posiciones()

    elements = {}

    def poner(donde, kind, con):
        elements.setdefault(donde, {}).setdefault(kind, []).append(con)

    for k in origen:
        for kind, con in p.elements.get(k, {}).items() if k[0] else ():
            i = lugar[con]
            if k[0] == 1:
                if b.destino[k][0] == 1:
                    poner(b.destino[k], "lin2", tabla[i, n])
                if b.camino[k][0] == 2:
                    a, c = tabla[i[:, 0]], tabla[i[:, 1]]
                    q = np.stack([a[:, :-1], c[:, :-1], c[:, 1:], a[:, 1:]], -1).reshape(-1, 4)
                    poner(b.camino[k], "cua4", q)
            else:
                poner(b.destino[k], kind, tabla[i, n])
                q = np.concatenate([tabla[i][:, :, :-1], tabla[i][:, :, 1:]], 1).transpose(0, 2, 1)
                poner((3, v), "pri6" if kind == "tri3" else "hex8", q.reshape(-1, q.shape[-1]))
    for donde, tipos in elements.items():
        tipos = {kind: np.vstack(c) for kind, c in tipos.items()}
        if donde in firmes:
            hay = p.elements[donde]
            if set(hay) != set(tipos) or not all(mismos_elementos(hay[c], tipos[c]) for c in tipos):
                raise distinta()
            continue
        for kind, con in tipos.items():
            if donde[0] == 1:
                con = _en_orden(p, topo, donde[1], con)
            elif donde[0] == 2:
                con = orientar_cara(donde[1], con, x)
            else:
                con = orientar_volumen(kind, con, x)
            tipos[kind] = con
        p.elements[donde] = tipos
    comprobar(p, v, "the sweep produces degenerate elements")
    firmes.update(topo.entidades([v]))


def _copiar_arista(p, topo, arista, x):
    """Pone en una arista los nodos `x`, en cualquier orden."""
    p.nodes.pop((1, arista), None)
    p.elements.pop((1, arista), None)
    etiquetas = p.agregar_nodos((1, arista), x)
    a, b = (p.vertice(i) for i in topo.ends[arista])
    fila = np.concatenate([[a], etiquetas[np.argsort(p.nodes[1, arista][2])], [b]])
    p.elements[1, arista] = {"lin2": np.stack([fila[:-1], fila[1:]], 1)}


def _en_orden(p, topo, arista, con):
    etiquetas, _, q = p.nodes[1, arista]
    a, b = (p.vertice(i) for i in topo.ends[arista])
    fila = np.concatenate([[a], etiquetas[np.argsort(q)], [b]])
    r = np.stack([fila[:-1], fila[1:]], 1)
    assert len(r) == len(con)
    return r
