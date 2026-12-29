"""Casos de validación: ejemplos publicados y soluciones exactas conocidas.

Los ejemplos numerados vienen de P. I. Kattan, "MATLAB Guide to Finite Elements",
2.ª ed., Springer, 2008. El libro imprime los resultados redondeados, así que la
tolerancia de esos casos es la del redondeo impreso, salvo donde se indica.
"""

from __future__ import annotations

import math

from .model import FrameModel

CASOS = []


def caso(titulo):
    def registrar(f):
        CASOS.append((titulo, f))
        return f

    return registrar


# Cada caso devuelve filas (magnitud, calculado, referencia, tolerancia absoluta).
def _filas(name, calculado, referencia, tol):
    return [(f"{name}[{i + 1}]", float(c), r, tol) for i, (c, r) in enumerate(zip(calculado, referencia, strict=True))]


def _exacto(name, calculado, referencia):
    return [(name, float(calculado), referencia, 1e-8 * abs(referencia) + 1e-12)]


@caso("Kattan 5.1: plane truss")
def kattan_5_1():
    m = FrameModel("plane")
    m.material("m", 210e6), m.section("s", 1e-4)
    for x, y in ((0, 0), (4, 0), (2, 3)):
        m.node(x, y)
    for i, j in ((1, 2), (1, 3), (2, 3)):
        m.truss(i, j, "m", "s")
    m.support(1, "ux uy"), m.support(2, "uy")
    m.load(3, fx=5, fy=-10)
    r = m.solve()
    return [
        *_filas("u2x", r.displacement(2)[:1], [0.0011], 5e-5),
        *_filas("u3", r.displacement(3)[:2], [0.0020, -0.0016], 5e-5),
        *_filas("R1", r.reaction(1)[:2], [-5, 1.25], 5e-5),
        *_filas("R2", r.reaction(2)[1:2], [8.75], 5e-5),
        *_filas("stress", map(r.stress, (1, 2)), [5.8333e4, -1.5023e4], 0.5),
        *_filas("stress3", [r.stress(3)], [-1.0516e5], 5),
    ]


@caso("Kattan 5.2: plane truss with an inclined support")
def kattan_5_2():
    m = FrameModel("plane")
    m.material("m", 70e6), m.section("s", 0.004)
    for x, y in ((0, 0), (0, 3.5), (4, 3.5), (4, 0)):
        m.node(x, y)
    for i, j in ((1, 2), (1, 4), (1, 3), (2, 4), (2, 3), (3, 4)):
        m.truss(i, j, "m", "s")
    m.support(1, "ux uy"), m.support(4, "uy", angle=45)
    m.load(3, fx=30)
    r = m.solve()
    c, d = math.sqrt(0.5), math.hypot(4, 3.5)
    u4, r4 = r.displacement(4), r.reaction(4)
    return [
        *_filas("u2", r.displacement(2)[:2], [0.6053e-3, 0.1590e-3], 5e-8),
        *_filas("u3", r.displacement(3)[:2], [0.8129e-3, -0.3366e-3], 5e-8),
        *_filas("u4 along the support plane", [c * (u4[0] + u4[1])], [-0.2367e-3], 5e-8),
        *_filas("R1", r.reaction(1)[:2], [-3.75, -26.25], 5e-5),
        *_filas("R4 normal to the support", [c * (r4[1] - r4[0])], [37.1231], 5e-5),
        # El libro da otros esfuerzos en las barras que llegan al nodo 4 (2, 4 y 6): usa
        # el desplazamiento inclinado de ese nodo como si fuera horizontal, y con ellos los
        # nodos no quedan en equilibrio. Su referencia sale aquí del equilibrio de los nodos
        # 1, 2 y 3 con las reacciones y los otros esfuerzos publicados.
        *_filas("stress", [r.stress(n) for n in (1, 3, 5)], [3.1791e3, 5.1380e3, 3.6333e3], 0.05),
        *_filas(
            "stress from equilibrium",
            [r.stress(n) for n in (2, 4, 6)],
            [3.75 / 0.004 - 5.1380e3 * 4 / d, -3.1791e3 * d / 3.5, -5.1380e3 * 3.5 / d],
            0.1,
        ),
    ]


@caso("Kattan 6.1: space truss")
def kattan_6_1():
    m = FrameModel()
    m.material("m", 200e6), m.section("s1", 0.001), m.section("s2", 0.002)
    for p in ((0, 0, -4), (-3, 0, 0), (0, 0, 4), (0, 5, 0)):
        m.node(*p)
    for i, s in ((1, "s1"), (2, "s2"), (3, "s1")):
        m.truss(i, 4, "m", s)
        m.support(i, "pinned")
    m.load(4, fx=12)
    r = m.solve()
    return [
        *_filas("u4", r.displacement(4)[:3], [0.0015, -0.0005, 0], 5e-5),
        *_filas("R1", r.reaction(1)[:3], [0, 10, 8], 5e-5),
        *_filas("R2", r.reaction(2)[:3], [-12, -20, 0], 5e-5),
        *_filas("R3", r.reaction(3)[:3], [0, 10, -8], 5e-5),
        *_filas("stress", map(r.stress, (1, 2, 3)), [-1.2806e4, 1.1662e4, -1.2806e4], 0.5),
    ]


@caso("Kattan 7.1: beam with a point load")
def kattan_7_1():
    m = FrameModel("plane")
    m.material("m", 210e6), m.section("s", 1, Iz=60e-6)
    for x in (0, 2, 4):
        m.node(x)
    m.beam(1, 2, "m", "s"), m.beam(2, 3, "m", "s")
    m.support(1), m.support(3, "uy")
    m.load(2, fy=-20)
    r = m.solve()
    vm = [1, 5, 7, 11]
    return [
        *_filas("u2", r.displacement(2)[[1, 5]], [-0.9259e-3, -0.1984e-3], 5e-8),
        *_filas("rotation3", r.displacement(3)[5:], [0.7937e-3], 5e-8),
        *_filas("R1", r.reaction(1)[[1, 5]], [13.75, 15], 5e-5),
        *_filas("R3", r.reaction(3)[1:2], [6.25], 5e-5),
        *_filas("f1", r.forces(1)[vm], [13.75, 15, -13.75, 12.5], 5e-5),
        *_filas("f2", r.forces(2)[vm], [-6.25, -12.5, 6.25, 0], 5e-5),
    ]


@caso("Kattan 7.2: continuous beam with a distributed load")
def kattan_7_2():
    m = FrameModel("plane")
    m.material("m", 210e6), m.section("s", 1, Iz=5e-6)
    for x in (0, 3, 7, 9):
        m.node(x)
    for i in (1, 2, 3):
        m.beam(i, i + 1, "m", "s")
        m.support(i, "uy")
    m.support(4)
    m.distributed_load(2, (0, -7, 0))
    r = m.solve()
    vm = [1, 5, 7, 11]
    # El libro redondea el momento equivalente 28/3 a 9.333, y eso mueve la quinta cifra.
    return [
        *_filas("rotation", [r.displacement(n)[5] for n in (1, 2, 3)], [0.0027, -0.0054, 0.0039], 5e-5),
        *_filas("f1", r.forces(1)[vm], [-1.8937, 0, 1.8937, -5.6810], 5e-4),
        *_filas("f2", r.forces(2)[vm], [13.3913, 5.6810, 14.6087, -8.1157], 5e-4),
        *_filas("f3", r.forces(3)[vm], [6.0867, 8.1157, -6.0867, 4.0578], 5e-4),
    ]


@caso("Kattan 8.1: plane frame")
def kattan_8_1():
    m = FrameModel("plane")
    m.material("m", 210e6), m.section("s", 2e-2, Iz=5e-5)
    for x, y in ((0, 0), (0, 3), (4, 3), (4, 0)):
        m.node(x, y)
    for i in (1, 2, 3):
        m.beam(i, i + 1, "m", "s")
    m.support(1), m.support(4)
    m.load(2, fx=-20), m.load(3, mz=12)
    r = m.solve()
    p = [0, 1, 5, 6, 7, 11]
    return [
        *_filas("u2", r.displacement(2)[[0, 1, 5]], [-0.0038, 0, 0.0008], 5e-5),
        *_filas("u3", r.displacement(3)[[0, 1, 5]], [-0.0038, 0, 0.0014], 5e-5),
        *_filas("R1", r.reaction(1)[[0, 1, 5]], [12.1897, 8.5865, -21.0253], 5e-5),
        *_filas("R4", r.reaction(4)[[0, 1, 5]], [7.8103, -8.5865, -16.6286], 5e-5),
        *_filas("f1", r.forces(1)[p], [8.5865, -12.1897, -21.0253, -8.5865, 12.1897, -15.5438], 5e-5),
        *_filas("f2", r.forces(2)[p], [-7.8103, 8.5865, 15.5438, 7.8103, -8.5865, 18.8023], 5e-5),
        *_filas("f3", r.forces(3)[p], [-8.5865, -7.8103, -6.8023, 8.5865, 7.8103, -16.6286], 5e-5),
    ]


@caso("Kattan 8.2: plane frame with a distributed load")
def kattan_8_2():
    m = FrameModel("plane")
    m.material("m", 200e6), m.section("s", 4e-2, Iz=1e-6)
    for x, y in ((0, 3), (2, 0), (6, 0)):
        m.node(x, y)
    m.beam(1, 2, "m", "s"), m.beam(2, 3, "m", "s")
    m.support(1), m.support(3)
    m.distributed_load(2, (0, -8, 0))
    r = m.solve()
    p = [0, 1, 5, 6, 7, 11]
    # Igual que en 7.2, el libro redondea el momento equivalente 32/3 a 10.667.
    return [
        *_filas("u2", r.displacement(2)[[0, 1, 5]], [0, 0, -0.0253], 5e-5),
        *_filas("R1", r.reaction(1)[[0, 1, 5]], [-12.2064, 14.1031, -2.8039], 5e-4),
        *_filas("f1", r.forces(1)[p], [-18.5054, -2.3333, -2.8039, 18.5054, 2.3333, -5.6090], 5e-4),
        *_filas("f2", r.forces(2)[p], [-12.2064, 14.1031, 5.6090, 12.2064, 17.8969, -13.1965], 5e-4),
    ]


@caso("Kattan 9.1: grid")
def kattan_9_1():
    m = FrameModel("grid")
    m.material("m", 210e6, G=84e6), m.section("s", 1, Iy=20e-5, J=5e-5)
    for x, y in ((0, 0), (-4, 0), (-4, 4), (0, 4)):
        m.node(x, y)
    for j in (2, 3, 4):
        m.beam(1, j, "m", "s")
        m.support(j)
    m.load(1, fz=-20)
    r = m.solve()
    # El libro orienta los ejes de otra forma; se comparan fuerzas y magnitudes de momento.
    f = [r.forces(n) for n in (1, 2, 3)]
    u = r.displacement(1)
    return [
        *_filas("uz1", u[2:3], [-0.0033], 5e-5),
        *_filas("|rotation1|", abs(u[3:5]), [0.0010, 0.0010], 5e-5),
        *_filas("Rz", [r.reaction(n)[2] for n in (2, 3, 4)], [10.7937, -1.5874, 10.7937], 5e-5),
        *_filas("|torsion|", [abs(v[3]) for v in f], [1.0189, 0, 1.0189], 5e-5),
        *_filas("|M| at 1", [abs(v[4]) for v in f], [11.3984, 14.6788, 11.3984], 5e-5),
        *_filas("|M| at support", [abs(v[10]) for v in f], [31.7764, 5.6992, 31.7764], 5e-5),
    ]


@caso("Kattan 10.1: space frame")
def kattan_10_1():
    m = FrameModel()
    m.material("m", 210e6, G=84e6), m.section("s", 2e-2, Iy=10e-5, Iz=20e-5, J=5e-5)
    for p in ((0, 0, 0), (3, 0, 0), (0, 0, -3), (0, -4, 0)):
        m.node(*p)
    for j in (2, 3, 4):
        m.beam(1, j, "m", "s")
        m.support(j)
    m.load(1, fx=-10, fz=20)
    r = m.solve()
    return [
        *_filas(
            "u1",
            r.displacement(1),
            [-0.0705e-4, -0.0007e-4, 0.1418e-4, 0.0145e-4, 0.0175e-4, 0.0114e-4],
            5e-9,
        ),
        *_filas("R2", r.reaction(2), [9.8721, -0.0306, -0.1078, -0.0020, -0.1740, 0.0299], 5e-5),
        *_filas("R3", r.reaction(3), [0.0903, -0.0393, -19.8477, 0.0387, 0.1232, -0.0016], 5e-5),
        *_filas("R4", r.reaction(4), [0.0376, 0.0699, -0.0444, -0.0964, -0.0018, -0.0872], 5e-5),
    ]


@caso("Exact: cantilever with shear deformation and triangular load")
def voladizo_timoshenko():
    E, G, L, q, P = 200e9, 80e9, 1.5, 4e3, 7e3
    m = FrameModel()
    m.material("m", E, G=G)
    m.section("s", 0.02, Iy=3e-5, Iz=5e-5, J=1e-5, Asy=0.016, Asz=0.012)
    m.node(0, 0, 0), m.node(L, 0, 0)
    m.beam(1, 2, "m", "s")
    m.support(1)
    m.distributed_load(1, (0, 0, 0), (0, q, 0))
    m.load(2, fz=P)
    r = m.solve()
    u = r.displacement(2)
    return [
        *_exacto("uy", u[1], 11 * q * L**4 / (120 * E * 5e-5) + q * L**2 / (3 * G * 0.016)),
        *_exacto("uz", u[2], P * L**3 / (3 * E * 3e-5) + P * L / (G * 0.012)),
        *_exacto("Mz at support", r.reaction(1)[5], -q * L**2 / 3),
    ]


@caso("Exact: simply supported beam, midspan deflection and moment")
def viga_simple():
    E, L, q = 200e9, 6.0, 5e3
    m = FrameModel("plane")
    m.material("m", E), m.rectangular_section("s", 0.2, 0.4)
    m.node(0), m.node(L)
    m.beam(1, 2, "m", "s")
    m.support(1, "ux uy"), m.support(2, "uy")
    m.distributed_load(1, (0, -q, 0))
    r = m.solve()
    d, Iz = r.diagram(1, 3), 0.2 * 0.4**3 / 12
    return [
        *_exacto("deflection", d["v"][1], -5 * q * L**4 / (384 * E * Iz)),
        *_exacto("moment", d["Mz"][1], q * L**2 / 8),
        *_exacto("maximum stress", r.stress(1)[1], q * L**2 / 8 * 0.2 / Iz),
    ]


@caso("Exact: fixed-hinged beam")
def viga_articulada():
    E, Iz, L, q = 200e9, 1e-4, 5.0, 3e3
    m = FrameModel("plane")
    m.material("m", E), m.section("s", 0.01, Iz=Iz)
    m.node(0), m.node(L)
    m.beam(1, 2, "m", "s", hinged="j")
    m.support(1), m.support(2)
    m.distributed_load(1, (0, -q, 0))
    r = m.solve()
    return [
        *_exacto("R1y", r.reaction(1)[1], 5 * q * L / 8),
        *_exacto("M1", r.reaction(1)[5], q * L**2 / 8),
        *_exacto("R2y", r.reaction(2)[1], 3 * q * L / 8),
    ]


def ejecutar():
    """Devuelve [(titulo, filas)] con todos los casos calculados."""
    from .validacion_mallado import CASOS as MALLADO
    from .validacion_solidos import CASOS as SOLIDOS
    from .validacion_termica import CASOS as TERMICOS
    from .validacion_uniones import CASOS as UNIONES

    return [(titulo, f()) for titulo, f in (*CASOS, *SOLIDOS, *TERMICOS, *MALLADO, *UNIONES)]


def reporte(detalle=False):
    """Devuelve (texto, todo_bien)."""
    lineas, bien = [], True
    for titulo, filas in ejecutar():
        # Margen de punto flotante para valores que caen justo en el medio del redondeo.
        fallas = [f for f in filas if not abs(f[1] - f[2]) <= f[3] * (1 + 1e-6)]
        bien &= not fallas
        lineas.append(f"{'FAIL' if fallas else 'PASS':6}{titulo} ({len(filas)} values)")
        for name, c, ref, _ in filas if detalle else fallas:
            lineas.append(f"        {name:28}{c:14.6g}  reference {ref:12.6g}")
    return "\n".join(lineas), bien
