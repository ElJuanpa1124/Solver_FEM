"""Casos de validación: ejemplos publicados y soluciones exactas conocidas.

Los ejemplos numerados vienen de P. I. Kattan, "MATLAB Guide to Finite Elements",
2.ª ed., Springer, 2008. El libro imprime los resultados redondeados, así que la
tolerancia de esos casos es la del redondeo impreso, salvo donde se indica.
"""

from __future__ import annotations

import math

from .modelo import Modelo

CASOS = []


def caso(titulo):
    def registrar(f):
        CASOS.append((titulo, f))
        return f

    return registrar


# Cada caso devuelve filas (magnitud, calculado, referencia, tolerancia absoluta).
def _filas(nombre, calculado, referencia, tol):
    return [(f"{nombre}[{i + 1}]", float(c), r, tol) for i, (c, r) in enumerate(zip(calculado, referencia, strict=True))]


def _exacto(nombre, calculado, referencia):
    return [(nombre, float(calculado), referencia, 1e-8 * abs(referencia) + 1e-12)]


@caso("Kattan 5.1: armadura plana")
def kattan_5_1():
    m = Modelo("plano")
    m.material("m", 210e6), m.seccion("s", 1e-4)
    for x, y in ((0, 0), (4, 0), (2, 3)):
        m.nodo(x, y)
    for i, j in ((1, 2), (1, 3), (2, 3)):
        m.barra(i, j, "m", "s")
    m.apoyo(1, "ux uy"), m.apoyo(2, "uy")
    m.carga(3, fx=5, fy=-10)
    r = m.resolver()
    return [
        *_filas("u2x", r.desplazamiento(2)[:1], [0.0011], 5e-5),
        *_filas("u3", r.desplazamiento(3)[:2], [0.0020, -0.0016], 5e-5),
        *_filas("R1", r.reaccion(1)[:2], [-5, 1.25], 5e-5),
        *_filas("R2", r.reaccion(2)[1:2], [8.75], 5e-5),
        *_filas("esfuerzo", map(r.esfuerzo, (1, 2)), [5.8333e4, -1.5023e4], 0.5),
        *_filas("esfuerzo3", [r.esfuerzo(3)], [-1.0516e5], 5),
    ]


@caso("Kattan 5.2: armadura plana con apoyo inclinado")
def kattan_5_2():
    m = Modelo("plano")
    m.material("m", 70e6), m.seccion("s", 0.004)
    for x, y in ((0, 0), (0, 3.5), (4, 3.5), (4, 0)):
        m.nodo(x, y)
    for i, j in ((1, 2), (1, 4), (1, 3), (2, 4), (2, 3), (3, 4)):
        m.barra(i, j, "m", "s")
    m.apoyo(1, "ux uy"), m.apoyo(4, "uy", angulo=45)
    m.carga(3, fx=30)
    r = m.resolver()
    c, d = math.sqrt(0.5), math.hypot(4, 3.5)
    u4, r4 = r.desplazamiento(4), r.reaccion(4)
    return [
        *_filas("u2", r.desplazamiento(2)[:2], [0.6053e-3, 0.1590e-3], 5e-8),
        *_filas("u3", r.desplazamiento(3)[:2], [0.8129e-3, -0.3366e-3], 5e-8),
        *_filas("u4 en el plano del apoyo", [c * (u4[0] + u4[1])], [-0.2367e-3], 5e-8),
        *_filas("R1", r.reaccion(1)[:2], [-3.75, -26.25], 5e-5),
        *_filas("R4 normal al apoyo", [c * (r4[1] - r4[0])], [37.1231], 5e-5),
        # El libro da otros esfuerzos en las barras que llegan al nodo 4 (2, 4 y 6): usa
        # el desplazamiento inclinado de ese nodo como si fuera horizontal, y con ellos los
        # nodos no quedan en equilibrio. Su referencia sale aquí del equilibrio de los nodos
        # 1, 2 y 3 con las reacciones y los otros esfuerzos publicados.
        *_filas("esfuerzo", [r.esfuerzo(n) for n in (1, 3, 5)], [3.1791e3, 5.1380e3, 3.6333e3], 0.05),
        *_filas(
            "esfuerzo por equilibrio",
            [r.esfuerzo(n) for n in (2, 4, 6)],
            [3.75 / 0.004 - 5.1380e3 * 4 / d, -3.1791e3 * d / 3.5, -5.1380e3 * 3.5 / d],
            0.1,
        ),
    ]


@caso("Kattan 6.1: armadura espacial")
def kattan_6_1():
    m = Modelo()
    m.material("m", 200e6), m.seccion("s1", 0.001), m.seccion("s2", 0.002)
    for p in ((0, 0, -4), (-3, 0, 0), (0, 0, 4), (0, 5, 0)):
        m.nodo(*p)
    for i, s in ((1, "s1"), (2, "s2"), (3, "s1")):
        m.barra(i, 4, "m", s)
        m.apoyo(i, "articulado")
    m.carga(4, fx=12)
    r = m.resolver()
    return [
        *_filas("u4", r.desplazamiento(4)[:3], [0.0015, -0.0005, 0], 5e-5),
        *_filas("R1", r.reaccion(1)[:3], [0, 10, 8], 5e-5),
        *_filas("R2", r.reaccion(2)[:3], [-12, -20, 0], 5e-5),
        *_filas("R3", r.reaccion(3)[:3], [0, 10, -8], 5e-5),
        *_filas("esfuerzo", map(r.esfuerzo, (1, 2, 3)), [-1.2806e4, 1.1662e4, -1.2806e4], 0.5),
    ]


@caso("Kattan 7.1: viga con carga puntual")
def kattan_7_1():
    m = Modelo("plano")
    m.material("m", 210e6), m.seccion("s", 1, Iz=60e-6)
    for x in (0, 2, 4):
        m.nodo(x)
    m.viga(1, 2, "m", "s"), m.viga(2, 3, "m", "s")
    m.apoyo(1), m.apoyo(3, "uy")
    m.carga(2, fy=-20)
    r = m.resolver()
    vm = [1, 5, 7, 11]
    return [
        *_filas("u2", r.desplazamiento(2)[[1, 5]], [-0.9259e-3, -0.1984e-3], 5e-8),
        *_filas("giro3", r.desplazamiento(3)[5:], [0.7937e-3], 5e-8),
        *_filas("R1", r.reaccion(1)[[1, 5]], [13.75, 15], 5e-5),
        *_filas("R3", r.reaccion(3)[1:2], [6.25], 5e-5),
        *_filas("f1", r.fuerzas(1)[vm], [13.75, 15, -13.75, 12.5], 5e-5),
        *_filas("f2", r.fuerzas(2)[vm], [-6.25, -12.5, 6.25, 0], 5e-5),
    ]


@caso("Kattan 7.2: viga continua con carga distribuida")
def kattan_7_2():
    m = Modelo("plano")
    m.material("m", 210e6), m.seccion("s", 1, Iz=5e-6)
    for x in (0, 3, 7, 9):
        m.nodo(x)
    for i in (1, 2, 3):
        m.viga(i, i + 1, "m", "s")
        m.apoyo(i, "uy")
    m.apoyo(4)
    m.carga_distribuida(2, (0, -7, 0))
    r = m.resolver()
    vm = [1, 5, 7, 11]
    # El libro redondea el momento equivalente 28/3 a 9.333, y eso mueve la quinta cifra.
    return [
        *_filas("giro", [r.desplazamiento(n)[5] for n in (1, 2, 3)], [0.0027, -0.0054, 0.0039], 5e-5),
        *_filas("f1", r.fuerzas(1)[vm], [-1.8937, 0, 1.8937, -5.6810], 5e-4),
        *_filas("f2", r.fuerzas(2)[vm], [13.3913, 5.6810, 14.6087, -8.1157], 5e-4),
        *_filas("f3", r.fuerzas(3)[vm], [6.0867, 8.1157, -6.0867, 4.0578], 5e-4),
    ]


@caso("Kattan 8.1: marco plano")
def kattan_8_1():
    m = Modelo("plano")
    m.material("m", 210e6), m.seccion("s", 2e-2, Iz=5e-5)
    for x, y in ((0, 0), (0, 3), (4, 3), (4, 0)):
        m.nodo(x, y)
    for i in (1, 2, 3):
        m.viga(i, i + 1, "m", "s")
    m.apoyo(1), m.apoyo(4)
    m.carga(2, fx=-20), m.carga(3, mz=12)
    r = m.resolver()
    p = [0, 1, 5, 6, 7, 11]
    return [
        *_filas("u2", r.desplazamiento(2)[[0, 1, 5]], [-0.0038, 0, 0.0008], 5e-5),
        *_filas("u3", r.desplazamiento(3)[[0, 1, 5]], [-0.0038, 0, 0.0014], 5e-5),
        *_filas("R1", r.reaccion(1)[[0, 1, 5]], [12.1897, 8.5865, -21.0253], 5e-5),
        *_filas("R4", r.reaccion(4)[[0, 1, 5]], [7.8103, -8.5865, -16.6286], 5e-5),
        *_filas("f1", r.fuerzas(1)[p], [8.5865, -12.1897, -21.0253, -8.5865, 12.1897, -15.5438], 5e-5),
        *_filas("f2", r.fuerzas(2)[p], [-7.8103, 8.5865, 15.5438, 7.8103, -8.5865, 18.8023], 5e-5),
        *_filas("f3", r.fuerzas(3)[p], [-8.5865, -7.8103, -6.8023, 8.5865, 7.8103, -16.6286], 5e-5),
    ]


@caso("Kattan 8.2: marco plano con carga distribuida")
def kattan_8_2():
    m = Modelo("plano")
    m.material("m", 200e6), m.seccion("s", 4e-2, Iz=1e-6)
    for x, y in ((0, 3), (2, 0), (6, 0)):
        m.nodo(x, y)
    m.viga(1, 2, "m", "s"), m.viga(2, 3, "m", "s")
    m.apoyo(1), m.apoyo(3)
    m.carga_distribuida(2, (0, -8, 0))
    r = m.resolver()
    p = [0, 1, 5, 6, 7, 11]
    # Igual que en 7.2, el libro redondea el momento equivalente 32/3 a 10.667.
    return [
        *_filas("u2", r.desplazamiento(2)[[0, 1, 5]], [0, 0, -0.0253], 5e-5),
        *_filas("R1", r.reaccion(1)[[0, 1, 5]], [-12.2064, 14.1031, -2.8039], 5e-4),
        *_filas("f1", r.fuerzas(1)[p], [-18.5054, -2.3333, -2.8039, 18.5054, 2.3333, -5.6090], 5e-4),
        *_filas("f2", r.fuerzas(2)[p], [-12.2064, 14.1031, 5.6090, 12.2064, 17.8969, -13.1965], 5e-4),
    ]


@caso("Kattan 9.1: emparrillado")
def kattan_9_1():
    m = Modelo("emparrillado")
    m.material("m", 210e6, G=84e6), m.seccion("s", 1, Iy=20e-5, J=5e-5)
    for x, y in ((0, 0), (-4, 0), (-4, 4), (0, 4)):
        m.nodo(x, y)
    for j in (2, 3, 4):
        m.viga(1, j, "m", "s")
        m.apoyo(j)
    m.carga(1, fz=-20)
    r = m.resolver()
    # El libro orienta los ejes de otra forma; se comparan fuerzas y magnitudes de momento.
    f = [r.fuerzas(n) for n in (1, 2, 3)]
    u = r.desplazamiento(1)
    return [
        *_filas("uz1", u[2:3], [-0.0033], 5e-5),
        *_filas("|giro1|", abs(u[3:5]), [0.0010, 0.0010], 5e-5),
        *_filas("Rz", [r.reaccion(n)[2] for n in (2, 3, 4)], [10.7937, -1.5874, 10.7937], 5e-5),
        *_filas("|torsión|", [abs(v[3]) for v in f], [1.0189, 0, 1.0189], 5e-5),
        *_filas("|M| en 1", [abs(v[4]) for v in f], [11.3984, 14.6788, 11.3984], 5e-5),
        *_filas("|M| en apoyo", [abs(v[10]) for v in f], [31.7764, 5.6992, 31.7764], 5e-5),
    ]


@caso("Kattan 10.1: marco espacial")
def kattan_10_1():
    m = Modelo()
    m.material("m", 210e6, G=84e6), m.seccion("s", 2e-2, Iy=10e-5, Iz=20e-5, J=5e-5)
    for p in ((0, 0, 0), (3, 0, 0), (0, 0, -3), (0, -4, 0)):
        m.nodo(*p)
    for j in (2, 3, 4):
        m.viga(1, j, "m", "s")
        m.apoyo(j)
    m.carga(1, fx=-10, fz=20)
    r = m.resolver()
    return [
        *_filas(
            "u1",
            r.desplazamiento(1),
            [-0.0705e-4, -0.0007e-4, 0.1418e-4, 0.0145e-4, 0.0175e-4, 0.0114e-4],
            5e-9,
        ),
        *_filas("R2", r.reaccion(2), [9.8721, -0.0306, -0.1078, -0.0020, -0.1740, 0.0299], 5e-5),
        *_filas("R3", r.reaccion(3), [0.0903, -0.0393, -19.8477, 0.0387, 0.1232, -0.0016], 5e-5),
        *_filas("R4", r.reaccion(4), [0.0376, 0.0699, -0.0444, -0.0964, -0.0018, -0.0872], 5e-5),
    ]


@caso("Exacta: voladizo con cortante y carga triangular")
def voladizo_timoshenko():
    E, G, L, q, P = 200e9, 80e9, 1.5, 4e3, 7e3
    m = Modelo()
    m.material("m", E, G=G)
    m.seccion("s", 0.02, Iy=3e-5, Iz=5e-5, J=1e-5, Asy=0.016, Asz=0.012)
    m.nodo(0, 0, 0), m.nodo(L, 0, 0)
    m.viga(1, 2, "m", "s")
    m.apoyo(1)
    m.carga_distribuida(1, (0, 0, 0), (0, q, 0))
    m.carga(2, fz=P)
    r = m.resolver()
    u = r.desplazamiento(2)
    return [
        *_exacto("uy", u[1], 11 * q * L**4 / (120 * E * 5e-5) + q * L**2 / (3 * G * 0.016)),
        *_exacto("uz", u[2], P * L**3 / (3 * E * 3e-5) + P * L / (G * 0.012)),
        *_exacto("Mz del apoyo", r.reaccion(1)[5], -q * L**2 / 3),
    ]


@caso("Exacta: viga simplemente apoyada, flecha y momento al centro")
def viga_simple():
    E, L, q = 200e9, 6.0, 5e3
    m = Modelo("plano")
    m.material("m", E), m.seccion_rectangular("s", 0.2, 0.4)
    m.nodo(0), m.nodo(L)
    m.viga(1, 2, "m", "s")
    m.apoyo(1, "ux uy"), m.apoyo(2, "uy")
    m.carga_distribuida(1, (0, -q, 0))
    r = m.resolver()
    d, Iz = r.diagrama(1, 3), 0.2 * 0.4**3 / 12
    return [
        *_exacto("flecha", d["v"][1], -5 * q * L**4 / (384 * E * Iz)),
        *_exacto("momento", d["Mz"][1], q * L**2 / 8),
        *_exacto("esfuerzo máximo", r.esfuerzo(1)[1], q * L**2 / 8 * 0.2 / Iz),
    ]


@caso("Exacta: viga empotrada y articulada")
def viga_articulada():
    E, Iz, L, q = 200e9, 1e-4, 5.0, 3e3
    m = Modelo("plano")
    m.material("m", E), m.seccion("s", 0.01, Iz=Iz)
    m.nodo(0), m.nodo(L)
    m.viga(1, 2, "m", "s", articulado="j")
    m.apoyo(1), m.apoyo(2)
    m.carga_distribuida(1, (0, -q, 0))
    r = m.resolver()
    return [
        *_exacto("R1y", r.reaccion(1)[1], 5 * q * L / 8),
        *_exacto("M1", r.reaccion(1)[5], q * L**2 / 8),
        *_exacto("R2y", r.reaccion(2)[1], 3 * q * L / 8),
    ]


def ejecutar():
    """Devuelve [(titulo, filas)] con todos los casos calculados."""
    from .validacion_mallado import CASOS as MALLADO
    from .validacion_solidos import CASOS as SOLIDOS
    from .validacion_termica import CASOS as TERMICOS

    return [(titulo, f()) for titulo, f in (*CASOS, *SOLIDOS, *TERMICOS, *MALLADO)]


def reporte(detalle=False):
    """Devuelve (texto, todo_bien)."""
    lineas, bien = [], True
    for titulo, filas in ejecutar():
        # Margen de punto flotante para valores que caen justo en el medio del redondeo.
        fallas = [f for f in filas if not abs(f[1] - f[2]) <= f[3] * (1 + 1e-6)]
        bien &= not fallas
        lineas.append(f"{'FALLA' if fallas else 'BIEN':6}{titulo} ({len(filas)} valores)")
        for nombre, c, ref, _ in filas if detalle else fallas:
            lineas.append(f"        {nombre:28}{c:14.6g}  referencia {ref:12.6g}")
    return "\n".join(lineas), bien
