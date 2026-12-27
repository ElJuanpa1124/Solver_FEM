"""Casos de validación térmicos y termoestructurales, con las mismas reglas que los de sólidos."""

from __future__ import annotations

import math

import numpy as np

from .geometria import ModeloSolido
from .validacion_solidos import _filas, _rel

CASOS = []


def caso(titulo):
    def registrar(f):
        CASOS.append((titulo, f))
        return f

    return registrar


def _barra(L=1.0, a=0.1, n=10, orden=2, **propiedades):
    m = ModeloSolido()
    c = m.caja((0, 0, 0), (L, a, a))
    m.material("m", **propiedades)
    m.mallado(orden=orden), m.estructurar(c, n, 1, 1)
    return m, c


@caso("Pared de dos materiales con convección en las dos caras")
def pared():
    k1, k2, L1, L2, h1, h2, T1, T2 = 45.0, 0.8, 0.02, 0.1, 25.0, 10.0, 200.0, 20.0
    m = ModeloSolido()
    a, b = m.caja((0, 0, 0), (L1, 0.05, 0.05)), m.caja((L1, 0, 0), (L2, 0.05, 0.05))
    m.unir_caras(a, b)
    m.material("acero", conductividad=k1), m.material("aislante", conductividad=k2)
    m.asignar("acero", a), m.asignar("aislante", b)
    m.mallado(0.02)
    m.conveccion(m.caras(x="min"), h1, T1), m.conveccion(m.caras(x="max"), h2, T2)
    r = m.resolver_termico()
    q = (T1 - T2) / (1 / h1 + L1 / k1 + L2 / k2 + 1 / h2)
    qx = r.campo("qx")
    m.cerrar()
    return [
        *_rel("T de la junta", r.en((L1, 0.02, 0.02)), T1 - q / h1 - q * L1 / k1, 1e-8),
        *_rel("T exterior", r.en((L1 + L2, 0.02, 0.02)), T2 + q / h2, 1e-8),
        *_filas("flujo mínimo y máximo", [qx.min() / q, qx.max() / q], [1, 1], 1e-7),
    ]


@caso("Tubo con temperaturas fijas en sus paredes")
def tubo():
    a, b, L, Ta, Tb, k = 0.1, 0.2, 0.05, 300.0, 50.0, 40.0
    m = ModeloSolido()
    c = m.cilindro((0, 0, 0), "z", b, L)
    m.restar(c, m.cilindro((0, 0, -1), "z", a, 3))
    m.material("m", conductividad=k), m.mallado(0.03, curvatura=24)
    m.temperatura(m.caras(radio=a), Ta), m.temperatura(m.caras(radio=b), Tb)
    r = m.resolver_termico()
    x = 0.14
    n = r.malla.nodos
    interior = np.abs(np.hypot(n[:, 0], n[:, 1]) - a) < 1e-6
    Q = r.calor_nodal[-1][interior].sum()
    m.cerrar()
    return [
        *_rel("T en r = 0.14", r.en((x, 0, L / 2)), Ta - (Ta - Tb) * math.log(x / a) / math.log(b / a), 0.002),
        *_rel("calor total", Q, 2 * math.pi * k * L * (Ta - Tb) / math.log(b / a), 2e-3),
    ]


@caso("NAFEMS T4: conducción con convección en dos caras")
def nafems_t4():
    m = ModeloSolido()
    c = m.caja((0, 0, 0), (0.6, 1.0, 0.1))
    m.material("m", conductividad=52.0), m.estructurar(c, 12, 20, 1)
    m.temperatura(m.caras(y="min"), 100.0)
    m.conveccion(m.caras(x="max") + m.caras(y="max"), 750.0, 0.0)
    r = m.resolver_termico()
    m.cerrar()
    return _filas("T en E", r.en((0.6, 0.2, 0.05)), 18.3, 0.05)


@caso("Conductividad según la temperatura y calor generado")
def no_lineal():
    # Con la transformación de Kirchhoff, la integral de k sigue la parábola lineal.
    L, k0, beta, q = 0.2, 20.0, 0.004, 2e5
    m, c = _barra(L, 0.02, 20, conductividad=[(0, k0), (1000, k0 * (1 + 1000 * beta))])
    m.temperatura(m.caras(x="min"), 100.0), m.temperatura(m.caras(x="max"), 0.0), m.generacion(c, q)
    r = m.resolver_termico()
    filas = []
    for x in (0.05, 0.1, 0.15):
        teta = k0 * (100 + beta * 5000) * (1 - x / L) + q * x * (L - x) / 2
        filas += _rel(f"T en x = {x}", r.en((x, 0.01, 0.01)), (math.sqrt(1 + 2 * beta * teta / k0) - 1) / beta, 1e-5)
    m.cerrar()
    return filas + _rel("calor que sale", -r.calor_nodal[-1].sum(), q * L * 0.02**2, 1e-8)


@caso("NAFEMS T3: transitorio con temperatura senoidal")
def nafems_t3():
    m, _ = _barra(0.1, 0.01, 10, densidad=7200, conductividad=35.0, calor_especifico=440.5)
    m.temperatura(m.caras(x="min"), 0.0)
    m.temperatura(m.caras(x="max"), lambda t: 100 * math.sin(math.pi * t / 40))
    r = m.resolver_transitorio(32, 64, inicial=0.0, metodo="crank-nicolson")
    m.cerrar()
    return _filas("T en x = 0.08", r.en((0.08, 0.005, 0.005)), 36.60, 0.05)


@caso("Placa que se enfría por convección, transitorio")
def enfriamiento():
    L, k, rho, cp, Ta, T0 = 0.05, 15.0, 7800.0, 500.0, 20.0, 500.0
    h = 300.0  # Bi = 1
    m, _ = _barra(L, 0.01, 10, densidad=rho, conductividad=k, calor_especifico=cp)
    m.conveccion(m.caras(x="max"), h, Ta)
    t = 0.5 * L**2 * rho * cp / k
    r = m.resolver_transitorio(t, 200, inicial=T0, metodo="crank-nicolson")
    m.cerrar()
    suma = {0.0: 0.0, 1.0: 0.0}
    for n in range(20):
        lo, hi = n * math.pi, n * math.pi + math.pi / 2
        for _ in range(60):  # z tan z = Bi
            z = (lo + hi) / 2
            lo, hi = (z, hi) if z * math.tan(z) < h * L / k else (lo, z)
        c = 4 * math.sin(z) / (2 * z + math.sin(2 * z)) * math.exp(-z * z * 0.5)
        for x in suma:
            suma[x] += c * math.cos(z * x)
    return [
        *_rel("T en la pared aislada", r.en((0, 0.005, 0.005)), Ta + (T0 - Ta) * suma[0.0], 2e-4),
        *_rel("T en la superficie", r.en((L, 0.005, 0.005)), Ta + (T0 - Ta) * suma[1.0], 2e-4),
    ]


@caso("Calor específico según la temperatura: se conserva la energía")
def entalpia():
    # Un pico de calor específico, como el de un cambio de fase, con calor fijo que entra.
    cp = [(0, 500), (90, 500), (100, 8000), (110, 500), (1000, 500)]
    m, c = _barra(0.02, 0.01, 4, densidad=1000.0, conductividad=1e4, calor_especifico=cp)
    m.generacion(c, 1e6)
    r = m.resolver_transitorio(200, 20, inicial=0.0)
    m.cerrar()
    # Energía por volumen: 2e8 = rho * (500 T + 75 000) una vez pasado el pico.
    return _rel("T final", r.en((0.01, 0.005, 0.005)), (2e8 / 1000 - 75_000) / 500, 1e-6)


@caso("Dilatación libre: se deforma sin esfuerzos")
def dilatacion_libre():
    filas = []
    for orden, hexa in ((1, True), (2, True), (1, False), (2, False)):
        m = ModeloSolido()
        c = m.caja((0, 0, 0), (1, 0.5, 0.25))
        m.material("m", 200e9, 0.3, dilatacion=[(20, 11e-6), (420, 15e-6)])
        m.mallado(0.2, orden=orden)
        if hexa:
            m.estructurar(c, 3, 2, 2)
        for e in "xyz":
            m.apoyo(m.caras(**{e: "min"}), "normal")
        m.aplicar_temperatura(220.0, sin_esfuerzos=20.0)
        r = m.resolver()
        nombre = f"{r.malla.bloques[0].tipo}"
        filas += _rel(f"ux {nombre}", r.u[:, 0].max(), 13e-6 * 200, 1e-8)
        filas += _filas(f"von Mises/(E a dT) {nombre}", r.campo("vm").max() / (200e9 * 13e-6 * 200), 0, 1e-8)
        m.cerrar()
    return filas


@caso("Barra empotrada en los extremos y calentada, con E según la temperatura")
def barra_empotrada():
    m, _ = _barra(n=5, E=[(20, 200e9), (520, 100e9)], nu=0.0, dilatacion=12e-6)
    m.apoyo(m.caras(x="min"), "ux"), m.apoyo(m.caras(x="max"), "ux")
    m.apoyo(m.caras(y="min"), "normal"), m.apoyo(m.caras(z="min"), "normal")
    m.aplicar_temperatura(270.0)
    r = m.resolver()
    m.cerrar()
    return _filas("sx", [r.campo("sx").min() / 1e6, r.campo("sx").max() / 1e6], [-150e9 * 12e-6 * 250 / 1e6] * 2, 1e-6)


@caso("Barra con gradiente: temperatura calculada, E y dilatación según la temperatura")
def barra_con_gradiente():
    L, T1, T2 = 1.0, 20.0, 520.0
    m, _ = _barra(
        L, 0.1, 10, conductividad=40.0, nu=0.0, E=[(20, 200e9), (520, 100e9)], dilatacion=[(20, 11e-6), (520, 16e-6)]
    )
    m.temperatura(m.caras(x="min"), T1), m.temperatura(m.caras(x="max"), T2)
    termico = m.resolver_termico()
    # La malla estructural es otra: tetraedros en lugar de hexaedros.
    m.reiniciar_malla(), m.mallado(0.07)
    m.apoyo(m.caras(x="min") + m.caras(x="max"), "ux")
    m.apoyo(m.caras(y="min"), "normal"), m.apoyo(m.caras(z="min"), "normal")
    m.aplicar_temperatura(termico)
    r = m.resolver()
    # En una dimensión: esfuerzo = -(integral de a dT) / (integral de 1/E).
    x, w = np.polynomial.legendre.leggauss(30)
    T = T1 + (T2 - T1) * (x + 1) / 2
    e = np.interp(T, [20, 520], [11e-6, 16e-6]) * (T - 20)
    ref = -(w @ e) / (w @ (1 / np.interp(T, [20, 520], [200e9, 100e9])))
    R = r.reaccion(m.caras(x="min"))[0]
    m.cerrar()
    # La temperatura no varía en la sección, así que la fuerza es la de una barra.
    return _rel("fuerza en el apoyo", R / 0.01, -ref, 0.001)


@caso("Tubo con gradiente radial: esfuerzos térmicos de Timoshenko")
def tubo_termoelastico():
    a, b, E, nu, al, dT = 0.1, 0.2, 200e9, 0.3, 12e-6, 100.0
    m = ModeloSolido()
    c = m.cilindro((0, 0, 0), "z", b, 0.05, angulo=90)
    m.restar(c, m.cilindro((0, 0, -1), "z", a, 3))
    m.material("m", E, nu, conductividad=45.0, dilatacion=al)
    m.mallado(0.02)
    m.temperatura(m.caras(radio=a), 20 + dT), m.temperatura(m.caras(radio=b), 20.0)
    termico = m.resolver_termico()
    m.reiniciar_malla(), m.estructurar(c, 8, 8, 1)
    # Deformación plana: extremos fijos en z.
    m.apoyo(m.caras(normal="x") + m.caras(normal="y") + m.caras(normal="z"), "normal")
    m.aplicar_temperatura(termico, sin_esfuerzos=20.0)
    r = m.resolver()
    k, g = math.log(b / a), E * al * dT / (2 * (1 - nu) * math.log(b / a))
    st_a = g * (1 - 2 * b**2 / (b**2 - a**2) * k)
    st_b = g * (1 - 2 * a**2 / (b**2 - a**2) * k)
    sa, sb = r.valores(m.caras(radio=a), "s3")[1].mean(), r.valores(m.caras(radio=b), "s1")[1].mean()
    # En la pared interior s3 es el menor entre el circunferencial y el axial.
    sz_a = nu * st_a - E * al * dT
    m.cerrar()
    return [
        *_rel("menor principal interior", sa, min(st_a, sz_a), 0.02),
        *_rel("circunferencial exterior", sb, st_b, 0.02),
    ]


@caso("Placa bimetálica calentada (Timoshenko)")
def bimetal():
    # Misma rigidez y espesor en las dos capas: curvatura = 3 (a2 - a1) dT / (2 h).
    L, h, a1, a2, dT = 0.2, 0.004, 10e-6, 20e-6, 100.0
    m = ModeloSolido()
    a, b = m.caja((0, 0, 0), (L, 0.004, h / 2)), m.caja((0, 0, h / 2), (L, 0.004, h / 2))
    m.unir_caras(a, b)
    m.material("frio", 200e9, 0.0, dilatacion=a1), m.material("caliente", 200e9, 0.0, dilatacion=a2)
    m.asignar("frio", a), m.asignar("caliente", b)
    m.estructurar(a, 40, 1, 1), m.estructurar(b, 40, 1, 1)
    m.apoyo(m.caras(x="min"), "ux"), m.apoyo(m.caras(y="min"), "normal"), m.apoyo(m.aristas(x="min", z="min"), "uz")
    m.aplicar_temperatura(20.0 + dT)
    r = m.resolver()
    z = r.valores(m.aristas(x="max", z=h / 2), "uz")[1].mean()
    m.cerrar()
    return _rel("flecha del extremo", -z, 3 * (a2 - a1) * dT / (2 * h) * L**2 / 2, 0.01)


@caso("Convección natural: h según la diferencia de temperatura")
def conveccion_natural():
    # h = C (T - Ta)^(1/4); el calor q sale por la cara superior: T - Ta = (q / C)^(4/5).
    C, q, Ta, L, k = 2.0, 1500.0, 25.0, 0.05, 15.0
    m = ModeloSolido()
    c = m.caja((0, 0, 0), (0.02, 0.02, L))
    m.material("m", conductividad=k), m.estructurar(c, 1, 1, 5)
    m.flujo_calor(m.caras(z="min"), q)
    m.conveccion(m.caras(z="max"), lambda d: C * d**0.25, Ta, segun="diferencia")
    r = m.resolver_termico()
    m.cerrar()
    superficie = Ta + (q / C) ** 0.8
    return [
        *_rel("T en la superficie", r.en((0.01, 0.01, L)), superficie, 1e-6),
        *_rel("T en la base", r.en((0.01, 0.01, 0)), superficie + q * L / k, 1e-6),
    ]


@caso("Enfriamiento de un cubo pequeño por convección natural")
def enfriamiento_natural():
    # Sin gradientes internos: rho c V dT/dt = -A C (T - Ta)^(5/4).
    C, Ta, T0, a, rho, c = 2.0, 20.0, 220.0, 0.02, 7800.0, 500.0
    m = ModeloSolido()
    s = m.caja((0, 0, 0), (a, a, a))
    m.material("m", conductividad=1e5, densidad=rho, calor_especifico=c), m.estructurar(s, 2, 2, 2)
    m.conveccion(m.caras(), lambda d: C * d**0.25, Ta, segun="diferencia")
    r = m.resolver_transitorio(6000.0, 60, T0, metodo="crank-nicolson")
    m.cerrar()
    filas = []
    for t in (2000.0, 6000.0):
        teoria = Ta + ((T0 - Ta) ** -0.25 + 6 * C * t / (4 * rho * c * a)) ** -4
        filas += _rel(f"T a los {t:g} s", r.en((a / 2, a / 2, a / 2), t), teoria, 1e-3)
    return filas
