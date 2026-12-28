"""Casos de validación térmicos y termoestructurales, con las mismas reglas que los de sólidos."""

from __future__ import annotations

import math

import numpy as np

from .geometria import SolidModel
from .validacion_solidos import _filas, _rel

CASOS = []


def caso(titulo):
    def registrar(f):
        CASOS.append((titulo, f))
        return f

    return registrar


def _barra(L=1.0, a=0.1, n=10, order=2, **propiedades):
    m = SolidModel()
    c = m.box((0, 0, 0), (L, a, a))
    m.material("m", **propiedades)
    m.mesh_settings(order=order), m.mapped_mesh(c, n, 1, 1)
    return m, c


@caso("Two-material wall with convection on both faces")
def pared():
    k1, k2, L1, L2, h1, h2, T1, T2 = 45.0, 0.8, 0.02, 0.1, 25.0, 10.0, 200.0, 20.0
    m = SolidModel()
    a, b = m.box((0, 0, 0), (L1, 0.05, 0.05)), m.box((L1, 0, 0), (L2, 0.05, 0.05))
    m.bond(a, b)
    m.material("acero", conductivity=k1), m.material("aislante", conductivity=k2)
    m.assign("acero", a), m.assign("aislante", b)
    m.mesh_settings(0.02)
    m.convection(m.faces(x="min"), h1, T1), m.convection(m.faces(x="max"), h2, T2)
    r = m.solve_thermal()
    q = (T1 - T2) / (1 / h1 + L1 / k1 + L2 / k2 + 1 / h2)
    qx = r.field("qx")
    m.close()
    return [
        *_rel("T at the interface", r.at((L1, 0.02, 0.02)), T1 - q / h1 - q * L1 / k1, 1e-8),
        *_rel("outer T", r.at((L1 + L2, 0.02, 0.02)), T2 + q / h2, 1e-8),
        *_filas("minimum and maximum flux", [qx.min() / q, qx.max() / q], [1, 1], 1e-7),
    ]


@caso("Tube with prescribed wall temperatures")
def tubo():
    a, b, L, Ta, Tb, k = 0.1, 0.2, 0.05, 300.0, 50.0, 40.0
    m = SolidModel()
    c = m.cylinder((0, 0, 0), "z", b, L)
    m.subtract(c, m.cylinder((0, 0, -1), "z", a, 3))
    m.material("m", conductivity=k), m.mesh_settings(0.03, curvature=24)
    m.temperature(m.faces(radius=a), Ta), m.temperature(m.faces(radius=b), Tb)
    r = m.solve_thermal()
    x = 0.14
    n = r.mesh.nodes
    interior = np.abs(np.hypot(n[:, 0], n[:, 1]) - a) < 1e-6
    Q = r.nodal_heat[-1][interior].sum()
    m.close()
    return [
        *_rel("T en r = 0.14", r.at((x, 0, L / 2)), Ta - (Ta - Tb) * math.log(x / a) / math.log(b / a), 0.002),
        *_rel("total heat", Q, 2 * math.pi * k * L * (Ta - Tb) / math.log(b / a), 2e-3),
    ]


@caso("NAFEMS T4: conduction with convection on two faces")
def nafems_t4():
    m = SolidModel()
    c = m.box((0, 0, 0), (0.6, 1.0, 0.1))
    m.material("m", conductivity=52.0), m.mapped_mesh(c, 12, 20, 1)
    m.temperature(m.faces(y="min"), 100.0)
    m.convection(m.faces(x="max") + m.faces(y="max"), 750.0, 0.0)
    r = m.solve_thermal()
    m.close()
    return _filas("T en E", r.at((0.6, 0.2, 0.05)), 18.3, 0.05)


@caso("Temperature-dependent conductivity with heat generation")
def no_lineal():
    # Con la transformación de Kirchhoff, la integral de k sigue la parábola lineal.
    L, k0, beta, q = 0.2, 20.0, 0.004, 2e5
    m, c = _barra(L, 0.02, 20, conductivity=[(0, k0), (1000, k0 * (1 + 1000 * beta))])
    m.temperature(m.faces(x="min"), 100.0), m.temperature(m.faces(x="max"), 0.0), m.heat_generation(c, q)
    r = m.solve_thermal()
    filas = []
    for x in (0.05, 0.1, 0.15):
        teta = k0 * (100 + beta * 5000) * (1 - x / L) + q * x * (L - x) / 2
        filas += _rel(f"T en x = {x}", r.at((x, 0.01, 0.01)), (math.sqrt(1 + 2 * beta * teta / k0) - 1) / beta, 1e-5)
    m.close()
    return filas + _rel("outgoing heat", -r.nodal_heat[-1].sum(), q * L * 0.02**2, 1e-8)


@caso("NAFEMS T3: transient with sinusoidal temperature")
def nafems_t3():
    m, _ = _barra(0.1, 0.01, 10, density=7200, conductivity=35.0, specific_heat=440.5)
    m.temperature(m.faces(x="min"), 0.0)
    m.temperature(m.faces(x="max"), lambda t: 100 * math.sin(math.pi * t / 40))
    r = m.solve_transient(32, 64, initial=0.0, method="crank-nicolson")
    m.close()
    return _filas("T en x = 0.08", r.at((0.08, 0.005, 0.005)), 36.60, 0.05)


@caso("Plate cooled by convection, transient")
def enfriamiento():
    L, k, rho, cp, Ta, T0 = 0.05, 15.0, 7800.0, 500.0, 20.0, 500.0
    h = 300.0  # Bi = 1
    m, _ = _barra(L, 0.01, 10, density=rho, conductivity=k, specific_heat=cp)
    m.convection(m.faces(x="max"), h, Ta)
    t = 0.5 * L**2 * rho * cp / k
    r = m.solve_transient(t, 200, initial=T0, method="crank-nicolson")
    m.close()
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
        *_rel("T at the insulated wall", r.at((0, 0.005, 0.005)), Ta + (T0 - Ta) * suma[0.0], 2e-4),
        *_rel("T at the surface", r.at((L, 0.005, 0.005)), Ta + (T0 - Ta) * suma[1.0], 2e-4),
    ]


@caso("Temperature-dependent specific heat: energy conservation")
def entalpia():
    # Un pico de calor específico, como el de un cambio de fase, con calor fijo que entra.
    cp = [(0, 500), (90, 500), (100, 8000), (110, 500), (1000, 500)]
    m, c = _barra(0.02, 0.01, 4, density=1000.0, conductivity=1e4, specific_heat=cp)
    m.heat_generation(c, 1e6)
    r = m.solve_transient(200, 20, initial=0.0)
    m.close()
    # Energía por volumen: 2e8 = rho * (500 T + 75 000) una vez pasado el pico.
    return _rel("final T", r.at((0.01, 0.005, 0.005)), (2e8 / 1000 - 75_000) / 500, 1e-6)


@caso("Free expansion: deformation without stress")
def dilatacion_libre():
    filas = []
    for order, hexa in ((1, True), (2, True), (1, False), (2, False)):
        m = SolidModel()
        c = m.box((0, 0, 0), (1, 0.5, 0.25))
        m.material("m", 200e9, 0.3, expansion=[(20, 11e-6), (420, 15e-6)])
        m.mesh_settings(0.2, order=order)
        if hexa:
            m.mapped_mesh(c, 3, 2, 2)
        for e in "xyz":
            m.support(m.faces(**{e: "min"}), "normal")
        m.apply_temperature(220.0, stress_free=20.0)
        r = m.solve()
        name = f"{r.mesh.bloques[0].kind}"
        filas += _rel(f"ux {name}", r.u[:, 0].max(), 13e-6 * 200, 1e-8)
        filas += _filas(f"von Mises/(E a dT) {name}", r.field("vm").max() / (200e9 * 13e-6 * 200), 0, 1e-8)
        m.close()
    return filas


@caso("Bar fixed at both ends and heated, temperature-dependent E")
def barra_empotrada():
    m, _ = _barra(n=5, E=[(20, 200e9), (520, 100e9)], nu=0.0, expansion=12e-6)
    m.support(m.faces(x="min"), "ux"), m.support(m.faces(x="max"), "ux")
    m.support(m.faces(y="min"), "normal"), m.support(m.faces(z="min"), "normal")
    m.apply_temperature(270.0)
    r = m.solve()
    m.close()
    return _filas("sx", [r.field("sx").min() / 1e6, r.field("sx").max() / 1e6], [-150e9 * 12e-6 * 250 / 1e6] * 2, 1e-6)


@caso("Bar with a gradient: computed temperature, temperature-dependent E and expansion")
def barra_con_gradiente():
    L, T1, T2 = 1.0, 20.0, 520.0
    m, _ = _barra(
        L, 0.1, 10, conductivity=40.0, nu=0.0, E=[(20, 200e9), (520, 100e9)], expansion=[(20, 11e-6), (520, 16e-6)]
    )
    m.temperature(m.faces(x="min"), T1), m.temperature(m.faces(x="max"), T2)
    termico = m.solve_thermal()
    # La malla estructural es otra: tetraedros en lugar de hexaedros.
    m.reset_mesh(), m.mesh_settings(0.07)
    m.support(m.faces(x="min") + m.faces(x="max"), "ux")
    m.support(m.faces(y="min"), "normal"), m.support(m.faces(z="min"), "normal")
    m.apply_temperature(termico)
    r = m.solve()
    # En una dimensión: esfuerzo = -(integral de a dT) / (integral de 1/E).
    x, w = np.polynomial.legendre.leggauss(30)
    T = T1 + (T2 - T1) * (x + 1) / 2
    e = np.interp(T, [20, 520], [11e-6, 16e-6]) * (T - 20)
    ref = -(w @ e) / (w @ (1 / np.interp(T, [20, 520], [200e9, 100e9])))
    R = r.reaction(m.faces(x="min"))[0]
    m.close()
    # La temperatura no varía en la sección, así que la fuerza es la de una barra.
    return _rel("support force", R / 0.01, -ref, 0.001)


@caso("Tube with a radial gradient: Timoshenko thermal stresses")
def tubo_termoelastico():
    a, b, E, nu, al, dT = 0.1, 0.2, 200e9, 0.3, 12e-6, 100.0
    m = SolidModel()
    c = m.cylinder((0, 0, 0), "z", b, 0.05, angle=90)
    m.subtract(c, m.cylinder((0, 0, -1), "z", a, 3))
    m.material("m", E, nu, conductivity=45.0, expansion=al)
    m.mesh_settings(0.02)
    m.temperature(m.faces(radius=a), 20 + dT), m.temperature(m.faces(radius=b), 20.0)
    termico = m.solve_thermal()
    m.reset_mesh(), m.mapped_mesh(c, 8, 8, 1)
    # Deformación plana: extremos fijos en z.
    m.support(m.faces(normal="x") + m.faces(normal="y") + m.faces(normal="z"), "normal")
    m.apply_temperature(termico, stress_free=20.0)
    r = m.solve()
    k, g = math.log(b / a), E * al * dT / (2 * (1 - nu) * math.log(b / a))
    st_a = g * (1 - 2 * b**2 / (b**2 - a**2) * k)
    st_b = g * (1 - 2 * a**2 / (b**2 - a**2) * k)
    sa, sb = r.values(m.faces(radius=a), "s3")[1].mean(), r.values(m.faces(radius=b), "s1")[1].mean()
    # En la pared interior s3 es el menor entre el circunferencial y el axial.
    sz_a = nu * st_a - E * al * dT
    m.close()
    return [
        *_rel("lowest principal, inner", sa, min(st_a, sz_a), 0.02),
        *_rel("hoop, outer", sb, st_b, 0.02),
    ]


@caso("Heated bimetallic plate (Timoshenko)")
def bimetal():
    # Misma rigidez y espesor en las dos capas: curvatura = 3 (a2 - a1) dT / (2 h).
    L, h, a1, a2, dT = 0.2, 0.004, 10e-6, 20e-6, 100.0
    m = SolidModel()
    a, b = m.box((0, 0, 0), (L, 0.004, h / 2)), m.box((0, 0, h / 2), (L, 0.004, h / 2))
    m.bond(a, b)
    m.material("frio", 200e9, 0.0, expansion=a1), m.material("caliente", 200e9, 0.0, expansion=a2)
    m.assign("frio", a), m.assign("caliente", b)
    m.mapped_mesh(a, 40, 1, 1), m.mapped_mesh(b, 40, 1, 1)
    m.support(m.faces(x="min"), "ux"), m.support(m.faces(y="min"), "normal"), m.support(m.edges(x="min", z="min"), "uz")
    m.apply_temperature(20.0 + dT)
    r = m.solve()
    z = r.values(m.edges(x="max", z=h / 2), "uz")[1].mean()
    m.close()
    return _rel("end deflection", -z, 3 * (a2 - a1) * dT / (2 * h) * L**2 / 2, 0.01)


@caso("Natural convection: h as a function of the temperature difference")
def conveccion_natural():
    # h = C (T - Ta)^(1/4); el calor q sale por la cara superior: T - Ta = (q / C)^(4/5).
    C, q, Ta, L, k = 2.0, 1500.0, 25.0, 0.05, 15.0
    m = SolidModel()
    c = m.box((0, 0, 0), (0.02, 0.02, L))
    m.material("m", conductivity=k), m.mapped_mesh(c, 1, 1, 5)
    m.heat_flux(m.faces(z="min"), q)
    m.convection(m.faces(z="max"), lambda d: C * d**0.25, Ta, varies_with="difference")
    r = m.solve_thermal()
    m.close()
    superficie = Ta + (q / C) ** 0.8
    return [
        *_rel("T at the surface", r.at((0.01, 0.01, L)), superficie, 1e-6),
        *_rel("T at the base", r.at((0.01, 0.01, 0)), superficie + q * L / k, 1e-6),
    ]


@caso("Cooling of a small cube by natural convection")
def enfriamiento_natural():
    # Sin gradientes internos: rho c V dT/dt = -A C (T - Ta)^(5/4).
    C, Ta, T0, a, rho, c = 2.0, 20.0, 220.0, 0.02, 7800.0, 500.0
    m = SolidModel()
    s = m.box((0, 0, 0), (a, a, a))
    m.material("m", conductivity=1e5, density=rho, specific_heat=c), m.mapped_mesh(s, 2, 2, 2)
    m.convection(m.faces(), lambda d: C * d**0.25, Ta, varies_with="difference")
    r = m.solve_transient(6000.0, 60, T0, method="crank-nicolson")
    m.close()
    filas = []
    for t in (2000.0, 6000.0):
        teoria = Ta + ((T0 - Ta) ** -0.25 + 6 * C * t / (4 * rho * c * a)) ** -4
        filas += _rel(f"T at {t:g} s", r.at((a / 2, a / 2, a / 2), t), teoria, 1e-3)
    return filas
