"""Casos de validación de perfiles, vigas a partir de sólidos y uniones entre mallas distintas."""

from __future__ import annotations

import math

import numpy as np

from . import perfiles
from .geometria import SolidModel
from .model import FrameModel
from .seccion import momentos, propiedades
from .validacion_solidos import _rel

CASOS = []


def caso(titulo):
    def registrar(f):
        CASOS.append((titulo, f))
        return f

    return registrar


@caso("AISC tables: properties from the outline of rolled profiles")
def perfiles_aisc():
    # Área, Ix e Iy del manual de AISC, en pulgadas; está redondeado a tres cifras y las esquinas son aproximadas.
    tabla = {
        "W12X26": (7.65, 204, 17.3, 0.300), "W18X50": (14.7, 800, 40.1, 1.24), "C8X11.5": (3.37, 32.5, 1.31, 0.130),
        "HSS6X4X1/4": (4.30, 20.9, 11.1, 23.6),
    }  # fmt: skip
    filas = []
    for n, (A, Ix, Iy, J) in tabla.items():
        # Se calculan del contorno; el catálogo guarda para estos perfiles las propiedades publicadas.
        s = propiedades([x / 25.4 for x in perfiles.contorno(perfiles.buscar(n))])
        filas += [*_rel(f"{n} A", s.A, A, 0.015), *_rel(f"{n} Ix", s.Iz, Ix, 0.015), *_rel(f"{n} Iy", s.Iy, Iy, 0.03)]
        filas += _rel(f"{n} J", s.J, J, 0.07)
    return filas


@caso("Exact: section of any outline")
def contornos():
    m = FrameModel()
    m.outline_section("r", [(0, 0), (2, 0), (2, 1), (0, 1)], shear=True)
    a = np.arange(180) * 2 * math.pi / 180
    c = np.column_stack([np.cos(a), np.sin(a)])
    m.outline_section("t", c, [0.8 * c])
    # Serie de Saint-Venant para la torsión de un rectángulo de 2 por 1.
    J = 2 * 1**3 / 3 * (1 - 192 / (math.pi**5 * 2) * sum(math.tanh(k * math.pi) / k**5 for k in range(1, 40, 2)))
    r, t = m.sections["r"], m.sections["t"]
    return [
        *_rel("rectangle Iz", r.Iz, 2 / 3, 1e-9), *_rel("rectangle J", r.J, J, 2e-3),
        *_rel("rectangle shear area", r.Asy, 5 / 6 * 2, 2e-3), *_rel("tube J", t.J, math.pi / 2 * (1 - 0.8**4), 3e-3),
    ]  # fmt: skip


@caso("Exact: unsymmetrical bending of an angle")
def flexion_asimetrica():
    E, L, F = 200e9, 2.0, 1000.0
    m = FrameModel()
    m.material("m", E, 0.3)
    m.angle_section("a", 0.2, 0.1, 0.012)
    m.node(0), m.node(L)
    m.beam(1, 2, "m", "a", y_axis=(0, 0, 1))
    m.support(1), m.load(2, fz=-F)
    r = m.solve()
    lazo = perfiles.angulo(0.2, 0.1, 0.012)
    _, c, (Iyy, Izz, Iyz) = momentos(lazo)
    # En los ejes de los lados: y es el Z global y z, el -Y.
    k = np.linalg.solve([[Izz, Iyz], [Iyz, Iyy]], [-F, 0])
    u = k * L**3 / (3 * E)
    s = -(lazo[0] - c) @ k * L
    d = r.displacement(2)
    return [
        *_rel("vertical displacement", d[2], u[0], 1e-6), *_rel("lateral displacement", d[1], -u[1], 1e-6),
        *_rel("maximum stress", max(map(abs, r.stress(1))), np.abs(s).max(), 1e-6),
    ]  # fmt: skip


@caso("Exact: beam obtained from a solid")
def solido_a_viga():
    E, L, F = 200e3, 1000.0, 1000.0
    m = SolidModel()
    m.material("m", E, 0.3)
    f = m.to_beams(m.box((0, -20, -30), (L, 40, 60)))
    f.support(1, "fixed"), f.load(2, fz=-F)
    u = f.solve().displacement(2)[2]
    m.close()
    G, As = E / 2.6, 2000.0
    return _rel("end displacement", u, -F * L**3 / (3 * E * 40 * 60**3 / 12) - F * L / (G * As), 2e-3)


def _en_partes(n, holgura):
    m = SolidModel()
    m.material("m", 200e3, 0.0, conductivity=50.0)
    b = [m.box((100 * i, 0, 0), (100 - holgura * (i < n - 1), 20, 40)) for i in range(n)]
    for i, x in enumerate(b):
        m.refine(x, 13 + 3 * i)  # mallas distintas
    for x, y in zip(b, b[1:]):
        m.tie(x, y, max_gap=holgura + 0.01)
    return m


@caso("Exact: cantilever in three parts tied across a gap")
def voladizo_en_partes():
    m, F, L = _en_partes(3, 0.5), 1000.0, 300.0
    m.support(m.faces(x=0), "fixed"), m.support(m.faces(y=0), "normal"), m.force(m.faces(x="max"), (0, 0, -F))
    r = m.solve()
    u = r.u[r.mesh.nodes[:, 0] > L - 1e-6, 2].mean()
    m.close()
    # Las holguras son rígidas: solo se deforman los tres tramos.
    tramos = [(0, 99.5), (100, 199.5), (200, 300)]
    flexion = sum((L - a) ** 3 - (L - b) ** 3 for a, b in tramos) / 3
    exacto = -F * flexion / (200e3 * 20 * 40**3 / 12) - 1.2 * F * (L - 1) / (100e3 * 800)
    return [
        *_rel("end displacement", u, exacto, 2e-3),
        *_rel("reaction", r.reactions[:, 2].sum(), F, 1e-6),
    ]


@caso("Exact: conduction through three tied parts")
def conduccion_en_partes():
    m = _en_partes(3, 0.5)
    m.temperature(m.faces(x=0), 100), m.temperature(m.faces(x="max"), 0)
    r = m.solve_thermal()
    x = r.mesh.nodes[:, 0]
    T, q = np.ravel(r.T), np.ravel(r.nodal_heat)
    m.close()
    # La unión no opone resistencia al calor: cuentan los 299 de material.
    exacta = 100 - 100 / 299 * (x - 0.5 * (x > 99.75) - 0.5 * (x > 199.75))
    return [
        ("largest temperature error", float(np.abs(T - exacta).max()), 0.0, 0.2),  # solo junto a las uniones
        *_rel("heat flow", q[x < 1e-6].sum(), 50 * 800 * 100 / 299, 1e-3),
    ]
