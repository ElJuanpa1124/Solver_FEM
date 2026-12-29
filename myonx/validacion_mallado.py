"""Casos de validación de los métodos de malla: cada uno debe dar la misma solución conocida."""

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


def _placa(method):
    """Pared plana con flujo de calor uniforme: la temperatura es lineal y cualquier malla debe dar la exacta."""
    filas = []
    for order in (1, 2):
        m = SolidModel()
        a, b = m.box((0, 0, 0), (0.4, 0.5, 0.3)), m.box((0.4, 0, 0), (0.6, 0.5, 0.3))
        m.bond(a, b)
        m.material("m", 210e9, 0.3, conductivity=50.0, expansion=12e-6)
        m.mesh_settings(0.15, order=order)
        method(m, a, b)
        m.temperature(m.faces(x="min"), 100.0), m.temperature(m.faces(x="max"), 0.0)
        r = m.solve_thermal()
        T = r.temperature()
        filas += _filas(f"maximum error of T, order {order}", np.abs(T - 100 * (1 - r.mesh.nodes[:, 0])).max(), 0, 1e-8)
        # Dilatación libre: el campo lineal de temperatura no produce esfuerzos.
        for e in "xyz":
            m.support(m.faces(**{e: "min"}), "normal")
        m.apply_temperature(120.0, stress_free=20.0)
        s = m.solve().field("vm").max() / (210e9 * 12e-6 * 100)
        filas += _filas(f"von Mises stress in free expansion, order {order}", s, 0, 1e-7)
        m.close()
    return filas


for _titulo, _metodo in (
    ("mapped mesh next to tetrahedra", lambda m, a, b: m.mapped_mesh(a, 3, 3, 2)),
    ("automatic mesh", lambda m, a, b: m.automatic_mesh()),
    ("sweep with prisms", lambda m, a, b: (m.sweep_mesh(a, elements="prisms"), m.sweep_mesh(b, elements="prisms"))),
    ("Frontal and HXT tetrahedra", lambda m, a, b: (m.tetrahedra(a, algorithm="frontal"), m.tetrahedra(b, algorithm="hxt"))),
    ("quadrilaterals on one face", lambda m, a, b: m.face_mesh(m.faces(a, x="max", internal=True))),
    ("inflation layers", lambda m, a, b: m.inflation(m.faces(b, x="max") + m.faces(b, z="max"), 0.004, 4, 1.5)),
    ("tetrahedra split into hexahedra", lambda m, a, b: m.split_into_hexahedra(a)),
    ("separately meshed solids", lambda m, a, b: (m.sweep_mesh(b), m.generate_mesh(b))),
):  # fmt: skip
    caso(f"Exact: linear temperature and free expansion with {_titulo}")(lambda f=_metodo: _placa(f))


def _tubo(method, a=1.0, b=2.0, p=10e6, E=210e9, nu=0.3):
    """Lamé, deformación plana, en medio tubo: error relativo del desplazamiento y del esfuerzo en la pared interior."""
    m = SolidModel()
    c = m.cylinder((0, 0, 0), "z", b, 0.3, angle=180)
    m.subtract(c, m.cylinder((0, 0, -1), "z", a, 3))
    m.material("m", E, nu), m.mesh_settings(0.15)
    method(m, c)
    m.support(m.faces(y="min") + m.faces(z="min") + m.faces(z="max"), "normal")
    m.support(m.points(x="min", y="min", z="min"), ux=-_radial(b, a, b, p, E, nu))
    inside = m.faces(radius=a)
    m.pressure(inside, p)
    r = m.solve()
    x, _ = r.values(inside, "u")
    u = np.einsum("ij,ij->i", r.u[r.nodes(inside)][:, :2], x[:, :2]).mean() / a
    s = r.values(inside, "s1")[1].mean()
    m.close()
    k = p * a**2 / (b**2 - a**2)
    return [
        *_rel("radial u, inner", u, _radial(a, a, b, p, E, nu), 0.002),
        *_rel("s1 inner", s, k * (1 + b**2 / a**2), 0.02),
    ]


def _radial(r, a, b, p, E, nu):
    k = p * a**2 / (b**2 - a**2)
    return (1 + nu) / E * k * ((1 - 2 * nu) * r + b**2 / r)


for _titulo, _metodo in (
    ("straight sweep", lambda m, c: m.sweep_mesh(c, layers=2, source=m.faces(z="min"))),
    ("sweep revolved 180°", lambda m, c: m.sweep_mesh(c, layers=20, source=m.faces(near=((1.5, 0, 0.15), 0.01)))),
    ("inflation layers next to the pressure", lambda m, c: m.inflation(m.faces(radius=1.0), 0.01, 5, 1.4)),
    ("automatic mesh", lambda m, c: m.automatic_mesh()),
    ("tetrahedra split into hexahedra", lambda m, c: m.split_into_hexahedra(c)),
):
    caso(f"Lamé: half tube with {_titulo}")(lambda f=_metodo: _tubo(f))


@caso("Mesh graded toward a suddenly heated face")
def choque():
    k, rho, cp, T0, T1, t = 20.0, 7800.0, 500.0, 0.0, 100.0, 1.0
    m = SolidModel()
    c = m.box((0, 0, 0), (0.1, 0.01, 0.01))
    m.material("m", conductivity=k, density=rho, specific_heat=cp)
    m.mapped_mesh(c, 24, 1, 1, ratio=(1.25, 1, 1))
    m.temperature(m.faces(x="min"), T1)
    r = m.solve_transient(t, 100, initial=T0, method="crank-nicolson")
    x = 0.002
    exacta = T1 * math.erfc(x / (2 * math.sqrt(k / (rho * cp) * t)))
    T = r.at((x, 0.005, 0.005))
    m.close()
    return _rel("T at 2 mm from the surface", T, exacta, 0.01)


@caso("Stretched bar stitched from loose faces")
def cosida():
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from . import reparacion

    m = SolidModel()
    c = m.box((0, 0, 0), (0.4, 0.1, 0.1))
    caras = [reparacion.copia(f) for f in reparacion.partes(reparacion.Pieza(*c.ids).solido, reparacion.CARA)]
    m.delete(c)
    with TemporaryDirectory() as d:
        reparacion.escribir(reparacion.juntar(caras), Path(d) / "bar.brep")
        m.import_cad(Path(d) / "bar.brep")
    (c,) = m.stitch(m.surfaces[0])
    m.material("m", 200e9, 0.3)
    m.mesh_settings(size=0.05)
    for eje, gdl in zip("xyz", ("ux", "uy", "uz")):
        m.support(m.faces(**{eje: "min"}), gdl)
    m.pressure(m.faces(x="max"), -100e6)
    r = m.solve()
    u = r.values(m.faces(x="max"), "ux")[1].mean()
    v = c.volume
    m.close()
    return [*_rel("volume", v, 4e-3, 1e-9), *_rel("elongation", u, 100e6 / 200e9 * 0.4, 1e-6)]
