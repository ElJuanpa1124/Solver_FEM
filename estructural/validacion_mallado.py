"""Casos de validación de los métodos de malla: cada uno debe dar la misma solución conocida."""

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


def _placa(metodo):
    """Pared plana con flujo de calor uniforme: la temperatura es lineal y cualquier malla debe dar la exacta."""
    filas = []
    for orden in (1, 2):
        m = ModeloSolido()
        a, b = m.caja((0, 0, 0), (0.4, 0.5, 0.3)), m.caja((0.4, 0, 0), (0.6, 0.5, 0.3))
        m.unir_caras(a, b)
        m.material("m", 210e9, 0.3, conductividad=50.0, dilatacion=12e-6)
        m.mallado(0.15, orden=orden)
        metodo(m, a, b)
        m.temperatura(m.caras(x="min"), 100.0), m.temperatura(m.caras(x="max"), 0.0)
        r = m.resolver_termico()
        T = r.temperatura()
        filas += _filas(f"error máximo de T, orden {orden}", np.abs(T - 100 * (1 - r.malla.nodos[:, 0])).max(), 0, 1e-8)
        # Dilatación libre: el campo lineal de temperatura no produce esfuerzos.
        for e in "xyz":
            m.apoyo(m.caras(**{e: "min"}), "normal")
        m.aplicar_temperatura(120.0, sin_esfuerzos=20.0)
        s = m.resolver().campo("vm").max() / (210e9 * 12e-6 * 100)
        filas += _filas(f"von Mises en dilatación libre, orden {orden}", s, 0, 1e-7)
        m.cerrar()
    return filas


for _titulo, _metodo in (
    ("malla ordenada junto a tetraedros", lambda m, a, b: m.estructurar(a, 3, 3, 2)),
    ("malla automática", lambda m, a, b: m.malla_automatica()),
    ("barrido con prismas", lambda m, a, b: (m.barrer(a, elementos="prismas"), m.barrer(b, elementos="prismas"))),
    ("tetraedros frontal y HXT", lambda m, a, b: (m.tetraedros(a, algoritmo="frontal"), m.tetraedros(b, algoritmo="hxt"))),
    ("cuadriláteros en una cara", lambda m, a, b: m.forma_caras(m.caras(a, x="max", interiores=True))),
    ("capas delgadas", lambda m, a, b: m.capas(m.caras(b, x="max") + m.caras(b, z="max"), 0.004, 4, 1.5)),
    ("tetraedros divididos en hexaedros", lambda m, a, b: m.dividir_en_hexaedros(a)),
    ("sólidos mallados por separado", lambda m, a, b: (m.barrer(b), m.mallar(b))),
):  # fmt: skip
    caso(f"Exacta: temperatura lineal y dilatación libre con {_titulo}")(lambda f=_metodo: _placa(f))


def _tubo(metodo, a=1.0, b=2.0, p=10e6, E=210e9, nu=0.3):
    """Lamé, deformación plana, en medio tubo: error relativo del desplazamiento y del esfuerzo en la pared interior."""
    m = ModeloSolido()
    c = m.cilindro((0, 0, 0), "z", b, 0.3, angulo=180)
    m.restar(c, m.cilindro((0, 0, -1), "z", a, 3))
    m.material("m", E, nu), m.mallado(0.15)
    metodo(m, c)
    m.apoyo(m.caras(y="min") + m.caras(z="min") + m.caras(z="max"), "normal")
    m.apoyo(m.puntos(x="min", y="min", z="min"), ux=-_radial(b, a, b, p, E, nu))
    dentro = m.caras(radio=a)
    m.presion(dentro, p)
    r = m.resolver()
    x, _ = r.valores(dentro, "u")
    u = np.einsum("ij,ij->i", r.u[r.nodos(dentro)][:, :2], x[:, :2]).mean() / a
    s = r.valores(dentro, "s1")[1].mean()
    m.cerrar()
    k = p * a**2 / (b**2 - a**2)
    return [
        *_rel("u radial interior", u, _radial(a, a, b, p, E, nu), 0.002),
        *_rel("s1 interior", s, k * (1 + b**2 / a**2), 0.02),
    ]


def _radial(r, a, b, p, E, nu):
    k = p * a**2 / (b**2 - a**2)
    return (1 + nu) / E * k * ((1 - 2 * nu) * r + b**2 / r)


for _titulo, _metodo in (
    ("barrido recto", lambda m, c: m.barrer(c, capas=2, desde=m.caras(z="min"))),
    ("barrido que gira 180°", lambda m, c: m.barrer(c, capas=20, desde=m.caras(cerca=((1.5, 0, 0.15), 0.01)))),
    ("capas junto a la presión", lambda m, c: m.capas(m.caras(radio=1.0), 0.01, 5, 1.4)),
    ("malla automática", lambda m, c: m.malla_automatica()),
    ("tetraedros divididos en hexaedros", lambda m, c: m.dividir_en_hexaedros(c)),
):
    caso(f"Lamé: medio tubo con {_titulo}")(lambda f=_metodo: _tubo(f))


@caso("Malla concentrada hacia una cara que se calienta de golpe")
def choque():
    k, rho, cp, T0, T1, t = 20.0, 7800.0, 500.0, 0.0, 100.0, 1.0
    m = ModeloSolido()
    c = m.caja((0, 0, 0), (0.1, 0.01, 0.01))
    m.material("m", conductividad=k, densidad=rho, calor_especifico=cp)
    m.estructurar(c, 24, 1, 1, progresion=(1.25, 1, 1))
    m.temperatura(m.caras(x="min"), T1)
    r = m.resolver_transitorio(t, 100, inicial=T0, metodo="crank-nicolson")
    x = 0.002
    exacta = T1 * math.erfc(x / (2 * math.sqrt(k / (rho * cp) * t)))
    T = r.en((x, 0.005, 0.005))
    m.cerrar()
    return _rel("T a 2 mm de la superficie", T, exacta, 0.01)
