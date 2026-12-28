"""Casos de validación de sólidos 3D.

Las tolerancias de los casos con malla son el error de discretización admitido, y se
dan como fracción de la referencia.
"""

from __future__ import annotations

import math

import numpy as np

from .formas import FORMAS
from .geometria import ModeloSolido
from .malla import Bloque, Malla
from .solidos import MaterialSolido, Restricciones, resolver

CASOS = []


def caso(titulo):
    def registrar(f):
        CASOS.append((titulo, f))
        return f

    return registrar


def _filas(nombre, calculado, referencia, tol):
    c, r = np.atleast_1d(calculado), np.atleast_1d(referencia)
    return [
        (nombre if len(r) == 1 else f"{nombre}[{i + 1}]", float(a), float(b), tol)
        for i, (a, b) in enumerate(zip(c, r, strict=True))
    ]


def _rel(nombre, calculado, referencia, fraccion):
    return _filas(nombre, calculado, referencia, fraccion * abs(referencia))


@caso("Kattan 15.1: placa con cinco tetraedros lineales")
def kattan_15_1():
    x = [(a, b, c) for c in (0, 0.25) for b in (0, 0.5) for a in (0, 0.025)]
    con = np.array([(1, 2, 4, 6), (1, 4, 3, 7), (6, 5, 7, 1), (6, 7, 8, 4), (1, 6, 4, 7)]) - 1
    a = Restricciones(8)
    for d in np.eye(3):
        a.agregar([0, 1, 4, 5], d)
    f = np.zeros((8, 3))
    f[[2, 3, 6, 7], 1] = [3.125, 6.25, 6.25, 3.125]
    r = resolver(Malla(x, [Bloque("tet4", con)]), {1: MaterialSolido(210e6, 0.3)}, a, f)
    s = r.esfuerzos_elemento[0][:, 0]
    return [
        *_filas("u3", r.u[2], [-0.0004e-5, 0.6082e-5, 0.0090e-5], 5e-10),
        *_filas("u4", r.u[3], [-0.0127e-5, 0.6078e-5, 0.0056e-5], 5e-10),
        *_filas("R1", r.reacciones[0], [-31.3296, -5.3492, -9.3286], 5e-5),
        *_filas("R2", r.reacciones[1], [30.7045, -4.0258, -3.0777], 5e-5),
        *_filas("esfuerzo1", s[0], [1472.8, 3436.5, 1472.8, -20.5, 9.0, 0], 0.05),
        *_filas("esfuerzo2", s[1], [6.4, 2769.4, 710.2, -12.9, 13.4, -70.4], 0.05),
        *_filas("esfuerzo5", s[4], [9.6, 2794.1, 794.5, 0, 0, 220.4], 0.05),
    ]


def _tension(tipo):
    """Prueba de la parcela: una malla irregular debe dar el esfuerzo uniforme exacto."""
    E, nu, p = 210e9, 0.3, 3e6
    m = ModeloSolido()
    c = m.caja((0, 0, 0), (1.0, 0.6, 0.4))
    m.material("m", E, nu)
    m.mallado(0.35, orden=1 if tipo in ("tet4", "hex8", "pri6", "pir5") else 2)
    if tipo.startswith("pir"):  # hexaedros y tetraedros unidos por pirámides
        m.estructurar(m.partir(c, (0.5, 0, 0), "x")[0], 2, 3, 2)
    elif not tipo.startswith("tet"):
        m.estructurar(c, 3, 2, 2, hexaedros=tipo.startswith("hex"))
    malla = m.mallar()
    if tipo.startswith("pri"):
        malla = _en_prismas(m, c, tipo)
    if tipo not in [b.tipo for b in malla.bloques]:
        raise RuntimeError(f"la malla no tiene {tipo}")
    # Mueve los nodos interiores; los elementos cuadráticos siguen de lados rectos.
    x = malla.nodos.copy()
    lim = np.array([1.0, 0.6, 0.4])
    burbuja = np.prod(4 * x / lim * (1 - x / lim), axis=1)[:, None]
    y = x + burbuja * np.array([0.06, -0.05, 0.04]) * np.sin(7 * x[:, [1, 2, 0]] + 1)
    for b in malla.bloques:
        n = len(FORMAS[b.tipo].esquinas)
        for k, (i, j) in enumerate(FORMAS[b.tipo].aristas):
            y[b.con[:, n + k]] = (y[b.con[:, i]] + y[b.con[:, j]]) / 2
    malla.nodos = y
    a = Restricciones(len(x))
    borde = np.flatnonzero((np.abs(x) < 1e-9).any(1) | (np.abs(x - lim) < 1e-9).any(1))
    # Campo lineal de tensión uniaxial, impuesto en toda la frontera.
    exacto = y * np.array([1, -nu, -nu]) * p / E
    for k, d in enumerate(np.eye(3)):
        a.agregar(borde, d, exacto[borde, k])
    r = resolver(malla, {b.cuerpo: MaterialSolido(E, nu) for b in malla.bloques}, a, np.zeros_like(x))
    m.cerrar()
    s = np.concatenate([e.reshape(-1, 6) for e in r.esfuerzos_elemento])
    return [
        *_filas("error máximo de u", np.abs(r.u - exacto).max() / (p / E), 0, 1e-8),
        *_filas("sx mínimo y máximo", [s[:, 0].min() / p, s[:, 0].max() / p], [1, 1], 1e-6),
        *_filas("otros esfuerzos", np.abs(s[:, 1:]).max() / p, 0, 1e-6),
    ]


def _en_prismas(m, c, tipo):
    """Malla de prismas: parte en dos cada hexaedro de una malla ordenada."""
    m.mallado(orden=1)
    m.estructurar(c, 3, 2, 2)
    h = m.mallar()
    con = np.vstack([b.con for b in h.bloques])
    p = np.vstack([con[:, [0, 1, 2, 4, 5, 6]], con[:, [0, 2, 3, 4, 6, 7]]])
    if tipo == "pri6":
        return Malla(h.nodos, [Bloque("pri6", p)])
    pares = np.array([[p[:, i], p[:, j]] for i, j in FORMAS["pri15"].aristas]).transpose(2, 0, 1)
    unicos, inverso = np.unique(np.sort(pares.reshape(-1, 2), 1), axis=0, return_inverse=True)
    medios = inverso.reshape(len(p), -1) + len(h.nodos)
    return Malla(np.vstack([h.nodos, h.nodos[unicos].mean(1)]), [Bloque("pri15", np.hstack([p, medios]))])


for _t in ("tet4", "tet10", "hex8", "hex20", "pri6", "pri15", "pir5", "pir13"):
    CASOS.append((f"Exacta: esfuerzo uniforme en malla irregular de {_t}", lambda t=_t: _tension(t)))


@caso("Kattan 16.1 (enunciado): placa en tensión, un ladrillo")
def ladrillo():
    # El libro obtiene una matriz singular y descarta su propio resultado, así que la
    # referencia es la solución exacta con apoyos que permiten la contracción lateral.
    E, nu, w = 210e6, 0.3, 3000.0
    m = ModeloSolido()
    c = m.caja((0, 0, 0), (0.5, 0.25, 0.025))
    m.material("m", E, nu), m.mallado(orden=1), m.estructurar(c, 1, 1, 1)
    for e in "xyz":
        m.apoyo(m.caras(**{e: "min"}), "normal")
    m.traccion(m.caras(x="max"), (w, 0, 0))
    r = m.resolver()
    fin = m.puntos(x="max", y="max", z="max")
    u = r.u[r.nodos(fin)[0]]
    m.cerrar()
    return [
        *_filas("u", u, [w * 0.5 / E, -nu * w * 0.25 / E, -nu * w * 0.025 / E], 1e-12),
        *_rel("sx", r.campo("sx").max(), w, 1e-9),
    ]


@caso("Voladizo a flexión con hexaedros lineales y cuadráticos, y tetraedros")
def voladizo():
    E, L, h, P = 200e9, 1.0, 0.1, 1e3
    I = h**4 / 12
    # Con nu = 0 la solución de viga de Timoshenko es exacta salvo por el empotramiento.
    ref = P * L**3 / (3 * E * I) + P * L * 1.2 / (E / 2 * h * h)
    filas = []
    for nombre, orden, hexa, n in (("hex8", 1, True, 20), ("hex20", 2, True, 10), ("tet10", 2, False, 0)):
        m = ModeloSolido()
        c = m.caja((0, 0, 0), (L, h, h))
        m.material("m", E, 0.0), m.mallado(0.04, orden=orden)
        if hexa:
            m.estructurar(c, n, 2, 2)
        m.apoyo(m.caras(x="min")), m.fuerza(m.caras(x="max"), (0, 0, -P))
        r = m.resolver()
        flecha = r.valores(m.caras(x="max"), "uz")[1].mean()
        filas += _rel(f"flecha {nombre}", -flecha, ref, 0.005)
        filas += _rel(f"sx al centro {nombre}", r.en((L / 2, h / 2, h), "sx"), P * L / 2 * h / 2 / I, 0.03)
        m.cerrar()
    return filas


def _tubo(giro=0.0, nu=0.3, orden=2, formulacion="mejorada"):
    a, b, p, E = 0.1, 0.2, 50e6, 200e9
    m = ModeloSolido()
    c = m.cilindro((0, 0, 0), "z", b, 0.05, angulo=90)
    m.restar(c, m.cilindro((0, 0, -1), "z", a, 3))
    m.girar(c, punto=(0, 0, 0), eje="z", angulo=giro)
    m.material("m", E, nu)
    m.mallado(orden=orden)
    if giro == 0:
        m.estructurar(c, 10, 16, 1) if orden == 1 else m.estructurar(c, 6, 10, 1)
    else:
        m.mallado(0.018)
    t = math.radians(giro)
    planos = m.caras(normal=(math.cos(t), math.sin(t), 0)) + m.caras(normal=(-math.sin(t), math.cos(t), 0))
    m.apoyo(planos, "normal")
    m.apoyo(m.caras(z="min") + m.caras(z="max"), "normal")
    m.presion(m.caras(radio=a), p)
    r = m.resolver(formulacion)
    x, _ = r.valores(m.caras(radio=a), "u")
    u = np.einsum("ij,ij->i", r.u[r.nodos(m.caras(radio=a))][:, :2], x[:, :2]).mean() / a
    k = p * a**2 / (b**2 - a**2)
    exacto = (1 + nu) / E * k * ((1 - 2 * nu) * a + b**2 / a)
    s1 = r.valores(m.caras(radio=a), "s1")[1].mean()
    vm = r.valores(m.caras(radio=b), "vm")[1].mean()
    st = 2 * k
    sz = nu * st
    m.cerrar()
    return u, exacto, s1, k * (1 + b**2 / a**2), vm, math.sqrt((st**2 + sz**2 + (st - sz) ** 2) / 2)


@caso("Lamé: tubo de pared gruesa con presión interior (hexaedros)")
def lame():
    u, ue, s, se, vm, vme = _tubo()
    return [
        *_rel("u radial interior", u, ue, 0.002),
        *_rel("s1 interior", s, se, 0.02),
        *_rel("von Mises exterior", vm, vme, 0.01),
    ]


@caso("Lamé: tubo girado 25° con apoyos sin fricción inclinados (tetraedros)")
def lame_girado():
    u, ue, s, se, vm, vme = _tubo(giro=25)
    return [
        *_rel("u radial interior", u, ue, 0.002),
        *_rel("s1 interior", s, se, 0.03),
        *_rel("von Mises exterior", vm, vme, 0.01),
    ]


@caso("Lamé: tubo casi incompresible, nu = 0.4999 (hexaedros lineales)")
def lame_incompresible():
    filas = []
    for f in ("bbar", "mejorada"):
        u, ue, *_ = _tubo(nu=0.4999, orden=1, formulacion=f)
        filas += _rel(f"u radial interior {f}", u, ue, 0.01)
    return filas


@caso("NAFEMS LE10: placa gruesa elíptica con presión")
def nafems_le10():
    m = ModeloSolido()
    placa = m.cilindro_eliptico((0, 0, 0), 3.25, 2.75, 0.6)
    m.restar(placa, m.cilindro_eliptico((0, 0, -1), 2.0, 1.0, 3))
    m.intersecar(placa, m.caja((0, 0, -1), (5, 5, 3)))
    m.partir(placa, (0, 0, 0.3), "z")
    m.material("acero", 210e9, 0.3)
    m.mallado(0.25)
    m.refinar(m.puntos(x=2.0, y=0.0, z=0.6), 0.06, 0.8)
    m.apoyo(m.caras(x=0.0), "normal"), m.apoyo(m.caras(y=0.0), "normal")
    borde = m.caras() - m.caras(normal="x") - m.caras(normal="y") - m.caras(normal="z")
    exterior = borde - m.caras(dentro=((-0.1, -0.1, -0.1), (2.01, 1.01, 0.7)))
    m.apoyo(exterior, "ux uy")
    m.apoyo(m.aristas(z=0.3) & _aristas_de(m, exterior), "uz")
    m.presion(m.caras(z=0.6), 1e6)
    r = m.resolver()
    sy = r.en((2, 0, 0.6), "sy")
    m.cerrar()
    return _rel("sy en D", sy, -5.38e6, 0.02)


def _aristas_de(m, caras):
    from .geometria import Seleccion, gmsh

    return Seleccion(
        m, 1, lambda: {t for f in caras.ids for _, t in gmsh.model.getBoundary([(2, f)], False, False)}, "borde"
    )


@caso("Barra a torsión con momento en la cara")
def torsion():
    E, nu, R, L, T = 200e9, 0.3, 0.05, 0.4, 5e3
    m = ModeloSolido()
    m.cilindro((0, 0, 0), "x", R, L)
    m.material("m", E, nu), m.mallado(0.02, curvatura=20)
    m.apoyo(m.caras(x="min")), m.momento(m.caras(x="max"), (T, 0, 0))
    r = m.resolver()
    J, G = math.pi * R**4 / 2, E / (2 * (1 + nu))
    i = r.nodo_cercano((L, R, 0))
    x = r.malla.nodos[i]
    giro = (x[1] * r.u[i, 2] - x[2] * r.u[i, 1]) / (x[1] ** 2 + x[2] ** 2)
    M = np.cross(r.malla.nodos, r.reacciones).sum(0)
    m.cerrar()
    return [
        *_rel("giro", giro, T * L / (G * J), 0.005),
        *_rel("momento de reacción", M[0], -T, 1e-6),
        *_rel("cortante máximo", r.en((L / 2, R, 0), "vm") / math.sqrt(3), T * R / J, 0.02),
    ]


@caso("Barra de dos materiales con las caras unidas")
def dos_materiales():
    E1, E2, s = 200e9, 70e9, 10e6
    m = ModeloSolido()
    a, b = m.caja((0, 0, 0), (0.5, 0.1, 0.1)), m.caja((0.5, 0, 0), (0.3, 0.1, 0.1))
    m.unir_caras(a, b)
    m.material("acero", E1, 0.0), m.material("aluminio", E2, 0.0)
    m.asignar("acero", a), m.asignar("aluminio", b)
    m.mallado(0.05)
    m.apoyo(m.caras(x="min")), m.fuerza(m.caras(x="max"), (s * 0.01, 0, 0))
    r = m.resolver()
    u = r.valores(m.caras(x="max"), "ux")[1]
    sa, sb = r.valores(a, "sx")[1], r.valores(b, "sx")[1]
    m.cerrar()
    return [
        *_rel("u extremo", u.mean(), s * (0.5 / E1 + 0.3 / E2), 1e-6),
        *_filas("sx", [sa.min() / s, sa.max() / s, sb.min() / s, sb.max() / s], [1] * 4, 1e-6),
    ]


@caso("Columna colgada con peso propio")
def peso_propio():
    E, rho, g, L = 200e9, 7850.0, 9.81, 10.0
    m = ModeloSolido()
    m.caja((0, 0, 0), (1, 1, L))
    m.material("m", E, 0.0, densidad=rho), m.mallado(1.0)
    m.apoyo(m.caras(z="max")), m.gravedad((0, 0, -g))
    r = m.resolver()
    u, s, R = r.valores(m.caras(z="min"), "uz")[1].mean(), r.valores(m.caras(z="max"), "sz")[1].mean(), r.reaccion(m.caras(z="max"))
    m.cerrar()
    return [
        *_rel("alargamiento", -u, rho * g * L**2 / (2 * E), 1e-6),
        *_rel("sz arriba", s, rho * g * L, 1e-3),
        *_rel("reacción", R[2], rho * g * L, 1e-9),
    ]


@caso("Presión de agua sobre un muro (carga variable)")
def presion_agua():
    H, b, g = 3.0, 1.0, 9810.0
    m = ModeloSolido()
    m.caja((0, 0, 0), (0.5, b, 4.0))
    m.material("m", 25e9, 0.2), m.mallado(0.25)
    m.partir(m.cuerpos[0], (0, 0, H), "z")
    m.apoyo(m.caras(z="min"))
    m.presion(m.caras(x="min", dentro=((-1, -1, -1), (1, 2, H))), lambda x, y, z: g * (H - z))
    r = m.resolver()
    f, M = r.fuerzas.sum(0), np.cross(r.malla.nodos, r.fuerzas).sum(0)
    m.cerrar()
    return [
        *_rel("empuje", f[0], g * H**2 / 2 * b, 1e-9),
        *_rel("momento en la base", M[1], g * H**3 / 6 * b, 1e-9),
    ]
