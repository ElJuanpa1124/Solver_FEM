"""Casos de validación de sólidos 3D.

Las tolerancias de los casos con malla son el error de discretización admitido, y se
dan como fracción de la referencia.
"""

from __future__ import annotations

import math

import numpy as np

from .formas import FORMAS
from .geometria import SolidModel
from .mesh import Bloque, Malla
from .solidos import MaterialSolido, Restricciones, solve

CASOS = []


def caso(titulo):
    def registrar(f):
        CASOS.append((titulo, f))
        return f

    return registrar


def _filas(name, calculado, referencia, tol):
    c, r = np.atleast_1d(calculado), np.atleast_1d(referencia)
    return [
        (name if len(r) == 1 else f"{name}[{i + 1}]", float(a), float(b), tol)
        for i, (a, b) in enumerate(zip(c, r, strict=True))
    ]


def _rel(name, calculado, referencia, fraccion):
    return _filas(name, calculado, referencia, fraccion * abs(referencia))


@caso("Kattan 15.1: plate with five linear tetrahedra")
def kattan_15_1():
    x = [(a, b, c) for c in (0, 0.25) for b in (0, 0.5) for a in (0, 0.025)]
    con = np.array([(1, 2, 4, 6), (1, 4, 3, 7), (6, 5, 7, 1), (6, 7, 8, 4), (1, 6, 4, 7)]) - 1
    a = Restricciones(8)
    for d in np.eye(3):
        a.agregar([0, 1, 4, 5], d)
    f = np.zeros((8, 3))
    f[[2, 3, 6, 7], 1] = [3.125, 6.25, 6.25, 3.125]
    r = solve(Malla(x, [Bloque("tet4", con)]), {1: MaterialSolido(210e6, 0.3)}, a, f)
    s = r.esfuerzos_elemento[0][:, 0]
    return [
        *_filas("u3", r.u[2], [-0.0004e-5, 0.6082e-5, 0.0090e-5], 5e-10),
        *_filas("u4", r.u[3], [-0.0127e-5, 0.6078e-5, 0.0056e-5], 5e-10),
        *_filas("R1", r.reactions[0], [-31.3296, -5.3492, -9.3286], 5e-5),
        *_filas("R2", r.reactions[1], [30.7045, -4.0258, -3.0777], 5e-5),
        *_filas("esfuerzo1", s[0], [1472.8, 3436.5, 1472.8, -20.5, 9.0, 0], 0.05),
        *_filas("esfuerzo2", s[1], [6.4, 2769.4, 710.2, -12.9, 13.4, -70.4], 0.05),
        *_filas("esfuerzo5", s[4], [9.6, 2794.1, 794.5, 0, 0, 220.4], 0.05),
    ]


def _tension(kind):
    """Prueba de la parcela: una malla irregular debe dar el esfuerzo uniforme exacto."""
    E, nu, p = 210e9, 0.3, 3e6
    m = SolidModel()
    c = m.box((0, 0, 0), (1.0, 0.6, 0.4))
    m.material("m", E, nu)
    m.mesh_settings(0.35, order=1 if kind in ("tet4", "hex8", "pri6", "pir5") else 2)
    if kind.startswith("pir"):  # hexaedros y tetraedros unidos por pirámides
        m.mapped_mesh(m.split(c, (0.5, 0, 0), "x")[0], 2, 3, 2)
    elif not kind.startswith("tet"):
        m.mapped_mesh(c, 3, 2, 2, hexahedra=kind.startswith("hex"))
    mesh = m.generate_mesh()
    if kind.startswith("pri"):
        mesh = _en_prismas(m, c, kind)
    if kind not in [b.kind for b in mesh.bloques]:
        raise RuntimeError(f"the mesh has no {kind}")
    # Mueve los nodos interiores; los elementos cuadráticos siguen de lados rectos.
    x = mesh.nodes.copy()
    lim = np.array([1.0, 0.6, 0.4])
    burbuja = np.prod(4 * x / lim * (1 - x / lim), axis=1)[:, None]
    y = x + burbuja * np.array([0.06, -0.05, 0.04]) * np.sin(7 * x[:, [1, 2, 0]] + 1)
    for b in mesh.bloques:
        n = len(FORMAS[b.kind].esquinas)
        for k, (i, j) in enumerate(FORMAS[b.kind].edges):
            y[b.con[:, n + k]] = (y[b.con[:, i]] + y[b.con[:, j]]) / 2
    mesh.nodes = y
    a = Restricciones(len(x))
    borde = np.flatnonzero((np.abs(x) < 1e-9).any(1) | (np.abs(x - lim) < 1e-9).any(1))
    # Campo lineal de tensión uniaxial, impuesto en toda la frontera.
    exacto = y * np.array([1, -nu, -nu]) * p / E
    for k, d in enumerate(np.eye(3)):
        a.agregar(borde, d, exacto[borde, k])
    r = solve(mesh, {b.body: MaterialSolido(E, nu) for b in mesh.bloques}, a, np.zeros_like(x))
    m.close()
    s = np.concatenate([e.reshape(-1, 6) for e in r.esfuerzos_elemento])
    return [
        *_filas("maximum error of u", np.abs(r.u - exacto).max() / (p / E), 0, 1e-8),
        *_filas("minimum and maximum sx", [s[:, 0].min() / p, s[:, 0].max() / p], [1, 1], 1e-6),
        *_filas("other stresses", np.abs(s[:, 1:]).max() / p, 0, 1e-6),
    ]


def _en_prismas(m, c, kind):
    """Malla de prismas: parte en dos cada hexaedro de una malla ordenada."""
    m.mesh_settings(order=1)
    m.mapped_mesh(c, 3, 2, 2)
    h = m.generate_mesh()
    con = np.vstack([b.con for b in h.bloques])
    p = np.vstack([con[:, [0, 1, 2, 4, 5, 6]], con[:, [0, 2, 3, 4, 6, 7]]])
    if kind == "pri6":
        return Malla(h.nodes, [Bloque("pri6", p)])
    pares = np.array([[p[:, i], p[:, j]] for i, j in FORMAS["pri15"].edges]).transpose(2, 0, 1)
    unicos, inverso = np.unique(np.sort(pares.reshape(-1, 2), 1), axis=0, return_inverse=True)
    medios = inverso.reshape(len(p), -1) + len(h.nodes)
    return Malla(np.vstack([h.nodes, h.nodes[unicos].mean(1)]), [Bloque("pri15", np.hstack([p, medios]))])


for _t in ("tet4", "tet10", "hex8", "hex20", "pri6", "pri15", "pir5", "pir13"):
    CASOS.append((f"Exact: uniform stress in an irregular mesh of {_t}", lambda t=_t: _tension(t)))


@caso("Kattan 16.1 (problem statement): plate in tension, one brick")
def ladrillo():
    # El libro obtiene una matriz singular y descarta su propio resultado, así que la
    # referencia es la solución exacta con apoyos que permiten la contracción lateral.
    E, nu, w = 210e6, 0.3, 3000.0
    m = SolidModel()
    c = m.box((0, 0, 0), (0.5, 0.25, 0.025))
    m.material("m", E, nu), m.mesh_settings(order=1), m.mapped_mesh(c, 1, 1, 1)
    for e in "xyz":
        m.support(m.faces(**{e: "min"}), "normal")
    m.traction(m.faces(x="max"), (w, 0, 0))
    r = m.solve()
    fin = m.points(x="max", y="max", z="max")
    u = r.u[r.nodes(fin)[0]]
    m.close()
    return [
        *_filas("u", u, [w * 0.5 / E, -nu * w * 0.25 / E, -nu * w * 0.025 / E], 1e-12),
        *_rel("sx", r.field("sx").max(), w, 1e-9),
    ]


@caso("Cantilever in bending with linear and quadratic hexahedra, and tetrahedra")
def voladizo():
    E, L, h, P = 200e9, 1.0, 0.1, 1e3
    I = h**4 / 12
    # Con nu = 0 la solución de viga de Timoshenko es exacta salvo por el empotramiento.
    ref = P * L**3 / (3 * E * I) + P * L * 1.2 / (E / 2 * h * h)
    filas = []
    for name, order, hexa, n in (("hex8", 1, True, 20), ("hex20", 2, True, 10), ("tet10", 2, False, 0)):
        m = SolidModel()
        c = m.box((0, 0, 0), (L, h, h))
        m.material("m", E, 0.0), m.mesh_settings(0.04, order=order)
        if hexa:
            m.mapped_mesh(c, n, 2, 2)
        m.support(m.faces(x="min")), m.force(m.faces(x="max"), (0, 0, -P))
        r = m.solve()
        flecha = r.values(m.faces(x="max"), "uz")[1].mean()
        filas += _rel(f"deflection {name}", -flecha, ref, 0.005)
        filas += _rel(f"sx at the center {name}", r.at((L / 2, h / 2, h), "sx"), P * L / 2 * h / 2 / I, 0.03)
        m.close()
    return filas


def _tubo(giro=0.0, nu=0.3, order=2, formulation="enhanced"):
    a, b, p, E = 0.1, 0.2, 50e6, 200e9
    m = SolidModel()
    c = m.cylinder((0, 0, 0), "z", b, 0.05, angle=90)
    m.subtract(c, m.cylinder((0, 0, -1), "z", a, 3))
    m.rotate(c, point=(0, 0, 0), axis="z", angle=giro)
    m.material("m", E, nu)
    m.mesh_settings(order=order)
    if giro == 0:
        m.mapped_mesh(c, 10, 16, 1) if order == 1 else m.mapped_mesh(c, 6, 10, 1)
    else:
        m.mesh_settings(0.018)
    t = math.radians(giro)
    planos = m.faces(normal=(math.cos(t), math.sin(t), 0)) + m.faces(normal=(-math.sin(t), math.cos(t), 0))
    m.support(planos, "normal")
    m.support(m.faces(z="min") + m.faces(z="max"), "normal")
    m.pressure(m.faces(radius=a), p)
    r = m.solve(formulation)
    x, _ = r.values(m.faces(radius=a), "u")
    u = np.einsum("ij,ij->i", r.u[r.nodes(m.faces(radius=a))][:, :2], x[:, :2]).mean() / a
    k = p * a**2 / (b**2 - a**2)
    exacto = (1 + nu) / E * k * ((1 - 2 * nu) * a + b**2 / a)
    s1 = r.values(m.faces(radius=a), "s1")[1].mean()
    vm = r.values(m.faces(radius=b), "vm")[1].mean()
    st = 2 * k
    sz = nu * st
    m.close()
    return u, exacto, s1, k * (1 + b**2 / a**2), vm, math.sqrt((st**2 + sz**2 + (st - sz) ** 2) / 2)


@caso("Lamé: thick-walled tube with internal pressure (hexahedra)")
def lame():
    u, ue, s, se, vm, vme = _tubo()
    return [
        *_rel("radial u, inner", u, ue, 0.002),
        *_rel("s1 inner", s, se, 0.02),
        *_rel("von Mises outer", vm, vme, 0.01),
    ]


@caso("Lamé: tube rotated 25° with inclined frictionless supports (tetrahedra)")
def lame_girado():
    u, ue, s, se, vm, vme = _tubo(giro=25)
    return [
        *_rel("radial u, inner", u, ue, 0.002),
        *_rel("s1 inner", s, se, 0.03),
        *_rel("von Mises outer", vm, vme, 0.01),
    ]


@caso("Lamé: nearly incompressible tube, nu = 0.4999 (linear hexahedra)")
def lame_incompresible():
    filas = []
    for f in ("bbar", "enhanced"):
        u, ue, *_ = _tubo(nu=0.4999, order=1, formulation=f)
        filas += _rel(f"radial u, inner {f}", u, ue, 0.01)
    return filas


@caso("NAFEMS LE10: elliptic thick plate under pressure")
def nafems_le10():
    m = SolidModel()
    placa = m.elliptic_cylinder((0, 0, 0), 3.25, 2.75, 0.6)
    m.subtract(placa, m.elliptic_cylinder((0, 0, -1), 2.0, 1.0, 3))
    m.intersect(placa, m.box((0, 0, -1), (5, 5, 3)))
    m.split(placa, (0, 0, 0.3), "z")
    m.material("acero", 210e9, 0.3)
    m.mesh_settings(0.25)
    m.refine(m.points(x=2.0, y=0.0, z=0.6), 0.06, 0.8)
    m.support(m.faces(x=0.0), "normal"), m.support(m.faces(y=0.0), "normal")
    borde = m.faces() - m.faces(normal="x") - m.faces(normal="y") - m.faces(normal="z")
    exterior = borde - m.faces(inside=((-0.1, -0.1, -0.1), (2.01, 1.01, 0.7)))
    m.support(exterior, "ux uy")
    m.support(m.edges(z=0.3) & _aristas_de(m, exterior), "uz")
    m.pressure(m.faces(z=0.6), 1e6)
    r = m.solve()
    sy = r.at((2, 0, 0.6), "sy")
    m.close()
    return _rel("sy en D", sy, -5.38e6, 0.02)


def _aristas_de(m, faces):
    from .geometria import Selection, gmsh

    return Selection(
        m, 1, lambda: {t for f in faces.ids for _, t in gmsh.model.getBoundary([(2, f)], False, False)}, "borde"
    )


@caso("Bar in torsion with a moment on its face")
def torsion():
    E, nu, R, L, T = 200e9, 0.3, 0.05, 0.4, 5e3
    m = SolidModel()
    m.cylinder((0, 0, 0), "x", R, L)
    m.material("m", E, nu), m.mesh_settings(0.02, curvature=20)
    m.support(m.faces(x="min")), m.moment(m.faces(x="max"), (T, 0, 0))
    r = m.solve()
    J, G = math.pi * R**4 / 2, E / (2 * (1 + nu))
    i = r.nearest_node((L, R, 0))
    x = r.mesh.nodes[i]
    giro = (x[1] * r.u[i, 2] - x[2] * r.u[i, 1]) / (x[1] ** 2 + x[2] ** 2)
    M = np.cross(r.mesh.nodes, r.reactions).sum(0)
    m.close()
    return [
        *_rel("giro", giro, T * L / (G * J), 0.005),
        *_rel("reaction moment", M[0], -T, 1e-6),
        *_rel("maximum shear", r.at((L / 2, R, 0), "vm") / math.sqrt(3), T * R / J, 0.02),
    ]


@caso("Two-material bar with bonded faces")
def dos_materiales():
    E1, E2, s = 200e9, 70e9, 10e6
    m = SolidModel()
    a, b = m.box((0, 0, 0), (0.5, 0.1, 0.1)), m.box((0.5, 0, 0), (0.3, 0.1, 0.1))
    m.bond(a, b)
    m.material("acero", E1, 0.0), m.material("aluminio", E2, 0.0)
    m.assign("acero", a), m.assign("aluminio", b)
    m.mesh_settings(0.05)
    m.support(m.faces(x="min")), m.force(m.faces(x="max"), (s * 0.01, 0, 0))
    r = m.solve()
    u = r.values(m.faces(x="max"), "ux")[1]
    sa, sb = r.values(a, "sx")[1], r.values(b, "sx")[1]
    m.close()
    return [
        *_rel("u at the end", u.mean(), s * (0.5 / E1 + 0.3 / E2), 1e-6),
        *_filas("sx", [sa.min() / s, sa.max() / s, sb.min() / s, sb.max() / s], [1] * 4, 1e-6),
    ]


@caso("Hanging column under self-weight")
def peso_propio():
    E, rho, g, L = 200e9, 7850.0, 9.81, 10.0
    m = SolidModel()
    m.box((0, 0, 0), (1, 1, L))
    m.material("m", E, 0.0, density=rho), m.mesh_settings(1.0)
    m.support(m.faces(z="max")), m.gravity((0, 0, -g))
    r = m.solve()
    u, s, R = r.values(m.faces(z="min"), "uz")[1].mean(), r.values(m.faces(z="max"), "sz")[1].mean(), r.reaction(m.faces(z="max"))
    m.close()
    return [
        *_rel("alargamiento", -u, rho * g * L**2 / (2 * E), 1e-6),
        *_rel("sz at the top", s, rho * g * L, 1e-3),
        *_rel("reaction", R[2], rho * g * L, 1e-9),
    ]


@caso("Water pressure on a wall (variable load)")
def presion_agua():
    H, b, g = 3.0, 1.0, 9810.0
    m = SolidModel()
    m.box((0, 0, 0), (0.5, b, 4.0))
    m.material("m", 25e9, 0.2), m.mesh_settings(0.25)
    m.split(m.bodies[0], (0, 0, H), "z")
    m.support(m.faces(z="min"))
    m.pressure(m.faces(x="min", inside=((-1, -1, -1), (1, 2, H))), lambda x, y, z: g * (H - z))
    r = m.solve()
    f, M = r.forces.sum(0), np.cross(r.mesh.nodes, r.forces).sum(0)
    m.close()
    return [
        *_rel("empuje", f[0], g * H**2 / 2 * b, 1e-9),
        *_rel("base moment", M[1], g * H**3 / 6 * b, 1e-9),
    ]
