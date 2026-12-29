"""Definición del modelo y solución del sistema K u = f."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import elements as el, perfiles
from .errores import ModelError, PrecisionError, MechanismError
from .informe import informar
from .seccion import girar

GDL = ("ux", "uy", "uz", "rx", "ry", "rz")
FUERZAS = ("fx", "fy", "fz", "mx", "my", "mz")
TIPOS = {
    # tipo: grados de libertad que no participan
    "space": (),
    "plane": ("uz", "rx", "ry"),
    "grid": ("ux", "uy", "rz"),
}
APOYOS = {
    "fixed": GDL,
    "pinned": ("ux", "uy", "uz"),
}


@dataclass
class Material:
    E: float
    G: float


@dataclass
class Seccion:
    A: float
    Iy: float = 0.0
    Iz: float = 0.0
    J: float = 0.0
    Asy: float | None = None
    Asz: float | None = None
    cy: float | None = None
    cz: float | None = None
    circular: bool = False
    giro: float = 0.0  # de los ejes principales respecto a los de la sección, de y hacia z
    contorno: list = field(default_factory=list)  # lazos (y, z) desde el centroide, en los ejes de la sección


@dataclass
class Elemento:
    kind: str
    i: int
    j: int
    material: Material
    section: Seccion
    R: np.ndarray
    L: float
    libres: tuple[int, ...] = ()
    q0: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q1: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def T(self):
        return np.kron(np.eye(4), self.R)

    def matrices(self):
        """Rigidez y cargas equivalentes locales, antes de liberar articulaciones."""
        m, s = self.material, self.section
        if self.kind == "truss":
            p = np.zeros(12)
            # Una barra no resiste flexión: la carga transversal va por estática a los nodos.
            p[0:3] = (2 * self.q0 + self.q1) * self.L / 6
            p[6:9] = (self.q0 + 2 * self.q1) * self.L / 6
            return el.rigidez_barra(m.E, s.A, self.L), p
        # Una viga articulada en los dos extremos gira libre sobre su eje.
        ambos = any(g < 6 for g in self.libres) and any(g >= 6 for g in self.libres)
        J = 0.0 if ambos else s.J
        k = el.rigidez_viga(m.E, m.G, s.A, s.Iy, s.Iz, J, self.L, s.Asy, s.Asz)
        p = el.cargas_viga(self.q0, self.q1, self.L, m.E, m.G, s.Iy, s.Iz, s.Asy, s.Asz)
        return k, p


def _positivo(name, valor):
    if not (isinstance(valor, (int, float, np.number)) and math.isfinite(valor) and valor > 0):
        raise ModelError(f"{name} must be a number greater than zero, and it is {valor!r}")
    return float(valor)


def _finito(name, valor):
    if not math.isfinite(valor):
        raise ModelError(f"{name} must be a finite number, and it is {valor!r}")
    return float(valor)


class FrameModel:
    """Structure of beams and truss members. Use any consistent system of units.

    kind: "space" (6 DOF per node), "plane" (frames and trusses in X-Y) or
    "grid" (structure in X-Y loaded along Z).
    """

    def __init__(self, kind="space"):
        if kind not in TIPOS:
            raise ModelError(f"kind must be one of {', '.join(TIPOS)}")
        self.kind = kind
        self.materials: dict[str, Material] = {}
        self.sections: dict[str, Seccion] = {}
        self.nodes: dict[int, np.ndarray] = {}
        self.elements: dict[int, Elemento] = {}
        self.fijos: dict[tuple[int, int], float] = {}
        self.resortes: dict[tuple[int, int], float] = {}
        self.axes: dict[int, np.ndarray] = {}
        self.cargas: dict[int, np.ndarray] = {}

    # ---- propiedades -----------------------------------------------------
    def material(self, name, E, nu=None, G=None):
        """Defines a material with E and also nu or G. With neither, nu = 0.3."""
        E = _positivo("E", E)
        if nu is not None and G is not None:
            raise ModelError("give nu or G, not both")
        if G is None:
            nu = 0.3 if nu is None else nu
            if not -1 < nu < 0.5:
                raise ModelError("nu must be between -1 and 0.5")
            G = E / (2 * (1 + nu))
        self._sin_uso(name, self.materials, "material")
        self.materials[name] = Material(E, _positivo("G", G))
        return name

    def section(self, name, A, Iy=0.0, Iz=0.0, J=0.0, Asy=None, Asz=None, cy=None, cz=None):
        """Defines a cross section by its properties.

        Iz bends in the local x-y plane; Iy in x-z. Asy and Asz are shear areas: without
        them there is no shear deformation. cy and cz are the distances to the extreme
        fiber, needed for the bending stress.
        """
        _positivo("A", A)
        for n, v in (("Iy", Iy), ("Iz", Iz), ("J", J)):
            if _finito(n, v) < 0:
                raise ModelError(f"{n} cannot be negative")
        for n, v in (("Asy", Asy), ("Asz", Asz), ("cy", cy), ("cz", cz)):
            if v is not None:
                _positivo(n, v)
        self._sin_uso(name, self.sections, "section")
        self.sections[name] = Seccion(A, Iy, Iz, J, Asy, Asz, cy, cz)
        return name

    def rectangular_section(self, name, b, h, shear=False):
        """Rectangle with depth h along the local y axis and width b along the local z axis."""
        b, h = _positivo("b", b), _positivo("h", h)
        A, (c, a) = b * h, sorted((b, h))
        J = a * c**3 * (1 / 3 - 0.21 * c / a * (1 - c**4 / (12 * a**4)))
        As = 5 / 6 * A if shear else None
        self.section(name, A, h * b**3 / 12, b * h**3 / 12, J, As, As, h / 2, b / 2)
        self.sections[name].contorno = [perfiles.rectangulo(h, b)]
        return name

    def circular_section(self, name, d, inner_d=0.0):
        """Solid circle or tube."""
        d = _positivo("d", d)
        if not 0 <= inner_d < d:
            raise ModelError("inner_d must be between 0 and d")
        A = math.pi * (d**2 - inner_d**2) / 4
        I = math.pi * (d**4 - inner_d**4) / 64
        self.section(name, A, I, I, 2 * I, cy=d / 2, cz=d / 2)
        self.sections[name].circular = True
        self.sections[name].contorno = perfiles.tubo(d, inner_d)
        return name

    def standard_section(self, designation, name=None, units="m", shear=False):
        """Commercial steel profile, for example "W12X26", "IPE200", "C8X11.5", "L4X4X1/4" or "HSS6X4X1/4".

        `units` is the length unit of the model: "m", "cm", "mm", "in" or "ft". The depth follows the local
        y axis and channels open toward +z. The list is in `myonx.perfiles.nombres()`. Without `name`, the
        section is called as the profile.
        """
        p, circular = perfiles.propiedades(designation, units)
        return self._perfil(name or str(designation), p, shear, circular)

    def i_section(self, name, h, b, tw, tf, r=0.0, shear=False):
        """I section: depth h, flange width b, web thickness tw, flange thickness tf and fillet radius r."""
        return self._perfil(name, perfiles.viga_i(h, b, tw, tf, r), shear)

    def channel_section(self, name, h, b, tw, tf, r=0.0, shear=False):
        """Channel of depth h, with the flanges, of width b, toward the local +z axis."""
        return self._perfil(name, perfiles.canal(h, b, tw, tf, r), shear)

    def angle_section(self, name, h, b, t, r=0.0, shear=False):
        """Angle with a leg h along the local +y axis and another b along +z.

        It bends about its principal axes, which are inclined with respect to the legs.
        """
        return self._perfil(name, perfiles.angulo(h, b, t, r), shear)

    def tee_section(self, name, h, b, tw, tf, r=0.0, shear=False):
        """T section with the flange toward the local +y axis."""
        return self._perfil(name, perfiles.te(h, b, tw, tf, r), shear)

    def box_section(self, name, h, b, t, r=0.0, shear=False):
        """Rectangular tube with wall thickness t; r is the outer radius of the corners."""
        return self._perfil(name, perfiles.cajon(h, b, t, r), shear)

    def outline_section(self, name, outline, holes=(), shear=False):
        """Section of any shape, from the points (y, z) of its outline and of its holes.

        The torsion constant and the shear areas come from a finite element solution of the section.
        """
        lazos = []
        for x in (outline, *holes):
            p = np.asarray(x, float)
            if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
                raise ModelError("each outline needs three or more points (y, z)")
            lazos.append(p)
        return self._perfil(name, lazos, shear)

    def _perfil(self, name, p, shear, circular=False):
        """Registra una sección con contorno; `p` son sus propiedades, o los lazos para calcularlas."""
        if isinstance(p, list):
            from .seccion import propiedades

            p = propiedades(p)
        ejes = np.vstack([girar(x, p.giro) for x in p.contorno])
        cy, cz = (float(v) for v in np.abs(ejes).max(0))
        self.section(name, p.A, p.Iy, p.Iz, p.J, *((p.Asy, p.Asz) if shear else (None, None)), cy, cz)
        s = self.sections[name]
        s.circular, s.giro, s.contorno = circular, p.giro, p.contorno
        return name

    def _sin_uso(self, name, tabla, field):
        if name in tabla and any(getattr(e, field) is tabla[name] for e in self.elements.values()):
            raise ModelError(f"{name!r} is already used by an element; choose another name")

    # ---- geometría -------------------------------------------------------
    def node(self, x, y=0.0, z=0.0):
        """Adds a node and returns its number (they start at 1)."""
        p = np.array([x, y, z], float)
        if not np.all(np.isfinite(p)):
            raise ModelError("the coordinates must be finite numbers")
        if self.kind != "space" and z != 0:
            raise ModelError(f"in a {self.kind} model every node has z = 0")
        n = len(self.nodes) + 1
        self.nodes[n] = p
        return n

    def truss(self, i, j, material, section):
        """Truss member: axial force only.

        A transverse distributed load goes to the nodes, without bending the member.
        """
        return self._elemento("truss", i, j, material, section, None, ())

    def beam(self, i, j, material, section, hinged=None, y_axis=None):
        """Beam or column. `hinged` releases bending at "i", "j" or "both".

        With "both" it does not transmit torsion either.
        """
        ends = {None: (), "i": (4, 5), "j": (10, 11), "both": (4, 5, 10, 11)}
        if hinged not in ends:
            raise ModelError('hinged must be "i", "j" or "both"')
        return self._elemento("beam", i, j, material, section, y_axis, ends[hinged])

    def _elemento(self, kind, i, j, material, section, y_axis, libres):
        self._nodo(i), self._nodo(j)
        if material not in self.materials:
            raise ModelError(f"material {material!r} does not exist")
        if section not in self.sections:
            raise ModelError(f"section {section!r} does not exist")
        try:
            R, L = el.ejes_locales(self.nodes[i], self.nodes[j], y_axis)
        except ValueError as e:
            raise ModelError(f"element {i}-{j}: {e}") from None
        # En un modelo plano, la flexión tiene que quedar en uno de los planos locales.
        if self.kind != "space" and abs(R[2] @ [0, 0, 1]) < 1 - 1e-9:
            raise ModelError(f"in a {self.kind} model, y_axis must lie in the X-Y plane")
        n = len(self.elements) + 1
        s = self.sections[section]
        if kind == "beam":
            self._sirve(section)
        if s.giro and kind == "beam":
            R = np.array([R[0], *girar(np.eye(2), -s.giro) @ R[1:]])
        # Un giro sin rigidez propia no se puede condensar.
        libres = tuple(g for g in libres if (s.Iy if g in (4, 10) else s.Iz) > 0)
        self.elements[n] = Elemento(
            kind, i, j, self.materials[material], s, R, L, libres
        )
        return n

    def change_section(self, section, *elements, y_axis=None):
        """Gives another section to elements that already exist, for example a standard profile to a converted beam.

        y_axis: direction of the depth of the new section, as in `beam`. Without it, the local axes of the
        element are kept; in the beams of `to_beams`, y is the direction in which the solid is stiffest.
        """
        if section not in self.sections:
            raise ModelError(f"section {section!r} does not exist")
        if not elements:
            raise ModelError("change_section needs one or more elements")
        s = self.sections[section]
        for n in elements:
            if n not in self.elements:
                raise ModelError(f"element {n!r} does not exist")
            e = self.elements[n]
            if e.kind == "beam":
                self._sirve(section)
            R, giro = e.R, (s.giro - e.section.giro) if e.kind == "beam" else 0.0
            if y_axis is not None:
                try:
                    R, giro = el.ejes_locales(self.nodes[e.i], self.nodes[e.j], y_axis)[0], s.giro if e.kind == "beam" else 0.0
                except ValueError as x:
                    raise ModelError(f"element {n}: {x}") from None
                if self.kind != "space" and abs(R[2] @ [0, 0, 1]) < 1 - 1e-9:
                    raise ModelError(f"in a {self.kind} model, y_axis must lie in the X-Y plane")
            if giro:
                R = np.array([R[0], *girar(np.eye(2), -giro) @ R[1:]])
            # Las cargas repartidas están en los ejes del elemento.
            e.q0, e.q1 = R @ e.R.T @ e.q0, R @ e.R.T @ e.q1
            e.section, e.R = s, R

    def _sirve(self, section):
        """Comprueba que una sección tenga lo que necesita una viga de este modelo."""
        s = self.sections[section]
        faltan = {"plane": ("Iz",), "grid": ("Iy", "J"), "space": ("Iy", "Iz", "J")}
        for prop in faltan[self.kind]:
            if getattr(s, prop) <= 0:
                raise ModelError(f"section {section!r} needs {prop} to be used in a beam")
        if s.giro and self.kind != "space":
            raise ModelError(f"section {section!r} has inclined principal axes and bends out of the plane: use a space model")

    def _nodo(self, n):
        if n not in self.nodes:
            raise ModelError(f"node {n!r} does not exist")
        return n

    # ---- apoyos y cargas ---------------------------------------------------
    def support(self, node, kind=None, angle=None, axes=None, **values):
        """Restrains a node.

        kind: "fixed", "pinned" or a list such as "ux uy". The `values` impose a
        displacement, for example uy=-0.01. Without kind, it restrains only the degrees
        of freedom with a value, or all of them if there is none. Several calls on a node
        add up. For an inclined support, `angle` rotates the axes of the node in degrees
        about Z; `axes` gives a 3x3 matrix whose rows are those axes. The imposed
        displacements and the spring supports of the node follow the same axes.
        """
        self._nodo(node)
        if kind is None:
            kind = " ".join(values) or "fixed"
        nombres = APOYOS.get(kind) or tuple(kind.replace(",", " ").split())
        for g in (*nombres, *values):
            if g not in GDL:
                raise ModelError(f"unknown degree of freedom: {g!r}")
        if angle is not None and axes is not None:
            raise ModelError("give angle or axes, not both")
        if angle is not None:
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            axes = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
        if axes is not None:
            R = np.asarray(axes, float)
            if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-8):
                raise ModelError("axes must have three perpendicular unit rows")
            if self.kind != "space" and not np.allclose(R[2], [0, 0, 1]):
                raise ModelError(f"in a {self.kind} model the axes can only rotate about Z")
            previo = any(n == node for n, _ in (*self.fijos, *self.resortes))
            if previo and not np.allclose(R, self.axes.get(node, np.eye(3))):
                raise ModelError(f"node {node} already has supports with other axes")
        nuevos = {}
        for g in dict.fromkeys((*nombres, *values)):
            v, clave = _finito(g, values.get(g, 0.0)), (node, GDL.index(g))
            if v and g in TIPOS[self.kind]:
                raise ModelError(f"a {self.kind} model does not accept {g}")
            if self.fijos.get(clave, v) != v:
                raise ModelError(f"node {node} already has {g} = {self.fijos[clave]:g}")
            nuevos[clave] = v
        self.fijos.update(nuevos)
        if axes is not None:
            self.axes[node] = R

    def spring_support(self, node, **rigideces):
        """Spring to ground, for example uy=5000."""
        self._nodo(node)
        for g, k in rigideces.items():
            if g not in GDL:
                raise ModelError(f"unknown degree of freedom: {g!r}")
            if g in TIPOS[self.kind]:
                raise ModelError(f"a {self.kind} model does not accept {g}")
            self.resortes[node, GDL.index(g)] = _positivo(g, k)

    def load(self, node, **forces):
        """Adds global forces (fx fy fz) and moments (mx my mz) to a node."""
        self._nodo(node)
        f = self.cargas.setdefault(node, np.zeros(6))
        for name, v in forces.items():
            if name not in FUERZAS:
                raise ModelError(f"unknown load: {name!r}")
            c = FUERZAS.index(name)
            if GDL[c] in TIPOS[self.kind]:
                raise ModelError(f"a {self.kind} model does not accept {name}")
            f[c] += _finito(name, v)

    def distributed_load(self, element, q, q_end=None, axes="global"):
        """Adds a load per unit length, (qx, qy, qz).

        With `q_end` it varies linearly from node i to node j.
        """
        if element not in self.elements:
            raise ModelError(f"element {element!r} does not exist")
        if axes not in ("global", "local"):
            raise ModelError('axes must be "global" or "local"')
        e = self.elements[element]
        q0 = np.asarray(q, float)
        q1 = q0 if q_end is None else np.asarray(q_end, float)
        if q0.shape != (3,) or q1.shape != (3,):
            raise ModelError("the distributed load needs three components")
        for v in (*q0, *q1):
            _finito("the distributed load", v)
        if axes == "local":
            q0, q1 = q0 @ e.R, q1 @ e.R
        for c in range(3):
            if GDL[c] in TIPOS[self.kind] and max(abs(q0[c]), abs(q1[c])) > 1e-12 * (
                np.abs(q0).max() + np.abs(q1).max()
            ):
                raise ModelError(f"a {self.kind} model does not accept a load in {'xyz'[c]}")
        e.q0 = e.q0 + e.R @ q0
        e.q1 = e.q1 + e.R @ q1

    # ---- solución ----------------------------------------------------------
    def solve(self):
        """Solves the model and returns its `FrameResults`."""
        from .resultados import FrameResults

        if not self.elements:
            raise ModelError("the model has no elements")
        n = 6 * len(self.nodes)
        filas, cols, vals = [], [], []
        ks, Ts = [], []
        f_nodal, f_equiv = np.zeros(n), np.zeros(n)
        for e in self.elements.values():
            k, p = el.condensar(*e.matrices(), e.libres)
            g = self._gdl(e)
            T = e.T
            filas.append(np.repeat(g, 12))
            cols.append(np.tile(g, 12))
            vals.append((T.T @ k @ T).ravel())
            ks.append(k)
            Ts.append(T)
            np.add.at(f_equiv, g, T.T @ p)
        for node, f in self.cargas.items():
            f_nodal[6 * node - 6 : 6 * node] += f
        K = sp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(filas), np.concatenate(cols))), (n, n)
        ).tocsr()

        # Los apoyos y resortes se expresan en los ejes propios de cada nodo.
        Q = sp.block_diag(
            [sp.csr_array(np.kron(np.eye(2), self.axes.get(i, np.eye(3)).T)) for i in self.nodes],
            format="csr",
        )
        rigidez = np.zeros(n)
        for (node, c), k in self.resortes.items():
            rigidez[6 * node - 6 + c] = k
        ks, Ts = np.array(ks), np.array(Ts)
        gs = np.array(cols).reshape(-1, 12, 12)[:, 0]
        Ls = np.array([e.L for e in self.elements.values()])

        def internas(u):
            """K u calculado con la deformación de cada elemento, sin el redondeo de K."""
            d = np.einsum("eij,ej->ei", Ts, (Q @ u)[gs])
            q = np.einsum("eij,ej->ei", ks, el.sin_movimiento_rigido(d, Ls))
            f = np.bincount(gs.ravel(), np.einsum("eji,ej->ei", Ts, q).ravel(), n)
            return Q.T @ f + rigidez * u

        Kn = (Q.T @ K @ Q + sp.diags(rigidez)).tocsr()
        fn = Q.T @ (f_nodal + f_equiv)

        u = np.zeros(n)
        fijo = np.zeros(n, bool)
        for (node, c), v in self.fijos.items():
            fijo[6 * node - 6 + c] = True
            u[6 * node - 6 + c] = v
        for name in TIPOS[self.kind]:
            fijo[GDL.index(name) :: 6] = True
        a = np.flatnonzero(~fijo)
        informar(f"Stiffness: {len(self.elements)} elements, {len(self.nodes)} nodes, {a.size} free degrees of "
                 "freedom")
        if a.size:
            Kg = self._giros_sin_rigidez(Kn, fn, fijo)

            def energia(v):
                """v K v calculado como en `internas`, exacto aunque v sea casi un movimiento rígido."""
                x = np.zeros(n)
                x[a] = v
                d = el.sin_movimiento_rigido(np.einsum("eij,ej->ei", Ts, (Q @ x)[gs]), Ls)
                return np.einsum("ei,eij,ej->", d, ks, d) + rigidez @ x**2 + x @ (Kg @ x)

            solve = self._factorizar((Kn + Kg)[a][:, a].tocsc(), a, energia)
            # Refinamiento iterativo: K solo guía; la precisión la da el residuo.
            for _ in range(10):
                du = solve((fn - internas(u) - Kg @ u)[a])
                u[a] += du
                if np.abs(du).max() <= 1e-10 * np.abs(u).max():
                    break
            informar(f"Direct solution (LU): last correction {np.abs(du).max() / max(np.abs(u).max(), 1e-300):.1e}")
            if not np.abs(du).max() <= 1e-6 * np.abs(u).max():
                raise PrecisionError(
                    "the solution does not converge. This usually happens when elements of very different "
                    "stiffness are connected"
                )

        reaction = internas(u) - fn
        reaction[~fijo] = 0.0
        # Los resortes también son apoyos: su fuerza sobre la estructura es -k u.
        reaction -= rigidez * u
        r = FrameResults(copy.deepcopy(self), Q @ u, Q @ reaction, f_nodal)
        self._comprobar(r)
        return r

    def _comprobar(self, r):
        """Rechaza la solución si el redondeo rompe el equilibrio global."""
        p = np.array(list(self.nodes.values()))
        size = np.ptp(p, axis=0).max()
        F = np.abs(r._f[:, :3]).sum() + np.abs(r._r[:, :3]).sum()
        F += sum((np.abs(e.q0) + np.abs(e.q1)).sum() * e.L / 2 for e in self.elements.values())
        M = np.abs(r._f[:, 3:]).sum() + np.abs(r._r[:, 3:]).sum()
        escala = F + M / size
        if escala == 0:
            return
        s = r.equilibrium(p.mean(axis=0))
        error = max(np.abs(s[:3]).max(), np.abs(s[3:]).max() / size) / escala
        if not error < 1e-6:
            raise PrecisionError(
                f"the solution does not satisfy equilibrium (relative error {error:.1e}). This usually happens "
                "when elements of very different stiffness are connected, or with thousands of very short "
                "elements in series"
            )

    @staticmethod
    def _gdl(e):
        return np.r_[6 * e.i - 6 : 6 * e.i, 6 * e.j - 6 : 6 * e.j]

    def _giros_sin_rigidez(self, K, f, fijo):
        """Resorte unitario en los giros de nudo que ningún elemento resiste.

        Pasa en nudos de armadura y donde todas las vigas llegan articuladas. Como
        ningún elemento usa ese giro, el resorte no cambia ningún otro resultado.
        """
        escala = K.diagonal().max()
        tol = 1e-9 * np.abs(f).max(initial=0)
        filas, cols, vals = [], [], []
        # Cada nudo se compara con su propia rigidez al giro, no con la del resto.
        for i in range(K.shape[0] // 6):
            g = 6 * i + 3 + np.flatnonzero(~fijo[6 * i + 3 : 6 * i + 6])
            if not g.size:
                continue
            w, V = np.linalg.eigh(K[g][:, g].toarray())
            N = V[:, w <= 1e-12 * w.max()]
            if not N.size:
                continue
            moment = N @ (N.T @ f[g])
            if np.abs(moment).max() > tol:
                c = GDL[int(g[np.abs(moment).argmax()]) % 6]
                raise MechanismError(
                    f"node {i + 1} receives a moment about {c}, but no element resists that rotation"
                )
            filas.append(np.repeat(g, g.size))
            cols.append(np.tile(g, g.size))
            vals.append((escala * N @ N.T).ravel())
        if not vals:
            return sp.csr_matrix(K.shape)
        return sp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(filas), np.concatenate(cols))), K.shape
        ).tocsr()

    def _factorizar(self, K, activos, energia):
        """Descarta mecanismos y devuelve la función que resuelve K x = b."""
        d = K.diagonal()
        if d.min() <= 1e-16 * d.max():
            self._mecanismo(int(activos[d.argmin()]))
        s = sp.diags(1 / np.sqrt(d))
        Ks = (s @ K @ s).tocsc()
        # Menor valor propio por iteración inversa: es nulo si hay un mecanismo.
        lu = splu((Ks + 1e-14 * sp.eye(len(d))).tocsc())
        v = np.random.default_rng(0).normal(size=len(d))
        for _ in range(30):
            v = lu.solve(v / np.linalg.norm(v))
        v /= np.linalg.norm(v)
        # Con miles de vigas en cadena ese valor es menor que el redondeo de K y no es un mecanismo:
        # por eso la energía se calcula elemento por elemento.
        if energia(s @ v) < 1e-18:
            self._mecanismo(int(activos[np.abs(s @ v).argmax()]))
        lu = splu(Ks)
        return lambda b: s @ lu.solve(s @ b)

    @staticmethod
    def _mecanismo(g):
        node, c = divmod(g, 6)
        raise MechanismError(
            f"the structure is unstable: node {node + 1} can move in {GDL[c]} with nothing to resist it. "
            "Check the supports and the hinges"
        )
