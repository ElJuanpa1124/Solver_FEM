"""Resultados del análisis."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import elements as el
from .seccion import girar


class FrameResults:
    """Displacements, reactions and internal forces of a solved model."""

    def __init__(self, model, u, reactions, f_nodal):
        self.model = model
        self._u = u.reshape(-1, 6)
        self._r = reactions.reshape(-1, 6)
        self._f = f_nodal.reshape(-1, 6)
        self._locales = {}
        for n, e in model.elements.items():
            k, p = e.matrices()
            d = e.T @ u[model._gdl(e)]
            f = k @ el.recuperar(k, p, e.libres, el.sin_movimiento_rigido(d, e.L)) - p
            self._locales[n] = (el.recuperar(k, p, e.libres, d), f)

    def displacement(self, node):
        """Global [ux uy uz rx ry rz]."""
        return self._u[self.model._nodo(node) - 1].copy()

    def reaction(self, node):
        """Global [fx fy fz mx my mz] that the support exerts on the structure."""
        return self._r[self.model._nodo(node) - 1].copy()

    def forces(self, element):
        """Forces at ends i and j, in local axes, acting on the element (12)."""
        return self._locales[element][1].copy()

    def axial(self, element):
        """Mean axial force; positive in tension."""
        f = self.forces(element)
        return float((f[6] - f[0]) / 2)

    def stress(self, element, points=101):
        """Truss: the N/A of largest magnitude, with sign. Beam: (minimum, maximum) from axial force and bending."""
        e = self.model.elements[element]
        s = e.section
        if e.kind == "truss":
            N = self.diagram(element, points)["N"]
            return float(N[np.abs(N).argmax()]) / s.A
        d = self.diagram(element, points)
        flexion = np.zeros(points)
        if s.circular:
            flexion = np.hypot(d["My"], d["Mz"]) * s.cy / s.Iz
            return float((d["N"] / s.A - flexion).min()), float((d["N"] / s.A + flexion).max())
        if s.contorno:
            # El esfuerzo es lineal en la sección: sus extremos están en vértices del contorno.
            y, z = girar(np.vstack(s.contorno), s.giro).T
            v = d["N"][:, None] / s.A - d["Mz"][:, None] * y / s.Iz - d["My"][:, None] * z / s.Iy
            return float(v.min()), float(v.max())
        for M, I, c, name in ((d["Mz"], s.Iz, s.cy, "cy"), (d["My"], s.Iy, s.cz, "cz")):
            if np.abs(M).max() > 1e-9 * (1 + np.abs(d["N"]).max()):
                if c is None:
                    raise ValueError(f"the section does not define {name}, the distance to the extreme fiber")
                flexion += np.abs(M) * c / I
        return float((d["N"] / s.A - flexion).min()), float((d["N"] / s.A + flexion).max())

    def diagram(self, element, points=21):
        """Internal forces and deformed shape along the element.

        N is positive in tension. Mz and My are positive when the beam bends toward the local +y
        and +z. Vy and Vz are their derivatives. u, v, w are the displacements in local axes.
        """
        e = self.model.elements[element]
        m, s, L = e.material, e.section, e.L
        d, f = self._locales[element]
        x = np.linspace(0, L, points)
        dq = (e.q1 - e.q0) / L
        N = -f[0] - e.q0[0] * x - dq[0] * x**2 / 2
        r = {"x": x, "N": N}
        r["u"] = d[0] + (-f[0] * x - e.q0[0] * x**2 / 2 - dq[0] * x**3 / 6) / (m.E * s.A)
        planos = (
            ("y", "z", "v", el.PLANO_XY, 1, s.Iz, s.Asy),
            ("z", "y", "w", el.PLANO_XZ, 2, s.Iy, s.Asz),
        )
        for axis, giro, name, (g, sg), c, I, As in planos:
            V0, M0 = f[g[0]], -sg[1] * f[g[1]]
            q0, q1 = e.q0[c], dq[c]
            if e.kind == "truss":
                r["V" + axis] = np.zeros(points)
                r["M" + giro] = np.zeros(points)
                r[name] = d[g[0]] + (d[g[2]] - d[g[0]]) * x / L
                continue
            r["V" + axis] = V0 + q0 * x + q1 * x**2 / 2
            r["M" + giro] = M0 + V0 * x + q0 * x**2 / 2 + q1 * x**3 / 6
            v = d[g[0]] + sg[1] * d[g[1]] * x
            if I > 0:
                v = v + (
                    M0 * x**2 / 2 + V0 * x**3 / 6 + q0 * x**4 / 24 + q1 * x**5 / 120
                ) / (m.E * I)
            if As is not None:
                v = v - (V0 * x + q0 * x**2 / 2 + q1 * x**3 / 6) / (m.G * As)
            r[name] = v
        r["T"] = np.full(points, -f[3])
        return r

    def equilibrium(self, center=(0.0, 0.0, 0.0)):
        """Sum of loads and reactions [F, M about `center`]. It must be almost zero."""
        total = np.zeros(6)
        center = np.asarray(center, float)

        def sumar(p, F, M=0.0):
            total[:3] += F
            total[3:] += np.cross(p - center, F) + M

        for n, p in self.model.nodes.items():
            sumar(p, self._f[n - 1, :3] + self._r[n - 1, :3], self._f[n - 1, 3:] + self._r[n - 1, 3:])
        for e in self.model.elements.values():
            q0, q1 = e.q0 @ e.R, e.q1 @ e.R
            a, b = self.model.nodes[e.i], self.model.nodes[e.j]
            # Una carga lineal equivale a dos triángulos, con resultante en los tercios.
            sumar(a + (b - a) / 3, q0 * e.L / 2)
            sumar(a + (b - a) * 2 / 3, q1 * e.L / 2)
        return total

    def summary(self):
        """Text tables with the main results."""

        def tabla(titulo, columnas, filas):
            lineas = [titulo, "  " + "no.".rjust(5) + "".join(c.rjust(13) for c in columnas)]
            for n, v in filas:
                lineas.append(f"  {n:5d}" + "".join(f"{x + 0.0:13.5g}" for x in v))
            return "\n".join(lineas)

        def limpiar(a):
            escala = np.abs(a).max(initial=0)
            return np.where(np.abs(a) < 1e-10 * escala, 0.0, a)

        m = self.model
        u = np.hstack([limpiar(self._u[:, :3]), limpiar(self._u[:, 3:])])
        r = np.hstack([limpiar(self._r[:, :3]), limpiar(self._r[:, 3:])])
        axiales = limpiar(np.array([[self.axial(n)] for n in m.elements]))
        apoyados = sorted({n for n, _ in (*m.fijos, *m.resortes)})
        return "\n\n".join(
            [
                tabla("Displacements", ("ux", "uy", "uz", "rx", "ry", "rz"), zip(m.nodes, u)),
                tabla(
                    "Reactions",
                    ("fx", "fy", "fz", "mx", "my", "mz"),
                    ((n, r[n - 1]) for n in apoyados),
                ),
                tabla("Axial force (+ tension)", ("N",), zip(m.elements, axiales)),
            ]
        )

    def save_csv(self, folder):
        """Writes displacements.csv, reactions.csv and forces.csv in `folder`."""
        c = Path(folder)
        c.mkdir(parents=True, exist_ok=True)
        ends = [f"{n}_{e}" for e in "ij" for n in ("fx", "fy", "fz", "mx", "my", "mz")]
        tablas = {
            "displacements": (["node", "ux", "uy", "uz", "rx", "ry", "rz"], zip(self.model.nodes, self._u)),
            "reactions": (["node", "fx", "fy", "fz", "mx", "my", "mz"], zip(self.model.nodes, self._r)),
            "forces": (["element", *ends], ((n, f) for n, (_, f) in self._locales.items())),
        }
        for name, (cabecera, filas) in tablas.items():
            with open(c / f"{name}.csv", "w", newline="", encoding="utf-8") as a:
                w = csv.writer(a)
                w.writerow(cabecera)
                w.writerows([n, *map(float, v)] for n, v in filas)
