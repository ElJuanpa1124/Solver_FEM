"""Resultados del análisis."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import elementos as el


class Resultados:
    """Desplazamientos, reacciones y fuerzas internas de un modelo resuelto."""

    def __init__(self, modelo, u, reacciones, f_nodal):
        self.modelo = modelo
        self._u = u.reshape(-1, 6)
        self._r = reacciones.reshape(-1, 6)
        self._f = f_nodal.reshape(-1, 6)
        self._locales = {}
        for n, e in modelo.elementos.items():
            k, p = e.matrices()
            d = e.T @ u[modelo._gdl(e)]
            f = k @ el.recuperar(k, p, e.libres, el.sin_movimiento_rigido(d, e.L)) - p
            self._locales[n] = (el.recuperar(k, p, e.libres, d), f)

    def desplazamiento(self, nodo):
        """[ux uy uz rx ry rz] globales."""
        return self._u[self.modelo._nodo(nodo) - 1].copy()

    def reaccion(self, nodo):
        """[fx fy fz mx my mz] globales que el apoyo ejerce sobre la estructura."""
        return self._r[self.modelo._nodo(nodo) - 1].copy()

    def fuerzas(self, elemento):
        """Fuerzas en los extremos i y j, en ejes locales, que actúan sobre el elemento (12)."""
        return self._locales[elemento][1].copy()

    def axial(self, elemento):
        """Fuerza axial media; positiva en tensión."""
        f = self.fuerzas(elemento)
        return float((f[6] - f[0]) / 2)

    def esfuerzo(self, elemento, puntos=101):
        """Barra: el N/A de mayor magnitud, con signo. Viga: (mínimo, máximo) por axial y flexión."""
        e = self.modelo.elementos[elemento]
        s = e.seccion
        if e.tipo == "barra":
            N = self.diagrama(elemento, puntos)["N"]
            return float(N[np.abs(N).argmax()]) / s.A
        d = self.diagrama(elemento, puntos)
        flexion = np.zeros(puntos)
        if s.circular:
            flexion = np.hypot(d["My"], d["Mz"]) * s.cy / s.Iz
            return float((d["N"] / s.A - flexion).min()), float((d["N"] / s.A + flexion).max())
        for M, I, c, nombre in ((d["Mz"], s.Iz, s.cy, "cy"), (d["My"], s.Iy, s.cz, "cz")):
            if np.abs(M).max() > 1e-9 * (1 + np.abs(d["N"]).max()):
                if c is None:
                    raise ValueError(f"la sección no define {nombre}, la distancia a la fibra extrema")
                flexion += np.abs(M) * c / I
        return float((d["N"] / s.A - flexion).min()), float((d["N"] / s.A + flexion).max())

    def diagrama(self, elemento, puntos=21):
        """Fuerzas internas y deformada a lo largo del elemento.

        N es positiva en tensión. Mz y My son positivos cuando la viga se curva
        hacia +y y +z locales. Vy y Vz son sus derivadas. u, v, w son los
        desplazamientos en ejes locales.
        """
        e = self.modelo.elementos[elemento]
        m, s, L = e.material, e.seccion, e.L
        d, f = self._locales[elemento]
        x = np.linspace(0, L, puntos)
        dq = (e.q1 - e.q0) / L
        N = -f[0] - e.q0[0] * x - dq[0] * x**2 / 2
        r = {"x": x, "N": N}
        r["u"] = d[0] + (-f[0] * x - e.q0[0] * x**2 / 2 - dq[0] * x**3 / 6) / (m.E * s.A)
        planos = (
            ("y", "z", "v", el.PLANO_XY, 1, s.Iz, s.Asy),
            ("z", "y", "w", el.PLANO_XZ, 2, s.Iy, s.Asz),
        )
        for eje, giro, nombre, (g, sg), c, I, As in planos:
            V0, M0 = f[g[0]], -sg[1] * f[g[1]]
            q0, q1 = e.q0[c], dq[c]
            if e.tipo == "barra":
                r["V" + eje] = np.zeros(puntos)
                r["M" + giro] = np.zeros(puntos)
                r[nombre] = d[g[0]] + (d[g[2]] - d[g[0]]) * x / L
                continue
            r["V" + eje] = V0 + q0 * x + q1 * x**2 / 2
            r["M" + giro] = M0 + V0 * x + q0 * x**2 / 2 + q1 * x**3 / 6
            v = d[g[0]] + sg[1] * d[g[1]] * x
            if I > 0:
                v = v + (
                    M0 * x**2 / 2 + V0 * x**3 / 6 + q0 * x**4 / 24 + q1 * x**5 / 120
                ) / (m.E * I)
            if As is not None:
                v = v - (V0 * x + q0 * x**2 / 2 + q1 * x**3 / 6) / (m.G * As)
            r[nombre] = v
        r["T"] = np.full(puntos, -f[3])
        return r

    def equilibrio(self, centro=(0.0, 0.0, 0.0)):
        """Suma de cargas y reacciones [F, M respecto a `centro`]. Debe ser casi cero."""
        total = np.zeros(6)
        centro = np.asarray(centro, float)

        def sumar(p, F, M=0.0):
            total[:3] += F
            total[3:] += np.cross(p - centro, F) + M

        for n, p in self.modelo.nodos.items():
            sumar(p, self._f[n - 1, :3] + self._r[n - 1, :3], self._f[n - 1, 3:] + self._r[n - 1, 3:])
        for e in self.modelo.elementos.values():
            q0, q1 = e.q0 @ e.R, e.q1 @ e.R
            a, b = self.modelo.nodos[e.i], self.modelo.nodos[e.j]
            # Una carga lineal equivale a dos triángulos, con resultante en los tercios.
            sumar(a + (b - a) / 3, q0 * e.L / 2)
            sumar(a + (b - a) * 2 / 3, q1 * e.L / 2)
        return total

    def resumen(self):
        """Tablas de texto con los resultados principales."""

        def tabla(titulo, columnas, filas):
            lineas = [titulo, "  " + "nº".rjust(5) + "".join(c.rjust(13) for c in columnas)]
            for n, v in filas:
                lineas.append(f"  {n:5d}" + "".join(f"{x + 0.0:13.5g}" for x in v))
            return "\n".join(lineas)

        def limpiar(a):
            escala = np.abs(a).max(initial=0)
            return np.where(np.abs(a) < 1e-10 * escala, 0.0, a)

        m = self.modelo
        u = np.hstack([limpiar(self._u[:, :3]), limpiar(self._u[:, 3:])])
        r = np.hstack([limpiar(self._r[:, :3]), limpiar(self._r[:, 3:])])
        axiales = limpiar(np.array([[self.axial(n)] for n in m.elementos]))
        apoyados = sorted({n for n, _ in (*m.fijos, *m.resortes)})
        return "\n\n".join(
            [
                tabla("Desplazamientos", ("ux", "uy", "uz", "rx", "ry", "rz"), zip(m.nodos, u)),
                tabla(
                    "Reacciones",
                    ("fx", "fy", "fz", "mx", "my", "mz"),
                    ((n, r[n - 1]) for n in apoyados),
                ),
                tabla("Fuerza axial (+ tensión)", ("N",), zip(m.elementos, axiales)),
            ]
        )

    def guardar_csv(self, carpeta):
        """Escribe desplazamientos.csv, reacciones.csv y fuerzas.csv en `carpeta`."""
        c = Path(carpeta)
        c.mkdir(parents=True, exist_ok=True)
        extremos = [f"{n}_{e}" for e in "ij" for n in ("fx", "fy", "fz", "mx", "my", "mz")]
        tablas = {
            "desplazamientos": (["nodo", "ux", "uy", "uz", "rx", "ry", "rz"], zip(self.modelo.nodos, self._u)),
            "reacciones": (["nodo", "fx", "fy", "fz", "mx", "my", "mz"], zip(self.modelo.nodos, self._r)),
            "fuerzas": (["elemento", *extremos], ((n, f) for n, (_, f) in self._locales.items())),
        }
        for nombre, (cabecera, filas) in tablas.items():
            with open(c / f"{nombre}.csv", "w", newline="", encoding="utf-8") as a:
                w = csv.writer(a)
                w.writerow(cabecera)
                w.writerows([n, *map(float, v)] for n, v in filas)
