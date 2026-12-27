"""Definición del modelo y solución del sistema K u = f."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import elementos as el
from .errores import ErrorModelo, ErrorPrecision, Mecanismo
from .informe import informar

GDL = ("ux", "uy", "uz", "rx", "ry", "rz")
FUERZAS = ("fx", "fy", "fz", "mx", "my", "mz")
TIPOS = {
    # tipo: grados de libertad que no participan
    "espacial": (),
    "plano": ("uz", "rx", "ry"),
    "emparrillado": ("ux", "uy", "rz"),
}
APOYOS = {
    "fijo": GDL,
    "articulado": ("ux", "uy", "uz"),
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


@dataclass
class Elemento:
    tipo: str
    i: int
    j: int
    material: Material
    seccion: Seccion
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
        m, s = self.material, self.seccion
        if self.tipo == "barra":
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


def _positivo(nombre, valor):
    if not (isinstance(valor, (int, float, np.number)) and math.isfinite(valor) and valor > 0):
        raise ErrorModelo(f"{nombre} debe ser un número mayor que cero, y es {valor!r}")
    return float(valor)


def _finito(nombre, valor):
    if not math.isfinite(valor):
        raise ErrorModelo(f"{nombre} debe ser un número finito, y es {valor!r}")
    return float(valor)


class Modelo:
    """Estructura de barras y vigas. Usa cualquier sistema de unidades coherente.

    tipo: "espacial" (6 GDL por nodo), "plano" (marcos y armaduras en X-Y) o
    "emparrillado" (estructura en X-Y cargada en Z).
    """

    def __init__(self, tipo="espacial"):
        if tipo not in TIPOS:
            raise ErrorModelo(f"tipo debe ser uno de {', '.join(TIPOS)}")
        self.tipo = tipo
        self.materiales: dict[str, Material] = {}
        self.secciones: dict[str, Seccion] = {}
        self.nodos: dict[int, np.ndarray] = {}
        self.elementos: dict[int, Elemento] = {}
        self.fijos: dict[tuple[int, int], float] = {}
        self.resortes: dict[tuple[int, int], float] = {}
        self.ejes: dict[int, np.ndarray] = {}
        self.cargas: dict[int, np.ndarray] = {}

    # ---- propiedades -----------------------------------------------------
    def material(self, nombre, E, nu=None, G=None):
        """Define un material con E y, además, nu o G. Sin ninguno usa nu = 0.3."""
        E = _positivo("E", E)
        if nu is not None and G is not None:
            raise ErrorModelo("da nu o G, no los dos")
        if G is None:
            nu = 0.3 if nu is None else nu
            if not -1 < nu < 0.5:
                raise ErrorModelo("nu debe estar entre -1 y 0.5")
            G = E / (2 * (1 + nu))
        self._sin_uso(nombre, self.materiales, "material")
        self.materiales[nombre] = Material(E, _positivo("G", G))
        return nombre

    def seccion(self, nombre, A, Iy=0.0, Iz=0.0, J=0.0, Asy=None, Asz=None, cy=None, cz=None):
        """Define una sección por sus propiedades.

        Iz flexiona en el plano local x-y; Iy en el x-z. Asy y Asz son áreas de
        cortante: si faltan, no hay deformación por cortante. cy y cz son las
        distancias a la fibra extrema, necesarias para el esfuerzo por flexión.
        """
        _positivo("A", A)
        for n, v in (("Iy", Iy), ("Iz", Iz), ("J", J)):
            if _finito(n, v) < 0:
                raise ErrorModelo(f"{n} no puede ser negativo")
        for n, v in (("Asy", Asy), ("Asz", Asz), ("cy", cy), ("cz", cz)):
            if v is not None:
                _positivo(n, v)
        self._sin_uso(nombre, self.secciones, "seccion")
        self.secciones[nombre] = Seccion(A, Iy, Iz, J, Asy, Asz, cy, cz)
        return nombre

    def seccion_rectangular(self, nombre, b, h, cortante=False):
        """Rectángulo de peralte h en el eje local y, y ancho b en el eje local z."""
        b, h = _positivo("b", b), _positivo("h", h)
        A, (c, a) = b * h, sorted((b, h))
        J = a * c**3 * (1 / 3 - 0.21 * c / a * (1 - c**4 / (12 * a**4)))
        As = 5 / 6 * A if cortante else None
        return self.seccion(nombre, A, h * b**3 / 12, b * h**3 / 12, J, As, As, h / 2, b / 2)

    def seccion_circular(self, nombre, d, d_interior=0.0):
        """Círculo macizo o tubo."""
        d = _positivo("d", d)
        if not 0 <= d_interior < d:
            raise ErrorModelo("d_interior debe estar entre 0 y d")
        A = math.pi * (d**2 - d_interior**2) / 4
        I = math.pi * (d**4 - d_interior**4) / 64
        self.seccion(nombre, A, I, I, 2 * I, cy=d / 2, cz=d / 2)
        self.secciones[nombre].circular = True
        return nombre

    def _sin_uso(self, nombre, tabla, campo):
        if nombre in tabla and any(getattr(e, campo) is tabla[nombre] for e in self.elementos.values()):
            raise ErrorModelo(f"{nombre!r} ya está en uso en un elemento; usa otro nombre")

    # ---- geometría -------------------------------------------------------
    def nodo(self, x, y=0.0, z=0.0):
        """Agrega un nodo y devuelve su número (empiezan en 1)."""
        p = np.array([x, y, z], float)
        if not np.all(np.isfinite(p)):
            raise ErrorModelo("las coordenadas deben ser números finitos")
        if self.tipo != "espacial" and z != 0:
            raise ErrorModelo(f"en un modelo {self.tipo} todos los nodos llevan z = 0")
        n = len(self.nodos) + 1
        self.nodos[n] = p
        return n

    def barra(self, i, j, material, seccion):
        """Barra de armadura: solo fuerza axial.

        Una carga distribuida transversal pasa a los nodos, sin flexión en la barra.
        """
        return self._elemento("barra", i, j, material, seccion, None, ())

    def viga(self, i, j, material, seccion, articulado=None, eje_y=None):
        """Viga o columna. `articulado` libera la flexión en "i", "j" o "ambos".

        Con "ambos" tampoco transmite torsión.
        """
        extremos = {None: (), "i": (4, 5), "j": (10, 11), "ambos": (4, 5, 10, 11)}
        if articulado not in extremos:
            raise ErrorModelo('articulado debe ser "i", "j" o "ambos"')
        n = self._elemento("viga", i, j, material, seccion, eje_y, extremos[articulado])
        s = self.elementos[n].seccion
        faltan = {"plano": ("Iz",), "emparrillado": ("Iy", "J"), "espacial": ("Iy", "Iz", "J")}
        for prop in faltan[self.tipo]:
            if getattr(s, prop) <= 0:
                del self.elementos[n]
                raise ErrorModelo(f"la sección {seccion!r} necesita {prop} para usarse en una viga")
        return n

    def _elemento(self, tipo, i, j, material, seccion, eje_y, libres):
        self._nodo(i), self._nodo(j)
        if material not in self.materiales:
            raise ErrorModelo(f"no existe el material {material!r}")
        if seccion not in self.secciones:
            raise ErrorModelo(f"no existe la sección {seccion!r}")
        try:
            R, L = el.ejes_locales(self.nodos[i], self.nodos[j], eje_y)
        except ValueError as e:
            raise ErrorModelo(f"elemento {i}-{j}: {e}") from None
        # En un modelo plano, la flexión tiene que quedar en uno de los planos locales.
        if self.tipo != "espacial" and abs(R[2] @ [0, 0, 1]) < 1 - 1e-9:
            raise ErrorModelo(f"en un modelo {self.tipo}, eje_y debe estar en el plano X-Y")
        n = len(self.elementos) + 1
        s = self.secciones[seccion]
        # Un giro sin rigidez propia no se puede condensar.
        libres = tuple(g for g in libres if (s.Iy if g in (4, 10) else s.Iz) > 0)
        self.elementos[n] = Elemento(
            tipo, i, j, self.materiales[material], s, R, L, libres
        )
        return n

    def _nodo(self, n):
        if n not in self.nodos:
            raise ErrorModelo(f"no existe el nodo {n!r}")
        return n

    # ---- apoyos y cargas ---------------------------------------------------
    def apoyo(self, nodo, tipo=None, angulo=None, ejes=None, **valores):
        """Restringe un nodo.

        tipo: "fijo", "articulado" o una lista como "ux uy". Los `valores` imponen
        un desplazamiento, por ejemplo uy=-0.01. Sin tipo, restringe solo los grados
        de libertad con valor, o todos si no hay ninguno. Varias llamadas en un nodo
        se suman. Para un apoyo inclinado, `angulo`
        gira los ejes del nodo en grados alrededor de Z; `ejes` da una matriz 3x3
        cuyas filas son esos ejes. Los desplazamientos impuestos y los apoyos
        elásticos del nodo siguen esos mismos ejes.
        """
        self._nodo(nodo)
        if tipo is None:
            tipo = " ".join(valores) or "fijo"
        nombres = APOYOS.get(tipo) or tuple(tipo.replace(",", " ").split())
        for g in (*nombres, *valores):
            if g not in GDL:
                raise ErrorModelo(f"grado de libertad desconocido: {g!r}")
        if angulo is not None and ejes is not None:
            raise ErrorModelo("da angulo o ejes, no los dos")
        if angulo is not None:
            c, s = math.cos(math.radians(angulo)), math.sin(math.radians(angulo))
            ejes = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
        if ejes is not None:
            R = np.asarray(ejes, float)
            if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-8):
                raise ErrorModelo("ejes debe tener tres filas perpendiculares y unitarias")
            if self.tipo != "espacial" and not np.allclose(R[2], [0, 0, 1]):
                raise ErrorModelo(f"en un modelo {self.tipo} los ejes solo pueden girar alrededor de Z")
            previo = any(n == nodo for n, _ in (*self.fijos, *self.resortes))
            if previo and not np.allclose(R, self.ejes.get(nodo, np.eye(3))):
                raise ErrorModelo(f"el nodo {nodo} ya tiene apoyos con otros ejes")
        nuevos = {}
        for g in dict.fromkeys((*nombres, *valores)):
            v, clave = _finito(g, valores.get(g, 0.0)), (nodo, GDL.index(g))
            if v and g in TIPOS[self.tipo]:
                raise ErrorModelo(f"un modelo {self.tipo} no admite {g}")
            if self.fijos.get(clave, v) != v:
                raise ErrorModelo(f"el nodo {nodo} ya tiene {g} = {self.fijos[clave]:g}")
            nuevos[clave] = v
        self.fijos.update(nuevos)
        if ejes is not None:
            self.ejes[nodo] = R

    def apoyo_elastico(self, nodo, **rigideces):
        """Resorte a tierra, por ejemplo uy=5000."""
        self._nodo(nodo)
        for g, k in rigideces.items():
            if g not in GDL:
                raise ErrorModelo(f"grado de libertad desconocido: {g!r}")
            if g in TIPOS[self.tipo]:
                raise ErrorModelo(f"un modelo {self.tipo} no admite {g}")
            self.resortes[nodo, GDL.index(g)] = _positivo(g, k)

    def carga(self, nodo, **fuerzas):
        """Suma fuerzas (fx fy fz) y momentos (mx my mz) globales a un nodo."""
        self._nodo(nodo)
        f = self.cargas.setdefault(nodo, np.zeros(6))
        for nombre, v in fuerzas.items():
            if nombre not in FUERZAS:
                raise ErrorModelo(f"carga desconocida: {nombre!r}")
            c = FUERZAS.index(nombre)
            if GDL[c] in TIPOS[self.tipo]:
                raise ErrorModelo(f"un modelo {self.tipo} no admite {nombre}")
            f[c] += _finito(nombre, v)

    def carga_distribuida(self, elemento, q, q_final=None, ejes="global"):
        """Suma una carga por unidad de longitud, (qx, qy, qz).

        Con `q_final` varía linealmente desde el nodo i hasta el j.
        """
        if elemento not in self.elementos:
            raise ErrorModelo(f"no existe el elemento {elemento!r}")
        if ejes not in ("global", "local"):
            raise ErrorModelo('ejes debe ser "global" o "local"')
        e = self.elementos[elemento]
        q0 = np.asarray(q, float)
        q1 = q0 if q_final is None else np.asarray(q_final, float)
        if q0.shape != (3,) or q1.shape != (3,):
            raise ErrorModelo("la carga distribuida necesita tres componentes")
        for v in (*q0, *q1):
            _finito("la carga distribuida", v)
        if ejes == "local":
            q0, q1 = q0 @ e.R, q1 @ e.R
        for c in range(3):
            if GDL[c] in TIPOS[self.tipo] and max(abs(q0[c]), abs(q1[c])) > 1e-12 * (
                np.abs(q0).max() + np.abs(q1).max()
            ):
                raise ErrorModelo(f"un modelo {self.tipo} no admite carga en {'xyz'[c]}")
        e.q0 = e.q0 + e.R @ q0
        e.q1 = e.q1 + e.R @ q1

    # ---- solución ----------------------------------------------------------
    def resolver(self):
        """Resuelve el modelo y devuelve los `Resultados`."""
        from .resultados import Resultados

        if not self.elementos:
            raise ErrorModelo("el modelo no tiene elementos")
        n = 6 * len(self.nodos)
        filas, cols, vals = [], [], []
        ks, Ts = [], []
        f_nodal, f_equiv = np.zeros(n), np.zeros(n)
        for e in self.elementos.values():
            k, p = el.condensar(*e.matrices(), e.libres)
            g = self._gdl(e)
            T = e.T
            filas.append(np.repeat(g, 12))
            cols.append(np.tile(g, 12))
            vals.append((T.T @ k @ T).ravel())
            ks.append(k)
            Ts.append(T)
            np.add.at(f_equiv, g, T.T @ p)
        for nodo, f in self.cargas.items():
            f_nodal[6 * nodo - 6 : 6 * nodo] += f
        K = sp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(filas), np.concatenate(cols))), (n, n)
        ).tocsr()

        # Los apoyos y resortes se expresan en los ejes propios de cada nodo.
        Q = sp.block_diag(
            [sp.csr_array(np.kron(np.eye(2), self.ejes.get(i, np.eye(3)).T)) for i in self.nodos],
            format="csr",
        )
        rigidez = np.zeros(n)
        for (nodo, c), k in self.resortes.items():
            rigidez[6 * nodo - 6 + c] = k
        ks, Ts = np.array(ks), np.array(Ts)
        gs = np.array(cols).reshape(-1, 12, 12)[:, 0]
        Ls = np.array([e.L for e in self.elementos.values()])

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
        for (nodo, c), v in self.fijos.items():
            fijo[6 * nodo - 6 + c] = True
            u[6 * nodo - 6 + c] = v
        for nombre in TIPOS[self.tipo]:
            fijo[GDL.index(nombre) :: 6] = True
        a = np.flatnonzero(~fijo)
        informar(f"Rigidez: {len(self.elementos)} elementos, {len(self.nodos)} nodos, {a.size} incógnitas libres")
        if a.size:
            Kg = self._giros_sin_rigidez(Kn, fn, fijo)

            def energia(v):
                """v K v calculado como en `internas`, exacto aunque v sea casi un movimiento rígido."""
                x = np.zeros(n)
                x[a] = v
                d = el.sin_movimiento_rigido(np.einsum("eij,ej->ei", Ts, (Q @ x)[gs]), Ls)
                return np.einsum("ei,eij,ej->", d, ks, d) + rigidez @ x**2 + x @ (Kg @ x)

            resolver = self._factorizar((Kn + Kg)[a][:, a].tocsc(), a, energia)
            # Refinamiento iterativo: K solo guía; la precisión la da el residuo.
            for _ in range(10):
                du = resolver((fn - internas(u) - Kg @ u)[a])
                u[a] += du
                if np.abs(du).max() <= 1e-10 * np.abs(u).max():
                    break
            informar(f"Solución directa (LU): última corrección {np.abs(du).max() / max(np.abs(u).max(), 1e-300):.1e}")
            if not np.abs(du).max() <= 1e-6 * np.abs(u).max():
                raise ErrorPrecision(
                    "la solución no converge. Suele pasar al unir elementos con rigideces muy distintas"
                )

        reaccion = internas(u) - fn
        reaccion[~fijo] = 0.0
        # Los resortes también son apoyos: su fuerza sobre la estructura es -k u.
        reaccion -= rigidez * u
        r = Resultados(copy.deepcopy(self), Q @ u, Q @ reaccion, f_nodal)
        self._comprobar(r)
        return r

    def _comprobar(self, r):
        """Rechaza la solución si el redondeo rompe el equilibrio global."""
        p = np.array(list(self.nodos.values()))
        tamano = np.ptp(p, axis=0).max()
        F = np.abs(r._f[:, :3]).sum() + np.abs(r._r[:, :3]).sum()
        F += sum((np.abs(e.q0) + np.abs(e.q1)).sum() * e.L / 2 for e in self.elementos.values())
        M = np.abs(r._f[:, 3:]).sum() + np.abs(r._r[:, 3:]).sum()
        escala = F + M / tamano
        if escala == 0:
            return
        s = r.equilibrio(p.mean(axis=0))
        error = max(np.abs(s[:3]).max(), np.abs(s[3:]).max() / tamano) / escala
        if not error < 1e-6:
            raise ErrorPrecision(
                f"la solución no cumple el equilibrio (error relativo {error:.1e}). Suele pasar al unir "
                "elementos con rigideces muy distintas o con miles de elementos muy cortos en cadena"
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
            momento = N @ (N.T @ f[g])
            if np.abs(momento).max() > tol:
                c = GDL[int(g[np.abs(momento).argmax()]) % 6]
                raise Mecanismo(
                    f"el nodo {i + 1} recibe un momento en {c}, pero ningún elemento resiste ese giro"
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
        nodo, c = divmod(g, 6)
        raise Mecanismo(
            f"la estructura es inestable: el nodo {nodo + 1} se puede mover en {GDL[c]} "
            "sin que nada lo resista. Revisa los apoyos y las articulaciones"
        )
