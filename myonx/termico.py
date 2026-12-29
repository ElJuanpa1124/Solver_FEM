"""Conducción de calor en sólidos 3D, en régimen permanente y transitorio.

Las ecuaciones son C dT/dt + K T = f. La convección suma a K y a f. Las propiedades y
las cargas pueden depender de la temperatura y del tiempo.
"""

from __future__ import annotations

from warnings import warn

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, splu
from scipy.spatial import cKDTree

from .errores import ModelError, PrecisionError
from .formas import FORMAS
from .informe import Avance, informar
from .solidos import _jacobiano, _lotes

TOLERANCIA = 1e-7  # cambio relativo de temperatura entre iteraciones
ITERACIONES = 60
DIRECTO = 10_000  # incógnitas; con más, conviene el gradiente conjugado
MEMORIA = 1e9  # bytes que puede ocupar la geometría guardada


def _suma(n, piezas):
    """Suma matrices de elemento [(con, k)] en una matriz dispersa."""
    K = sp.csr_matrix((n, n))
    for con, k in piezas:
        nn = con.shape[1]
        K = K + sp.coo_matrix(
            (k.ravel(), (np.repeat(con, nn, 1).ravel(), np.tile(con, (1, nn)).ravel())), (n, n)
        ).tocsr()
    return K


def _por_lotes(mesh):
    for b in mesh.bloques:
        for s in _lotes(len(b.con)):
            yield FORMAS[b.kind], b.body, b.con[s], mesh.nodes[b.con[s]]


class _Red:
    """Matrices y calores de elemento de toda la malla.

    Guarda la geometría de los puntos de integración para no repetirla en cada iteración.
    """

    def __init__(self, mesh, materials):
        self.mesh, self.materials, self.n = mesh, materials, len(mesh.nodes)
        numeros = sum(
            len(b.con) * (3 * b.con.shape[1] * len(FORMAS[b.kind].integracion[1]) + len(FORMAS[b.kind].regla_masa[1]))
            for b in mesh.bloques
        )
        self._guardar = numeros * 8 <= MEMORIA
        self._geometria = None
        cols = [(np.repeat(c, c.shape[1], 1).ravel(), np.tile(c, (1, c.shape[1])).ravel()) for c in self._con()]
        claves = np.concatenate([f.astype(np.int64) * self.n + c for f, c in cols])
        unicas, self._lugar = np.unique(claves, return_inverse=True)
        self._indices = unicas % self.n
        self._inicio = np.searchsorted(unicas, np.arange(self.n + 1, dtype=np.int64) * self.n)

    def _con(self):
        return [con for _, _, con, _ in _por_lotes(self.mesh)]

    def _lotes(self):
        """(material, conectividad, N, G, Nm, masa) de cada lote.

        G son las derivadas por la raíz del peso (elementos, puntos, 3, nodos); `masa`, el
        volumen de cada punto de la regla de capacidad.
        """
        if self._geometria is not None:
            yield from self._geometria
            return
        guardados = []
        for shape, body, con, X in _por_lotes(self.mesh):
            G = []
            for p, w in zip(*shape.integracion):
                dN, det, _ = _jacobiano(X, shape.dN(p)[0])
                if det.min() <= 0:
                    raise ModelError("the mesh has inverted elements; try another element size")
                G.append(dN.transpose(0, 2, 1) * np.sqrt(det * w)[:, None, None])
            masa = [np.linalg.det(np.einsum("eni,nj->eij", X, shape.dN(p)[0])) * w for p, w in zip(*shape.regla_masa)]
            N, Nm = shape.N(shape.integracion[0]), shape.N(shape.regla_masa[0])
            lote = self.materials[body], con, N, np.stack(G, 1), Nm, np.stack(masa, 1)
            if self._guardar:
                guardados.append(lote)
            yield lote
        if self._guardar:
            self._geometria = guardados

    def _matriz(self, piezas):
        datos = np.bincount(self._lugar, np.concatenate([k.ravel() for k in piezas]), len(self._indices))
        return sp.csr_matrix((datos, self._indices, self._inicio), (self.n, self.n))

    def _vector(self, piezas):
        f = np.zeros(self.n)
        for con, q in piezas:
            f += np.bincount(con.ravel(), q.ravel(), self.n)
        return f

    def conduccion(self, T):
        piezas = []
        for m, con, N, G, _, _ in self._lotes():
            B = (G * np.sqrt(m.conductivity(T[con] @ N.T))[..., None, None]).reshape(len(con), -1, con.shape[1])
            piezas.append(B.transpose(0, 2, 1) @ B)
        return self._matriz(piezas)

    def heat_flow(self, T):
        """K(T) T sin formar la matriz."""
        piezas = []
        for m, con, N, G, _, _ in self._lotes():
            grad = np.einsum("epin,en->epi", G, T[con])
            piezas.append((con, np.einsum("epin,epi,ep->en", G, grad, m.conductivity(T[con] @ N.T), optimize=True)))
        return self._vector(piezas)

    def capacidad(self, T):
        """Matriz de capacidad a la temperatura T."""
        piezas = []
        for m, con, _, _, N, masa in self._lotes():
            NN = (N[:, :, None] * N[:, None, :]).reshape(len(N), -1)
            piezas.append((m.capacidad(T[con] @ N.T) * masa) @ NN)
        return self._matriz(piezas)

    def almacenado(self, T0, T1):
        """Calor que guarda cada nodo al pasar de T0 a T1; conserva la energía aunque c dependa de T."""
        piezas = []
        for m, con, _, _, N, masa in self._lotes():
            a, b = T0[con] @ N.T, T1[con] @ N.T
            piezas.append((con, (_secante(m.capacidad, a, b) * (b - a) * masa) @ N))
        return self._vector(piezas)


def _secante(c, a, b):
    """Capacidad térmica media entre dos temperaturas."""
    if c.constante:
        return c(a)
    d = b - a
    chico = np.abs(d) < 1e-6 * (1 + np.abs(a))
    return np.where(chico, c((a + b) / 2), (c.integral(b) - c.integral(a)) / np.where(chico, 1.0, d))


def heat_generation(mesh, q_por_cuerpo):
    """Calor nodal de una generación uniforme por volumen."""
    f = np.zeros(len(mesh.nodes))
    for shape, body, con, X in _por_lotes(mesh):
        q = q_por_cuerpo.get(body, 0.0)
        if q:
            for p, w in zip(*shape.regla_masa):
                N = shape.N(p)[0]
                np.add.at(f, con, (_jacobiano(X, shape.dN(p)[0])[1] * w * q)[:, None] * N)
    return f


def superficie(mesh, faces):
    """(matriz de la integral de N Nᵀ, vector de la integral de N, área) sobre unas caras."""
    n = len(mesh.nodes)
    f, piezas = np.zeros(n), []
    for kind, con in faces:
        shape, X = FORMAS[kind], mesh.nodes[con]
        k = 0.0
        for p, w in zip(*shape.integracion):
            N = shape.N(p)[0]
            t = np.einsum("eni,nj->eij", X, shape.dN(p)[0])
            dA = np.linalg.norm(np.cross(t[..., 0], t[..., 1]), axis=1) * w
            k = k + np.einsum("e,n,m->enm", dA, N, N)
            np.add.at(f, con, dA[:, None] * N)
        piezas.append((con, k))
    return _suma(n, piezas), f, float(f.sum())


class _Superficie:
    """Convección cuyo coeficiente depende de la temperatura, sobre unas caras de la malla."""

    def __init__(self, mesh, faces, h, ambiente):
        self.h, self.ambiente, self.n = h, ambiente, len(mesh.nodes)
        self.lotes = []  # (conectividad, N, área de cada punto de integración)
        for kind, con in faces:
            shape, X = FORMAS[kind], mesh.nodes[con]
            dA = []
            for p, w in zip(*shape.integracion):
                t = np.einsum("eni,nj->eij", X, shape.dN(p)[0])
                dA.append(np.linalg.norm(np.cross(t[..., 0], t[..., 1]), axis=1) * w)
            self.lotes.append((con, shape.N(shape.integracion[0]), np.stack(dA, 1)))

    def heat_flow(self, T, Ta, parte=0.0):
        """Calor que sale por cada nodo. `parte` es cuánto del coeficiente de referencia se mezcla con h."""
        fija = parte * self.h.referencia(Ta) if parte else 0.0
        q = np.zeros(self.n)
        for con, N, dA in self.lotes:
            Ts = T[con] @ N.T
            np.add.at(q, con, (((1 - parte) * self.h(Ts, Ta) + fija) * (Ts - Ta) * dA) @ N)
        return q

    def matriz(self, T, Ta, parte=0.0):
        fija = parte * self.h.referencia(Ta) if parte else 0.0
        return self._matriz(lambda Ts: (1 - parte) * self.h.pendiente(Ts, Ta) + fija, T)

    def revisar(self, T, Ta):
        for con, N, _ in self.lotes:
            self.h.revisar(T[con] @ N.T, Ta)

    def matriz_inicial(self, Ta):
        h = self.h.referencia(Ta)
        return self._matriz(lambda Ts: np.full_like(Ts, h), np.zeros(self.n))

    def _matriz(self, coeficiente, T):
        piezas = []
        for con, N, dA in self.lotes:
            NN = (N[:, :, None] * N[:, None, :]).reshape(len(N), -1)
            nn = con.shape[1]
            piezas.append((con, ((coeficiente(T[con] @ N.T) * dA) @ NN).reshape(-1, nn, nn)))
        return _suma(self.n, piezas)


class _Peliculas:
    """Todas las convecciones según la temperatura, con el fluido a la temperatura de un paso."""

    def __init__(self, pr, a=None, b=None):
        self.pares = [(s, s.ambiente() if b is None else s.ambiente.media(a, b)) for s in pr.peliculas]

    def heat_flow(self, T, parte=0.0):
        return sum(s.heat_flow(T, Ta, parte) for s, Ta in self.pares) if self.pares else 0.0

    def matriz(self, T, parte=0.0):
        return self._suma(s.matriz(T, Ta, parte) for s, Ta in self.pares)

    def revisar(self, T):
        for s, Ta in self.pares:
            s.revisar(T, Ta)

    def matriz_inicial(self):
        return self._suma(s.matriz_inicial(Ta) for s, Ta in self.pares)

    def carga_inicial(self, n):
        """Calor que entra con el cuerpo a cero grados y el coeficiente de referencia."""
        return sum((s.matriz_inicial(Ta) @ np.full(n, Ta) for s, Ta in self.pares), np.zeros(n))

    def _suma(self, matrices):
        total = None
        for M in matrices:
            total = M if total is None else total + M
        return total


class Problema:
    """Reúne las cargas térmicas ya llevadas a la malla.

    Cada valor es un número o una función del tiempo.
    """

    def __init__(self, mesh, materials):
        self.mesh, self.materials = mesh, materials
        self.fijas = []  # (nodos, T)
        self.convecciones = []  # (matriz, vector, h, T ambiente)
        self.peliculas = []  # _Superficie: convección según la temperatura
        self.flujos = []  # (vector unitario, valor)
        self.uniones = None  # nodos que siguen a otra malla (ver uniones.py)
        self._union = None, None
        for b in mesh.bloques:
            if materials[b.body].conductivity is None:
                raise ModelError("a material has no thermal conductivity")

    def union(self, fijo):
        """(P, nodos que ya no son incógnita) si hay mallas unidas; no cambia mientras no cambien los nodos fijos."""
        if self.uniones is None:
            return None
        if self._union[0] is None or (self._union[0] != fijo).any():
            self._union = fijo.copy(), self.uniones.termica(fijo)
        return self._union[1]

    @property
    def ambientes(self):
        return [Ta for _, _, _, Ta in self.convecciones] + [s.ambiente for s in self.peliculas]

    @property
    def lineal(self):
        return not self.peliculas and all(
            m.conductivity.constante and all(x is None or x.constante for x in (m.specific_heat, m.density))
            for m in self.materials.values()
        )

    def at(self, a=None, b=None):
        """(nodos fijos, su temperatura, matriz de convección, cargas, valores de h).

        Sin tiempos, para el régimen permanente. Entre dos instantes, las cargas son la media
        del paso, para no perder calor, y las temperaturas fijas son las del final.
        """

        def valor_de(serie):
            return serie() if b is None else serie.media(a, b)

        n = len(self.mesh.nodes)
        fijo, valor = np.zeros(n, bool), np.zeros(n)
        for nodes, T in self.fijas:
            fijo[nodes], valor[nodes] = True, T(b)
        H, f = sp.csr_matrix((n, n)), np.zeros(n)
        hs = tuple(valor_de(h) for _, _, h, _ in self.convecciones)
        for (M, v, _, Ta), h in zip(self.convecciones, hs):
            H = H + M * h
            f += v * (h * valor_de(Ta))
        for v, q in self.flujos:
            f += v * valor_de(q)
        return fijo, valor, H, f, hs


class _Lineal:
    """Resuelve sistemas con la misma matriz y nodos fijos."""

    def __init__(self, A, fijo, rtol=1e-10, union=None):
        self.rtol, self.P = rtol, None
        if union is not None:
            self.P, quita = union
            A, fijo = (self.P.T @ A @ self.P).tocsr(), fijo | quita
        self.fijo, self.libre = fijo, np.flatnonzero(~fijo)
        self.A = A
        if not self.libre.size:
            return
        L = A[self.libre][:, self.libre]
        if len(self.libre) <= DIRECTO:
            lu = splu(
                L.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
            )
            self._resolver = lambda b, x0: lu.solve(b)
        else:
            import pyamg

            P = LinearOperator(L.shape, pyamg.smoothed_aggregation_solver(L).aspreconditioner().matvec)
            self._resolver = lambda b, x0: cg(L, b, x0=x0, rtol=rtol, maxiter=500, M=P)[0]
        self.L = L

    def __call__(self, b, valor, T0):
        if self.P is not None:
            b = self.P.T @ b
        T = np.where(self.fijo, valor, 0.0)
        if self.libre.size:
            r = (b - self.A @ T)[self.libre]
            x = self._resolver(r, T0[self.libre])
            error = np.linalg.norm(self.L @ x - r)
            if not error <= max(1e-6, 10 * self.rtol) * max(np.linalg.norm(r), np.finfo(float).tiny):
                raise PrecisionError("the thermal solution does not converge; check the properties and their units")
            T[self.libre] = x
        return T if self.P is None else self.P @ T


def _newton(residuo, tangente, T, fijo, consejo, sistema=None, union=None):
    """Busca T con residuo(T) = 0 en los nodos libres; devuelve también el último sistema.

    Los nodos fijos ya deben tener su temperatura en T. La matriz se reutiliza mientras el
    residuo baje rápido. Si una matriz al día no lo baja, se acorta el avance.
    """
    cero, libre = np.zeros(len(T)), ~fijo
    if union is not None:
        P, quita = union
        libre, original, T = libre & ~quita, residuo, P @ np.where(quita, 0.0, T)

        def residuo(T):  # la que ven las incógnitas: el calor de un nodo unido pasa al otro lado
            return P.T @ original(T)
    if not libre.any():
        return T, sistema
    r = residuo(T)
    avance = Avance()
    for vuelta in range(1, ITERACIONES + 1):
        reciente = sistema is None
        if reciente:
            sistema = _Lineal(tangente(T), fijo, 1e-4, union)  # las iteraciones corrigen el resto
        d = sistema(-r, cero, cero)
        escala = max(np.ptp(T), 1e-3 * np.abs(T).max(), 1e-9)
        norma, nueva = np.linalg.norm(r[libre]), T + d
        rn = residuo(nueva)
        nn = np.linalg.norm(rn[libre])
        avance(lambda: f"  Iteration {vuelta}: temperature change {np.abs(d).max():.3g}")
        rapido = nn <= 0.2 * norma
        if np.abs(d).max() <= TOLERANCIA * escala and (reciente or rapido):
            return nueva, sistema
        if not rapido:
            sistema = None
            if not reciente and not nn <= 0.5 * norma:
                continue  # la matriz vieja ya no sirve: se repite con una al día
            paso, mejor = 1.0, (nn, nueva, rn)
            while not mejor[0] < (1 - 0.1 * paso) * norma and paso > 0.01:
                paso /= 2
                otra = T + paso * d
                ro = residuo(otra)
                no = np.linalg.norm(ro[libre])
                if not mejor[0] <= no:
                    mejor = no, otra, ro
            _, nueva, rn = mejor
        T, r = nueva, rn
    raise PrecisionError(f"the temperature-dependent properties or convection do not converge; {consejo}")


def _comprobar_sujecion(mesh, fijo, H, uniones=None):
    """En régimen permanente cada pieza necesita una temperatura fija o convección."""
    n = len(mesh.nodes)
    filas = np.concatenate([np.repeat(b.con[:, 0], b.con.shape[1]) for b in mesh.bloques])
    cols = np.concatenate([b.con.ravel() for b in mesh.bloques])
    if uniones is not None:
        uniones.preparar(fijo)
        primeros = np.concatenate([b.con[:, 0] for b in mesh.bloques])
        filas, cols = np.r_[filas, uniones.de[:, 0]], np.r_[cols, primeros[uniones.de[:, 1]]]
    nc, pieza = connected_components(sp.coo_matrix((np.ones(len(filas)), (filas, cols)), (n, n)), False)
    sujeta = np.zeros(nc, bool)
    sujeta[pieza[fijo | (H.diagonal() > 0)]] = True
    if not sujeta.all():
        suelta = pieza == np.flatnonzero(~sujeta)[0]
        body = next(b.body for b in mesh.bloques if suelta[b.con[:, 0]].any())
        raise ModelError(
            f"the temperature of body {body} is undetermined: it needs a prescribed temperature or "
            "convection, or bonding its faces to another body"
        )


def _reunir(union, r):
    """El calor de cada nodo unido, en los nodos a los que sigue."""
    return r if union is None else union[0].T @ r


def permanente(pr: Problema):
    fijo, valor, H, f, _ = pr.at()
    pel = _Peliculas(pr)
    if pr.peliculas:
        f0, H0 = f + pel.carga_inicial(len(f)), H + pel.matriz_inicial()
    else:
        f0, H0 = f, H
    _comprobar_sujecion(pr.mesh, fijo, H0, pr.uniones)
    union = pr.union(fijo)
    n = len(pr.mesh.nodes)
    # Empieza en la media de las temperaturas conocidas.
    conocidas = [*valor[fijo], *(Ta() for Ta in pr.ambientes)]
    T = np.full(n, np.mean(conocidas))

    informar(f"Steady state: {pr.mesh.elements} elements, {n} degrees of freedom, {int(fijo.sum())} prescribed")
    red = _Red(pr.mesh, pr.materials)
    T = _Lineal(red.conduccion(T) + H0, fijo, union=union)(f0, valor, T)
    if not pr.lineal:
        informar("Properties or convection depend on temperature: iterating")
        consejo = "one of them changes too abruptly with temperature: smooth its table"
        consejo += "" if pr.peliculas else " or use a finer mesh"

        def solve(T, parte=0.0):
            def tangente(T):
                K = red.conduccion(T) + H
                return K + pel.matriz(T, parte) if pr.peliculas else K

            return _newton(
                lambda T: red.heat_flow(T) + H @ T + pel.heat_flow(T, parte) - f, tangente, T, fijo, consejo, union=union
            )[0]

        inicio = T
        try:
            T = solve(inicio)
        except PrecisionError:
            if not pr.peliculas:
                raise
            # Pasa poco a poco del coeficiente de referencia, con el que siempre hay sujeción, al real.
            informar("No direct convergence; approaching the actual convection coefficient in increments")
            T = inicio
            for parte in (*0.4 ** np.arange(12), 0.0):
                T = solve(T, parte)
        pel.revisar(T)
    r = np.where(fijo, _reunir(union, red.heat_flow(T) + H @ T + pel.heat_flow(T) - f), 0.0)
    return ThermalResults(pr, np.array([0.0]), T[None], r[None], False)


def transitorio(pr: Problema, initial, duration, steps, method="euler", save_every=1):
    if method not in ("euler", "crank-nicolson"):
        raise ModelError('method must be "euler" or "crank-nicolson"')
    for b in pr.mesh.bloques:
        m = pr.materials[b.body]
        if m.specific_heat is None or m.density is None or not min(m.density.y) > 0:
            raise ModelError("a transient analysis needs the density and the specific heat of every material")
    pr.method = method
    th = 1.0 if method == "euler" else 0.5
    times = np.linspace(0, duration, steps + 1)
    dt = duration / steps
    T = np.array(initial, float)
    lineal, red = pr.lineal, _Red(pr.mesh, pr.materials)
    avisos = _avisos_de_tablas(pr, times)
    limites = _Limites(pr, T)
    pico = float(T.max()), 0.0
    consejo = "use smaller time steps or smoother tables"
    if lineal:
        K, C = red.conduccion(T), red.capacidad(T)
    informar(
        f"Transient: {pr.mesh.elements} elements, {len(T)} degrees of freedom, {steps} steps of "
        f"{dt:.4g} ({method})"
        + ("" if lineal else "; iterating at each step because some data depend on temperature")
    )
    avance = Avance()
    guardados = {0: (T.copy(), np.zeros(len(T)))}
    sistema, clave = None, None

    for i in range(1, steps + 1):
        fijo, valor, H, f, nueva = pr.at(times[i - 1], times[i])
        T0, union = T, pr.union(fijo)
        pel = _Peliculas(pr, times[i - 1], times[i])
        load = f - (1 - th) * (red.heat_flow(T0) + H @ T0 + pel.heat_flow(T0)) if th < 1 else f
        if nueva != clave:  # la matriz anterior solo sirve si no cambia h
            sistema, clave = None, nueva

        if lineal:
            sistema = sistema or _Lineal(C / dt + th * (K + H), fijo, union=union)
            T = sistema(C @ T0 / dt + load, valor, T0)
        else:

            def tangente(T, H=H, pel=pel):
                K = red.conduccion(T) + H
                return red.capacidad(T) / dt + th * (K + pel.matriz(T) if pel.pares else K)

            T, sistema = _newton(
                lambda T, T0=T0, H=H, load=load, pel=pel: (
                    red.almacenado(T0, T) / dt + th * (red.heat_flow(T) + H @ T + pel.heat_flow(T)) - load
                ),
                tangente,
                np.where(fijo, valor, T0),
                fijo,
                consejo,
                sistema,
                union,
            )
        pel.revisar(T)
        limites.revisar(T, times[i - 1], times[i])
        avance(
            lambda i=i, T=T: f"  Step {i} of {steps}: t = {times[i]:.4g}, T from {T.min():.5g} to {T.max():.5g}", i == steps
        )
        if T.max() > pico[0]:
            pico = float(T.max()), float(times[i])
        if i % save_every == 0 or i == steps:
            # Calor medio del paso que entra por los nodos de temperatura fija.
            r = red.almacenado(T0, T) / dt + th * (red.heat_flow(T) + H @ T + pel.heat_flow(T)) - load
            guardados[i] = (T.copy(), np.where(fijo, _reunir(union, r), 0.0))
    order = sorted(guardados)
    r = ThermalResults(
        pr, times[order], np.array([guardados[i][0] for i in order]), np.array([guardados[i][1] for i in order]), True
    )
    r.pico, r.warnings = pico, avisos + limites.avisos()
    for a in r.warnings:
        warn(a, stacklevel=3)
    return r


def _avisos_de_tablas(pr, times):
    """Una temperatura fija solo se lee al final de cada paso: avisa si su tabla cambia entre medio."""
    for _, T in pr.fijas:
        if T.tabla and not T.fija:
            x, y = np.array(T.tabla.x), np.array(T.tabla.y)
            inside = (x > times[0]) & (x < times[-1])
            error = np.abs(np.interp(x, times, T.tabla(times)) - y)[inside]
            if error.size and error.max() > 0.05 * np.ptp(y):
                return ["a prescribed temperature changes within a time step and that change is lost; use more steps"]
    return []


class _Limites:
    """Comprueba que la temperatura no salga del rango que permiten las cargas.

    Sin calor que entre, nada puede superar a la mayor temperatura inicial, fija o ambiente;
    sin calor que salga, nada puede bajar de la menor.
    """

    def __init__(self, pr, T):
        self.pr, self.bajo, self.alto, self.fuera = pr, float(T.min()), float(T.max()), 0.0
        self.menor, self.mayor = self.bajo, self.alto  # valores alcanzados
        self.entra = self.sale = False

    def revisar(self, T, a, b):
        for _, q in self.pr.flujos:
            v = q.media(a, b)
            self.entra, self.sale = self.entra or v > 0, self.sale or v < 0
        for v in [s(b) for _, s in self.pr.fijas] + [s.media(a, b) for s in self.pr.ambientes]:
            self.bajo, self.alto = min(self.bajo, v), max(self.alto, v)
        exceso = max(0.0 if self.entra else T.max() - self.alto, 0.0 if self.sale else self.bajo - T.min())
        self.fuera = max(self.fuera, float(exceso))
        self.menor, self.mayor = min(self.menor, float(T.min())), max(self.mayor, float(T.max()))

    def avisos(self):
        redondeo = 1e-6 * max(abs(self.mayor), abs(self.menor))
        if self.fuera <= 0.01 * (self.mayor - self.menor) + redondeo:
            return []
        return [
            f"the temperature goes up to {self.fuera:.3g} degrees outside the physically possible range: "
            "the time step is too short for the mesh after a sudden change. Use smaller elements where it "
            "changes or longer steps"
            + (', or the "euler" method' if self.pr.method != "euler" else "")
        ]


class ThermalResults:
    """Temperatures and heat fluxes. A steady-state result has a single time point."""

    def __init__(self, problema, times, T, nodal_heat, is_transient):
        self.mesh, self.materials = problema.mesh, problema.materials
        self.times, self.T, self.nodal_heat = times, T, nodal_heat
        self.is_transient = is_transient
        self._problema = problema
        self.pico, self.warnings = None, []

    @classmethod
    def de_archivo(cls, mesh, times, T, is_transient):
        """Un resultado leído de un archivo: trae las temperaturas, sin los materiales ni las cargas."""
        r = cls.__new__(cls)
        r.mesh, r.materials, r.times, r.T, r.nodal_heat = mesh, {}, times, T, None
        r.is_transient, r._problema, r.pico, r.warnings, r.model = is_transient, None, None, [], None
        return r

    def __getstate__(self):
        # Las cargas pueden ser funciones del script, que no se pueden guardar y ya no hacen falta.
        return {**self.__dict__, "_problema": None, "model": None}

    def temperature(self, time=None):
        """Temperature of each node. Interpolates between the saved time points; without time, the last one."""
        if time is None:
            return self.T[-1].copy()
        if not self.is_transient:
            raise ModelError("a steady-state result takes no time")
        if not self.times[0] <= time <= self.times[-1] * (1 + 1e-12):
            raise ModelError(f"time must be between 0 and {self.times[-1]:g}")
        i = int(np.clip(np.searchsorted(self.times, time), 1, len(self.times) - 1))
        a, b = self.times[i - 1], self.times[i]
        s = min((time - a) / (b - a), 1.0)
        return (1 - s) * self.T[i - 1] + s * self.T[i]

    def heat_flux(self, time=None):
        """Heat flux at each node (nodes, 3), averaged between elements of the same material."""
        T, n = self.temperature(time), len(self.mesh.nodes)
        salida, mayor = np.zeros((n, 3)), np.full(n, -1.0)
        por_material = {}
        for shape, body, con, X in _por_lotes(self.mesh):
            m = self.materials[body]
            q = []
            for p in shape.muestreo[0]:
                k = m.conductivity(T[con] @ shape.N(p)[0])
                q.append(-k[:, None] * np.einsum("eni,en->ei", _jacobiano(X, shape.dN(p)[0])[0], T[con]))
            suma, veces = por_material.setdefault(m, (np.zeros((n, 3)), np.zeros(n)))
            np.add.at(suma, con, np.einsum("np,pei->eni", shape.extrapolacion, np.array(q)))
            np.add.at(veces, con, 1)
        for suma, veces in por_material.values():
            hay = veces > 0
            suma[hay] /= veces[hay, None]
            norma = np.where(hay, np.linalg.norm(suma, axis=1), -2.0)
            cambia = norma > mayor
            salida[cambia], mayor[cambia] = suma[cambia], norma[cambia]
        return salida

    def field(self, name="T", time=None):
        """One value per node: T, qx, qy, qz or q (magnitude of the flux)."""
        if name == "T":
            return self.temperature(time)
        if name in ("qx", "qy", "qz"):
            return self.heat_flux(time)[:, "xyz".index(name[1])]
        if name == "q":
            return np.linalg.norm(self.heat_flux(time), axis=1)
        raise ModelError(f"unknown result: {name!r}")

    def nearest_node(self, point):
        return int(np.linalg.norm(self.mesh.nodes - np.asarray(point, float), axis=1).argmin())

    def at(self, point, time=None):
        """Temperature at any point of the solid."""
        return float(interpolar(self.mesh, self.temperature(time), _punto(point), margen=0.15)[0])

    def history(self, point):
        """(times, temperatures) at a point."""
        return self.times.copy(), interpolar(self.mesh, self.T.T, _punto(point), margen=0.15)[0]

    def maximum(self, name="T", time=None):
        """(value, point) where the result is highest."""
        c = self.field(name, time)
        i = int(c.argmax())
        return float(c[i]), self.mesh.nodes[i].copy()

    def summary(self):
        lineas = [f"Mesh: {self.mesh.elements} elements, {len(self.mesh.nodes)} nodes"]
        if self.is_transient:
            lineas.append(f"Final time: {self.times[-1]:g} ({len(self.times)} saved time points)")
        T = self.T[-1]
        lineas.append(f"Temperature: {T.min():.5g} to {T.max():.5g}")
        if self.is_transient:
            lineas.append(f"Maximum over the whole process: {self.pico[0]:.5g}, at t = {self.pico[1]:g}")
        lineas.append(f"Net heat through prescribed temperatures: {self.nodal_heat[-1].sum():.5g}")
        lineas += [f"Warning: {a}" for a in self.warnings]
        return "\n".join(lineas)

    def save_vtk(self, file, time=None):
        """Writes the mesh, the temperature and the flux to open them in ParaView."""
        T, q = self.temperature(time), self.heat_flux(time)
        with open(file, "w", encoding="ascii") as a:
            self.mesh.escribir_vtk(a)
            a.write(f"POINT_DATA {len(T)}\nSCALARS temperature double 1\nLOOKUP_TABLE default\n")
            np.savetxt(a, T, "%.10g")
            a.write("VECTORS heat_flux double\n")
            np.savetxt(a, q, "%.10g")


# ---- paso de una malla a otra --------------------------------------------------
def _dentro(kind, xi):
    """Cuánto se sale un punto natural del elemento; cero o negativo es dentro."""
    x, y, z = np.moveaxis(xi, -1, 0)
    if kind.startswith("tet"):
        return np.maximum.reduce([-x, -y, -z, x + y + z - 1])
    if kind.startswith("hex"):
        return np.abs(xi).max(-1) - 1
    if kind.startswith("pir"):
        return np.maximum.reduce([-z, np.abs(x) + z - 1, np.abs(y) + z - 1])
    return np.maximum.reduce([-x, -y, x + y - 1, (np.abs(z) - 1) / 2])


def _recortar(kind, xi):
    """Lleva un punto natural al elemento, cerca de donde estaba."""
    if kind.startswith("hex"):
        return np.clip(xi, -1, 1)
    if kind.startswith("pir"):
        z = np.clip(xi[..., 2:], 0, 1)
        return np.concatenate([np.clip(xi[..., :2], z - 1, 1 - z), z], -1)
    n = 3 if kind.startswith("tet") else 2
    b = np.maximum(xi[..., :n], 0)
    b = b / np.maximum(b.sum(-1, keepdims=True), 1)
    return b if n == 3 else np.concatenate([b, np.clip(xi[..., 2:], -1, 1)], -1)


def _punto(p):
    try:
        x = np.asarray(p, float)
    except (TypeError, ValueError):
        x = np.array(np.nan)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ModelError("a point must have three finite numbers")
    return x[None]


class _Buscador:
    """Encuentra en qué elemento de la malla está cada punto y en qué lugar de él."""

    def __init__(self, mesh, points, bodies=None):
        self.mesh, self.points = mesh, np.asarray(points, float)
        n = len(self.points)
        self.distance, self.talla = np.full(n, np.inf), np.ones(n)
        self.bloque, self.element, self.xi = np.full(n, -1), np.zeros(n, int), np.zeros((n, 3))
        for ib, b in enumerate(mesh.bloques):
            if bodies is None or b.body in bodies:
                self._buscar(ib, b)

    def _falta(self):
        return self.distance > 1e-9 * self.talla

    def _buscar(self, ib, b):
        X = self.mesh.nodes[b.con]
        center = X.mean(1)
        radius = np.linalg.norm(X - center[:, None], axis=2).max(1)
        # Casi siempre basta con los elementos de centro más cercano.
        falta = np.flatnonzero(self._falta())
        if not falta.size:
            return
        k = min(8, len(center))
        vecinos = cKDTree(center).query(self.points[falta], k)[1].reshape(len(falta), k)
        for j in range(k):
            s = self._falta()[falta]
            self._probar(ib, b, radius, falta[s], vecinos[s, j])
        # Con elementos alargados o de tallas muy distintas no basta: se prueban todos los que
        # tienen el punto dentro de su caja, agrupados por talla para no reunir demasiados.
        falta = np.flatnonzero(self._falta())
        if not falta.size:
            return
        bajo, alto = X.min(1) - 0.1 * radius[:, None], X.max(1) + 0.1 * radius[:, None]
        clase = np.floor(np.log2(radius)).astype(int)
        for c in np.unique(clase):
            grupo = np.flatnonzero(clase == c)
            arbol = cKDTree(center[grupo])
            for lote in np.array_split(falta, max(1, len(falta) // 5000)):
                listas = arbol.query_ball_point(self.points[lote], 1.2 * radius[grupo].max())
                cuantos = np.array([len(v) for v in listas])
                if not cuantos.sum():
                    continue
                i = np.repeat(lote, cuantos)
                e = grupo[np.concatenate(listas).astype(int)]
                x = self.points[i]
                en_caja = ((x >= bajo[e]) & (x <= alto[e])).all(1)
                i, e = i[en_caja], e[en_caja]
                if not i.size:
                    continue
                # Una vuelta por candidato: en cada una, un punto aparece una sola vez.
                turno = np.arange(len(i)) - np.searchsorted(i, i)
                for v in range(turno.max() + 1):
                    s = (turno == v) & self._falta()[i]
                    self._probar(ib, b, radius, i[s], e[s])

    def _probar(self, ib, b, radius, i, e):
        if not i.size:
            return
        f, x, X = FORMAS[b.kind], self.points[i], self.mesh.nodes[b.con[e]]
        xi = np.tile(f.points.mean(0), (len(e), 1))
        for _ in range(12):
            N, dN = f.N(xi), f.dN(xi)
            r = x - np.einsum("en,eni->ei", N, X)
            J = np.einsum("eni,enj->eij", X, dN)
            malo = np.abs(np.linalg.det(J)) < 1e-12 * radius[e] ** 3
            J[malo] = np.eye(3) * radius[e[malo], None, None]
            paso = np.linalg.solve(J, r[..., None])[..., 0]
            xi = np.clip(xi + paso, -3, 3)
            if np.abs(paso).max() < 1e-12:
                break
        fuera = _dentro(b.kind, xi) > 1e-10
        xi[fuera] = _recortar(b.kind, xi[fuera])
        d = np.linalg.norm(x - np.einsum("en,eni->ei", f.N(xi), X), axis=1)
        mejor = d < self.distance[i]
        i, e = i[mejor], e[mejor]
        self.distance[i], self.talla[i], self.xi[i] = d[mejor], radius[e], xi[mejor]
        self.bloque[i], self.element[i] = ib, e

    def lejos(self, margen):
        return ~(self.distance <= margen * self.talla)

    def evaluar(self, values):
        salida = np.full((len(self.points), *values.shape[1:]), np.nan)
        for ib, b in enumerate(self.mesh.bloques):
            i = np.flatnonzero(self.bloque == ib)
            if i.size:
                N = FORMAS[b.kind].N(self.xi[i])
                salida[i] = np.einsum("en,en...->e...", N, values[b.con[self.element[i]]])
        return salida


def interpolar(mesh, values, points, bodies=None, margen=0.5):
    """Evalúa un campo nodal en otros puntos con las funciones de forma de la malla.

    Un punto apenas fuera toma el valor del borde: pasa en superficies curvas, donde dos
    mallas no coinciden exactamente. Si queda más lejos que `margen` elementos, es un error.
    """
    b = _Buscador(mesh, points, bodies)
    lejos = b.lejos(margen)
    if lejos.any():
        p = ", ".join(f"{v:.4g}" for v in b.points[np.flatnonzero(lejos)[0]])
        raise ModelError(f"{int(lejos.sum())} point(s) lie outside the thermal mesh, for example ({p})")
    return b.evaluar(values)


def _volumenes(mesh, b):
    f, X = FORMAS[b.kind], mesh.nodes[b.con]
    return sum(np.linalg.det(np.einsum("eni,nj->eij", X, f.dN(p)[0])) * w for p, w in zip(*f.integracion))


def llevar(origen, values, destino):
    """Interpola un campo nodal a los nodos de otra malla de la misma geometría.

    Va cuerpo por cuerpo, porque dos que se tocan sin estar unidos pueden tener valores
    distintos en la misma cara. Los cuerpos se reconocen por el lugar que ocupan.
    """
    volumen_origen, volume, comun = {}, {}, {}
    for b in origen.bloques:
        volumen_origen[b.body] = volumen_origen.get(b.body, 0.0) + _volumenes(origen, b).sum()
    for b in destino.bloques:
        v = _volumenes(destino, b)
        volume[b.body] = volume.get(b.body, 0.0) + v.sum()
        lugar = _Buscador(origen, destino.nodes[b.con].mean(1)).bloque
        for i in np.unique(lugar[lugar >= 0]):
            clave = b.body, origen.bloques[i].body
            comun[clave] = comun.get(clave, 0.0) + v[lugar == i].sum()
    salida = np.empty(len(destino.nodes))
    for c in volume:
        nodes = np.unique(np.concatenate([b.con.ravel() for b in destino.bloques if b.body == c]))
        # Junto a una cara curva, unos pocos elementos caen en el cuerpo vecino: no cuentan.
        suyos = {o for (d, o), v in comun.items() if d == c and v > 0.1 * min(volume[c], volumen_origen[o])}
        buscador = _Buscador(origen, destino.nodes[nodes], suyos)
        lejos = buscador.lejos(0.5)
        salida[nodes] = buscador.evaluar(values)
        if lejos.any():
            salida[nodes[lejos]] = interpolar(origen, values, destino.nodes[nodes[lejos]])
    return salida
