"""Conducción de calor en sólidos 3D, en régimen permanente y transitorio.

Las ecuaciones son C dT/dt + K T = f. La convección suma a K y a f. Las propiedades y
las cargas pueden depender de la temperatura y del tiempo.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, splu
from scipy.spatial import cKDTree

from .errores import ErrorModelo, ErrorPrecision
from .formas import FORMAS
from .propiedades import Tabla
from .solidos import DIRECTO, _jacobiano, _lotes

TOLERANCIA = 1e-7  # cambio relativo de temperatura entre iteraciones
ITERACIONES = 60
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


def _por_lotes(malla):
    for b in malla.bloques:
        for s in _lotes(len(b.con)):
            yield FORMAS[b.tipo], b.cuerpo, b.con[s], malla.nodos[b.con[s]]


class _Red:
    """Matrices y calores de elemento de toda la malla.

    Guarda la geometría de los puntos de integración para no repetirla en cada iteración.
    """

    def __init__(self, malla, materiales):
        self.malla, self.materiales, self.n = malla, materiales, len(malla.nodos)
        numeros = sum(
            len(b.con) * (3 * b.con.shape[1] * len(FORMAS[b.tipo].integracion[1]) + len(FORMAS[b.tipo].regla_masa[1]))
            for b in malla.bloques
        )
        self._guardar = numeros * 8 <= MEMORIA
        self._geometria = None
        cols = [(np.repeat(c, c.shape[1], 1).ravel(), np.tile(c, (1, c.shape[1])).ravel()) for c in self._con()]
        claves = np.concatenate([f.astype(np.int64) * self.n + c for f, c in cols])
        unicas, self._lugar = np.unique(claves, return_inverse=True)
        self._indices = unicas % self.n
        self._inicio = np.searchsorted(unicas, np.arange(self.n + 1, dtype=np.int64) * self.n)

    def _con(self):
        return [con for _, _, con, _ in _por_lotes(self.malla)]

    def _lotes(self):
        """(material, conectividad, N, G, Nm, masa) de cada lote.

        G son las derivadas por la raíz del peso (elementos, puntos, 3, nodos); `masa`, el
        volumen de cada punto de la regla de capacidad.
        """
        if self._geometria is not None:
            yield from self._geometria
            return
        guardados = []
        for forma, cuerpo, con, X in _por_lotes(self.malla):
            G = []
            for p, w in zip(*forma.integracion):
                dN, det, _ = _jacobiano(X, forma.dN(p)[0])
                if det.min() <= 0:
                    raise ErrorModelo("la malla tiene elementos invertidos; prueba con otro tamaño de elemento")
                G.append(dN.transpose(0, 2, 1) * np.sqrt(det * w)[:, None, None])
            masa = [np.linalg.det(np.einsum("eni,nj->eij", X, forma.dN(p)[0])) * w for p, w in zip(*forma.regla_masa)]
            N, Nm = forma.N(forma.integracion[0]), forma.N(forma.regla_masa[0])
            lote = self.materiales[cuerpo], con, N, np.stack(G, 1), Nm, np.stack(masa, 1)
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
            B = (G * np.sqrt(m.conductividad(T[con] @ N.T))[..., None, None]).reshape(len(con), -1, con.shape[1])
            piezas.append(B.transpose(0, 2, 1) @ B)
        return self._matriz(piezas)

    def calor(self, T):
        """K(T) T sin formar la matriz."""
        piezas = []
        for m, con, N, G, _, _ in self._lotes():
            grad = np.einsum("epin,en->epi", G, T[con])
            piezas.append((con, np.einsum("epin,epi,ep->en", G, grad, m.conductividad(T[con] @ N.T), optimize=True)))
        return self._vector(piezas)

    def capacidad(self, T):
        """Matriz de capacidad a la temperatura T."""
        piezas = []
        for m, con, _, _, N, masa in self._lotes():
            NN = (N[:, :, None] * N[:, None, :]).reshape(len(N), -1)
            piezas.append((m.rho * m.calor_especifico(T[con] @ N.T) * masa) @ NN)
        return self._matriz(piezas)

    def almacenado(self, T0, T1):
        """Calor que guarda cada nodo al pasar de T0 a T1; conserva la energía aunque c dependa de T."""
        piezas = []
        for m, con, _, _, N, masa in self._lotes():
            a, b = T0[con] @ N.T, T1[con] @ N.T
            piezas.append((con, (m.rho * _secante(m.calor_especifico, a, b) * (b - a) * masa) @ N))
        return self._vector(piezas)


def _secante(c: Tabla, a, b):
    """Calor específico medio entre dos temperaturas."""
    if c.constante:
        return np.full_like(a, c.y[0])
    d = b - a
    chico = np.abs(d) < 1e-6 * (1 + np.abs(a))
    return np.where(chico, c((a + b) / 2), (c.integral(b) - c.integral(a)) / np.where(chico, 1.0, d))


def generacion(malla, q_por_cuerpo):
    """Calor nodal de una generación uniforme por volumen."""
    f = np.zeros(len(malla.nodos))
    for forma, cuerpo, con, X in _por_lotes(malla):
        q = q_por_cuerpo.get(cuerpo, 0.0)
        if q:
            for p, w in zip(*forma.regla_masa):
                N = forma.N(p)[0]
                np.add.at(f, con, (_jacobiano(X, forma.dN(p)[0])[1] * w * q)[:, None] * N)
    return f


def superficie(malla, caras):
    """(matriz de la integral de N Nᵀ, vector de la integral de N, área) sobre unas caras."""
    n = len(malla.nodos)
    f, piezas = np.zeros(n), []
    for tipo, con in caras:
        forma, X = FORMAS[tipo], malla.nodos[con]
        k = 0.0
        for p, w in zip(*forma.integracion):
            N = forma.N(p)[0]
            t = np.einsum("eni,nj->eij", X, forma.dN(p)[0])
            dA = np.linalg.norm(np.cross(t[..., 0], t[..., 1]), axis=1) * w
            k = k + np.einsum("e,n,m->enm", dA, N, N)
            np.add.at(f, con, dA[:, None] * N)
        piezas.append((con, k))
    return _suma(n, piezas), f, float(f.sum())


class Problema:
    """Reúne las cargas térmicas ya llevadas a la malla.

    Cada valor es un número o una función del tiempo.
    """

    def __init__(self, malla, materiales):
        self.malla, self.materiales = malla, materiales
        self.fijas = []  # (nodos, T)
        self.convecciones = []  # (matriz, vector, h, T ambiente)
        self.flujos = []  # (vector unitario, valor)
        for b in malla.bloques:
            if materiales[b.cuerpo].conductividad is None:
                raise ErrorModelo("falta la conductividad de un material")

    @property
    def lineal(self):
        return all(
            m.conductividad.constante and (m.calor_especifico is None or m.calor_especifico.constante)
            for m in self.materiales.values()
        )

    def en(self, t):
        """(nodos fijos, su temperatura, matriz de convección, cargas) en el instante t."""
        n = len(self.malla.nodos)
        fijo, valor = np.zeros(n, bool), np.zeros(n)
        for nodos, T in self.fijas:
            fijo[nodos], valor[nodos] = True, T(t)
        H, f = sp.csr_matrix((n, n)), np.zeros(n)
        for M, v, h, Ta in self.convecciones:
            ht = h(t)
            if ht < 0:
                raise ErrorModelo("h no puede ser negativo")
            H = H + M * ht
            f += v * (ht * Ta(t))
        for v, q in self.flujos:
            f += v * q(t)
        return fijo, valor, H, f


class _Lineal:
    """Resuelve sistemas con la misma matriz y nodos fijos."""

    def __init__(self, A, fijo):
        self.fijo, self.libre = fijo, np.flatnonzero(~fijo)
        self.A = A
        if not self.libre.size:
            return
        L = A[self.libre][:, self.libre]
        if len(self.libre) <= 2 * DIRECTO:
            lu = splu(
                L.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
            )
            self._resolver = lambda b, x0: lu.solve(b)
        else:
            import pyamg

            P = LinearOperator(L.shape, pyamg.smoothed_aggregation_solver(L).aspreconditioner().matvec)
            self._resolver = lambda b, x0: cg(L, b, x0=x0, rtol=1e-10, maxiter=500, M=P)[0]
        self.L = L

    def __call__(self, b, valor, T0):
        T = np.where(self.fijo, valor, 0.0)
        if self.libre.size:
            r = (b - self.A @ T)[self.libre]
            x = self._resolver(r, T0[self.libre])
            error = np.linalg.norm(self.L @ x - r)
            if not error <= 1e-6 * max(np.linalg.norm(r), np.finfo(float).tiny):
                raise ErrorPrecision("la solución térmica no converge; revisa las propiedades y sus unidades")
            T[self.libre] = x
        return T


def _newton(residuo, tangente, T, fijo, sistema=None):
    """Busca T con residuo(T) = 0 en los nodos libres; devuelve también el último sistema.

    Los nodos fijos ya deben tener su temperatura en T. La matriz se reutiliza mientras el
    residuo baje rápido. Si una matriz al día no lo baja, se acorta el avance.
    """
    cero, libre = np.zeros(len(T)), ~fijo
    if not libre.any():
        return T, sistema
    r = residuo(T)
    for _ in range(ITERACIONES):
        reciente = sistema is None
        if reciente:
            sistema = _Lineal(tangente(T), fijo)
        d = sistema(-r, cero, cero)
        escala = max(np.ptp(T), 1e-3 * np.abs(T).max(), 1e-9)
        norma, nueva = np.linalg.norm(r[libre]), T + d
        rn = residuo(nueva)
        nn = np.linalg.norm(rn[libre])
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
    raise ErrorPrecision(
        "las propiedades según la temperatura no convergen; usa pasos de tiempo menores o tablas más suaves"
    )


def _comprobar_sujecion(malla, fijo, H):
    """En régimen permanente cada pieza necesita una temperatura fija o convección."""
    n = len(malla.nodos)
    filas = np.concatenate([np.repeat(b.con[:, 0], b.con.shape[1]) for b in malla.bloques])
    cols = np.concatenate([b.con.ravel() for b in malla.bloques])
    nc, pieza = connected_components(sp.coo_matrix((np.ones(len(filas)), (filas, cols)), (n, n)), False)
    sujeta = np.zeros(nc, bool)
    sujeta[pieza[fijo | (H.diagonal() > 0)]] = True
    if not sujeta.all():
        suelta = pieza == np.flatnonzero(~sujeta)[0]
        cuerpo = next(b.cuerpo for b in malla.bloques if suelta[b.con[:, 0]].any())
        raise ErrorModelo(
            f"la temperatura del cuerpo {cuerpo} queda indeterminada: necesita una temperatura fija o "
            "convección, o unir sus caras con otro cuerpo"
        )


def permanente(pr: Problema):
    fijo, valor, H, f = pr.en(None)
    _comprobar_sujecion(pr.malla, fijo, H)
    n = len(pr.malla.nodos)
    # Empieza en la media de las temperaturas conocidas.
    conocidas = [*valor[fijo], *(Ta(None) for _, _, _, Ta in pr.convecciones)]
    T = np.full(n, np.mean(conocidas))

    red = _Red(pr.malla, pr.materiales)
    T = _Lineal(red.conduccion(T) + H, fijo)(f, valor, T)
    if not pr.lineal:
        T, _ = _newton(lambda T: red.calor(T) + H @ T - f, lambda T: red.conduccion(T) + H, T, fijo)
    r = np.where(fijo, red.calor(T) + H @ T - f, 0.0)
    return ResultadosTermicos(pr, np.array([0.0]), T[None], r[None], False)


def transitorio(pr: Problema, inicial, duracion, pasos, metodo="euler", guardar=1):
    if metodo not in ("euler", "crank-nicolson"):
        raise ErrorModelo('metodo debe ser "euler" o "crank-nicolson"')
    for b in pr.malla.bloques:
        m = pr.materiales[b.cuerpo]
        if m.calor_especifico is None or not m.rho > 0:
            raise ErrorModelo("el régimen transitorio necesita la densidad y el calor específico de cada material")
    th = 1.0 if metodo == "euler" else 0.5
    tiempos = np.linspace(0, duracion, pasos + 1)
    dt = duracion / pasos
    T = np.array(inicial, float)
    lineal, red = pr.lineal, _Red(pr.malla, pr.materiales)
    _, _, H0, f0 = pr.en(0.0)
    if lineal:
        K, C = red.conduccion(T), red.capacidad(T)
    guardados = {0: (T.copy(), np.zeros(len(T)))}
    sistema, clave = None, None

    for i in range(1, pasos + 1):
        fijo, valor, H, f = pr.en(tiempos[i])
        T0 = T
        explicito = (1 - th) * (f0 - red.calor(T0) - H0 @ T0) if th < 1 else 0.0
        carga = th * f + explicito
        nueva = tuple(h(tiempos[i]) for _, _, h, _ in pr.convecciones)
        if nueva != clave:  # la matriz anterior solo sirve si no cambia h
            sistema, clave = None, nueva

        if lineal:
            sistema = sistema or _Lineal(C / dt + th * (K + H), fijo)
            T = sistema(C @ T0 / dt + carga, valor, T0)
        else:
            T, sistema = _newton(
                lambda T, T0=T0, H=H, carga=carga: (
                    red.almacenado(T0, T) / dt + th * (red.calor(T) + H @ T) - carga
                ),
                lambda T, H=H: red.capacidad(T) / dt + th * (red.conduccion(T) + H),
                np.where(fijo, valor, T0),
                fijo,
                sistema,
            )
        if i % guardar == 0 or i == pasos:
            # Calor medio del paso que entra por los nodos de temperatura fija.
            r = red.almacenado(T0, T) / dt + th * (red.calor(T) + H @ T) - carga
            guardados[i] = (T.copy(), np.where(fijo, r, 0.0))
        H0, f0 = H, f
    orden = sorted(guardados)
    return ResultadosTermicos(
        pr, tiempos[orden], np.array([guardados[i][0] for i in orden]), np.array([guardados[i][1] for i in orden]), True
    )


class ResultadosTermicos:
    """Temperaturas y flujos de calor. En régimen permanente hay un solo instante."""

    def __init__(self, problema, tiempos, T, calor_nodal, es_transitorio):
        self.malla, self.materiales = problema.malla, problema.materiales
        self.tiempos, self.T, self.calor_nodal = tiempos, T, calor_nodal
        self.es_transitorio = es_transitorio
        self._problema = problema

    def temperatura(self, tiempo=None):
        """Temperatura de cada nodo. Interpola entre los instantes guardados; sin tiempo, el último."""
        if tiempo is None:
            return self.T[-1].copy()
        if not self.es_transitorio:
            raise ErrorModelo("un resultado permanente no lleva tiempo")
        if not self.tiempos[0] <= tiempo <= self.tiempos[-1] * (1 + 1e-12):
            raise ErrorModelo(f"el tiempo debe estar entre 0 y {self.tiempos[-1]:g}")
        i = int(np.clip(np.searchsorted(self.tiempos, tiempo), 1, len(self.tiempos) - 1))
        a, b = self.tiempos[i - 1], self.tiempos[i]
        s = min((tiempo - a) / (b - a), 1.0)
        return (1 - s) * self.T[i - 1] + s * self.T[i]

    def flujo(self, tiempo=None):
        """Flujo de calor en cada nodo (nodos, 3), promediado entre elementos del mismo material."""
        T, n = self.temperatura(tiempo), len(self.malla.nodos)
        salida, mayor = np.zeros((n, 3)), np.full(n, -1.0)
        por_material = {}
        for forma, cuerpo, con, X in _por_lotes(self.malla):
            m = self.materiales[cuerpo]
            q = []
            for p in forma.muestreo[0]:
                k = m.conductividad(T[con] @ forma.N(p)[0])
                q.append(-k[:, None] * np.einsum("eni,en->ei", _jacobiano(X, forma.dN(p)[0])[0], T[con]))
            suma, veces = por_material.setdefault(m, (np.zeros((n, 3)), np.zeros(n)))
            np.add.at(suma, con, np.einsum("np,pei->eni", forma.extrapolacion, np.array(q)))
            np.add.at(veces, con, 1)
        for suma, veces in por_material.values():
            hay = veces > 0
            suma[hay] /= veces[hay, None]
            norma = np.where(hay, np.linalg.norm(suma, axis=1), -2.0)
            cambia = norma > mayor
            salida[cambia], mayor[cambia] = suma[cambia], norma[cambia]
        return salida

    def campo(self, nombre="T", tiempo=None):
        """Un valor por nodo: T, qx, qy, qz o q (magnitud del flujo)."""
        if nombre == "T":
            return self.temperatura(tiempo)
        if nombre in ("qx", "qy", "qz"):
            return self.flujo(tiempo)[:, "xyz".index(nombre[1])]
        if nombre == "q":
            return np.linalg.norm(self.flujo(tiempo), axis=1)
        raise ErrorModelo(f"resultado desconocido: {nombre!r}")

    def nodo_cercano(self, punto):
        return int(np.linalg.norm(self.malla.nodos - np.asarray(punto, float), axis=1).argmin())

    def en(self, punto, tiempo=None):
        """Temperatura en cualquier punto del sólido."""
        return float(interpolar(self.malla, self.temperatura(tiempo), np.array([punto], float))[0])

    def historia(self, punto):
        """(tiempos, temperaturas) en un punto."""
        return self.tiempos.copy(), interpolar(self.malla, self.T.T, np.array([punto], float))[0]

    def maximo(self, nombre="T", tiempo=None):
        """(valor, punto) donde el resultado es mayor."""
        c = self.campo(nombre, tiempo)
        i = int(c.argmax())
        return float(c[i]), self.malla.nodos[i].copy()

    def resumen(self):
        lineas = [f"Malla: {self.malla.elementos} elementos, {len(self.malla.nodos)} nodos"]
        if self.es_transitorio:
            lineas.append(f"Tiempo final: {self.tiempos[-1]:g} ({len(self.tiempos)} instantes guardados)")
        T = self.T[-1]
        lineas.append(f"Temperatura: de {T.min():.5g} a {T.max():.5g}")
        if self.es_transitorio:
            i = np.unravel_index(self.T.argmax(), self.T.shape)
            lineas.append(f"Máxima en todo el proceso: {self.T.max():.5g}, en t = {self.tiempos[i[0]]:g}")
        lineas.append(f"Calor neto por las temperaturas fijas: {self.calor_nodal[-1].sum():.5g}")
        return "\n".join(lineas)

    def guardar_vtk(self, archivo, tiempo=None):
        """Escribe la malla, la temperatura y el flujo para abrirlos en ParaView."""
        T, q = self.temperatura(tiempo), self.flujo(tiempo)
        with open(archivo, "w", encoding="ascii") as a:
            self.malla.escribir_vtk(a)
            a.write(f"POINT_DATA {len(T)}\nSCALARS temperatura double 1\nLOOKUP_TABLE default\n")
            np.savetxt(a, T, "%.10g")
            a.write("VECTORS flujo double\n")
            np.savetxt(a, q, "%.10g")


# ---- paso de una malla a otra --------------------------------------------------
def _dentro(tipo, xi):
    """Cuánto se sale un punto natural del elemento; cero o negativo es dentro."""
    x, y, z = np.moveaxis(xi, -1, 0)
    if tipo.startswith("tet"):
        return np.maximum.reduce([-x, -y, -z, x + y + z - 1])
    if tipo.startswith("hex"):
        return np.abs(xi).max(-1) - 1
    return np.maximum.reduce([-x, -y, x + y - 1, (np.abs(z) - 1) / 2])


def _recortar(tipo, xi):
    """Lleva un punto natural al elemento, cerca de donde estaba."""
    if tipo.startswith("hex"):
        return np.clip(xi, -1, 1)
    n = 3 if tipo.startswith("tet") else 2
    b = np.maximum(xi[..., :n], 0)
    b = b / np.maximum(b.sum(-1, keepdims=True), 1)
    return b if n == 3 else np.concatenate([b, np.clip(xi[..., 2:], -1, 1)], -1)


def interpolar(malla, valores, puntos, cuerpos=None, candidatos=24):
    """Evalúa un campo nodal en otros puntos con las funciones de forma de la malla.

    Un punto apenas fuera toma el valor del borde: pasa en superficies curvas, donde dos
    mallas no coinciden exactamente. Si queda más lejos que medio elemento, es un error.
    """
    puntos = np.asarray(puntos, float)
    bloques = [b for b in malla.bloques if cuerpos is None or b.cuerpo in cuerpos]
    forma_valor = valores.shape[1:]
    salida = np.full((len(puntos), *forma_valor), np.nan)
    distancia = np.full(len(puntos), np.inf)
    talla = np.ones(len(puntos))
    for b in bloques:
        f = FORMAS[b.tipo]
        esquinas = malla.nodos[b.con[:, : len(f.esquinas)]]
        centro = esquinas.mean(1)
        radio = np.linalg.norm(esquinas - centro[:, None], axis=2).max(1)
        k = min(candidatos, len(centro))
        _, vecinos = cKDTree(centro).query(puntos, k)
        vecinos = vecinos.reshape(len(puntos), k)
        for j in range(k):
            falta = np.flatnonzero(distancia > 1e-9 * talla)
            if not falta.size:
                break
            e, x = vecinos[falta, j], puntos[falta]
            cerca = np.linalg.norm(x - centro[e], axis=1) <= 2.5 * radio[e]
            falta, e, x = falta[cerca], e[cerca], x[cerca]
            if not falta.size:
                continue
            X = malla.nodos[b.con[e]]
            xi = np.tile(f.puntos.mean(0), (len(e), 1))
            for _ in range(12):
                N, dN = f.N(xi), f.dN(xi)
                r = x - np.einsum("en,eni->ei", N, X)
                J = np.einsum("eni,enj->eij", X, dN)
                malo = np.abs(np.linalg.det(J)) < 1e-12 * radio[e] ** 3
                J[malo] = np.eye(3) * radio[e[malo], None, None]
                paso = np.linalg.solve(J, r[..., None])[..., 0]
                xi = np.clip(xi + paso, -3, 3)
                if np.abs(paso).max() < 1e-12:
                    break
            fuera = _dentro(b.tipo, xi) > 1e-10
            xi[fuera] = _recortar(b.tipo, xi[fuera])
            N = f.N(xi)
            d = np.linalg.norm(x - np.einsum("en,eni->ei", N, X), axis=1)
            mejor = d < distancia[falta]
            i = falta[mejor]
            distancia[i], talla[i] = d[mejor], radio[e[mejor]]
            salida[i] = np.einsum("en,en...->e...", N[mejor], valores[b.con[e[mejor]]])
    lejos = ~(distancia <= 0.5 * talla)
    if lejos.any():
        p = ", ".join(f"{v:.4g}" for v in puntos[np.flatnonzero(lejos)[0]])
        raise ErrorModelo(f"{int(lejos.sum())} punto(s) quedan fuera de la malla térmica, por ejemplo ({p})")
    return salida
