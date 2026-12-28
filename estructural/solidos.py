"""Rigidez, solución y resultados de sólidos 3D en elasticidad lineal.

Los esfuerzos y deformaciones van en el orden xx, yy, zz, xy, yz, zx.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, splu

from .errores import ErrorModelo, ErrorPrecision, Mecanismo
from .formas import FORMAS
from .informe import Avance, informar
from .malla import Malla
from .propiedades import MaterialSolido  # noqa: F401  (se usa desde fuera)

LOTE = 4000  # elementos por lote, para acotar la memoria
DIRECTO = 30_000  # con más incógnitas conviene el método iterativo
FORMULACIONES = ("mejorada", "bbar", "completa")


# ---- elementos ---------------------------------------------------------------
def _b(dN):
    """Matriz B (elementos, 6, 3n) a partir de las derivadas (elementos, n, 3)."""
    ne, n, _ = dN.shape
    x, y, z = dN[..., 0], dN[..., 1], dN[..., 2]
    B = np.zeros((ne, 6, 3 * n))
    B[:, 0, 0::3] = B[:, 3, 1::3] = B[:, 5, 2::3] = x
    B[:, 1, 1::3] = B[:, 3, 0::3] = B[:, 4, 2::3] = y
    B[:, 2, 2::3] = B[:, 4, 1::3] = B[:, 5, 0::3] = z
    return B


def _jacobiano(X, dN):
    """Derivadas globales y determinante para un punto natural."""
    J = np.einsum("eni,nj->eij", X, dN)
    det = np.linalg.det(J)
    return np.einsum("nj,eji->eni", dN, np.linalg.inv(J)), det, J


def _modos_internos(X, forma, p, det):
    """B de los nueve modos internos de Wilson-Taylor para el hexaedro de 8 nodos."""
    _, det0, J0 = _jacobiano(X, forma.dN(np.zeros((1, 3)))[0])
    G = np.einsum("nj,eji->eni", np.diag(-2 * p), np.linalg.inv(J0))
    return _b(G * (det0 / det)[:, None, None])


def _dilatacion_media(X, forma, puntos, pesos):
    total, vol = 0.0, 0.0
    for p, w in zip(puntos, pesos):
        dN, det, _ = _jacobiano(X, forma.dN(p)[0])
        total = total + dN * (det * w)[:, None, None]
        vol = vol + det * w
    return total / vol[:, None, None]


def _bbar(B, dN, media):
    d = (media - dN).reshape(len(dN), 1, -1) / 3
    B = B.copy()
    B[:, :3] += d
    return B


class _Calculo:
    """Recorre los puntos de integración de un lote de elementos."""

    def __init__(self, forma, X, material, formulacion, T=None, T0=0.0):
        self.forma, self.X, self.material = forma, X, material
        self.T, self.T0 = T, T0  # temperatura de los nodos (elementos, nodos) y sin esfuerzos
        self.formulacion = formulacion if forma.nombre == "hex8" else "completa"
        self.media = None
        if self.formulacion == "bbar":
            if T is not None:
                # La dilatación del elemento es constante, y la térmica debe serlo también: si no,
                # aparecen presiones falsas que crecen sin límite cuando nu se acerca a 0.5.
                N = forma.N(forma.integracion[0])
                V = np.stack([_jacobiano(X, forma.dN(p)[0])[1] * w for p, w in zip(*forma.integracion)], 1)
                media = ((T @ N.T) * V).sum(1) / V.sum(1)
                self.T = np.repeat(media[:, None], T.shape[1], 1)
            self.media = _dilatacion_media(X, forma, *forma.integracion)

    def B(self, p):
        """(B, B de los modos internos o None, determinante)."""
        dN, det, _ = _jacobiano(self.X, self.forma.dN(p)[0])
        B = _b(dN)
        if self.formulacion == "bbar":
            return _bbar(B, dN, self.media), None, det
        if self.formulacion == "mejorada":
            return B, _modos_internos(self.X, self.forma, p, det), det
        return B, None, det

    def constitutiva(self, p):
        """(D, esfuerzo térmico D·e o None) en un punto natural."""
        if self.T is None:
            return self.material.D(), None
        T = self.T @ self.forma.N(p)[0]
        D = self.material.D(T)
        e = self.material.deformacion_termica(T, self.T0)
        return D, e[:, None] * D[..., :3].sum(-1)

    def rigidez(self):
        """(K, fuerza térmica, S, s): los modos internos valen S u + s, o None si no hay."""
        n = 3 * len(self.forma.puntos)
        ne = len(self.X)
        interna = self.formulacion == "mejorada"
        K = np.zeros((ne, n, n))
        Kua, Kaa = np.zeros((ne, n, 9)), np.zeros((ne, 9, 9))
        f, fa = np.zeros((ne, n)), np.zeros((ne, 9))
        for p, w in zip(*self.forma.integracion):
            B, Ba, det = self.B(p)
            if det.min() <= 0:
                raise ErrorModelo(
                    "la malla tiene elementos invertidos o aplastados; prueba con otro tamaño de elemento"
                )
            D, st = self.constitutiva(p)
            DB = (D @ B) * (det * w)[:, None, None]
            K += B.transpose(0, 2, 1) @ DB
            if st is not None:
                st = st * (det * w)[:, None]
                f += np.einsum("eji,ej->ei", B, st)
                if interna:
                    fa += np.einsum("eji,ej->ei", Ba, st)
            if interna:
                DBa = (D @ Ba) * (det * w)[:, None, None]
                Kua += B.transpose(0, 2, 1) @ DBa
                Kaa += Ba.transpose(0, 2, 1) @ DBa
        if not interna:
            return K, f, None, None
        S = -np.linalg.solve(Kaa, Kua.transpose(0, 2, 1))
        s = np.linalg.solve(Kaa, fa[..., None])[..., 0]
        return K + Kua @ S, f - np.einsum("eij,ej->ei", Kua, s), S, s

    def esfuerzos(self, u):
        """Esfuerzos en los nodos de cada elemento, (elementos, nodos, 6)."""
        a = None
        if self.formulacion == "mejorada":
            _, _, S, s0 = self.rigidez()
            a = np.einsum("eij,ej->ei", S, u) + s0
        s = []
        for p in self.forma.muestreo[0]:
            B, Ba, _ = self.B(p)
            eps = np.einsum("eij,ej->ei", B, u)
            if a is not None:
                eps += np.einsum("eij,ej->ei", Ba, a)
            D, st = self.constitutiva(p)
            s.append((D @ eps[..., None])[..., 0] - (0 if st is None else st))
        return np.einsum("np,pec->enc", self.forma.extrapolacion, np.array(s))


def _lotes(n):
    return (slice(i, min(i + LOTE, n)) for i in range(0, n, LOTE))


def _gdl(con):
    return (3 * con[..., None] + np.arange(3)).reshape(len(con), -1)


def ensamblar(malla, materiales, formulacion="mejorada", aceleracion=(0, 0, 0), T=None, T0=0.0):
    """Rigidez global y fuerzas de cuerpo y térmicas (n, 3)."""
    n = 3 * len(malla.nodos)
    K, f = sp.csr_matrix((n, n)), np.zeros((len(malla.nodos), 3))
    g = np.asarray(aceleracion, float)
    for b in malla.bloques:
        forma, m = FORMAS[b.tipo], materiales[b.cuerpo]
        for s in _lotes(len(b.con)):
            con = b.con[s]
            c = _Calculo(forma, malla.nodos[con], m, formulacion, None if T is None else T[con], T0)
            k, ft, _, _ = c.rigidez()
            gdl, nn = _gdl(con), k.shape[1]
            K = K + sp.coo_matrix(
                (k.ravel(), (np.repeat(gdl, nn, 1).ravel(), np.tile(gdl, (1, nn)).ravel())), (n, n)
            ).tocsr()
            if T is not None:
                np.add.at(f, con, ft.reshape(*con.shape, 3))
            if m.rho and g.any():
                np.add.at(f, con, volumen_nodal(forma, c.X)[..., None] * m.rho * g)
    return (K + K.T) / 2, f


def volumen_nodal(forma, X):
    """Integral de cada función de forma en cada elemento, (elementos, nodos)."""
    v = 0.0
    for p, w in zip(*forma.regla_masa):
        v = v + _jacobiano(X, forma.dN(p)[0])[1][:, None] * w * forma.N(p)[0]
    return v


# ---- cargas de superficie ------------------------------------------------------
def integrar_caras(malla, caras, campo=None):
    """Integra sobre una lista de (tipo, con).

    `campo(x, normal)` devuelve la tracción (puntos, 3). Entrega (fuerzas nodales, área,
    centroide). La normal sigue la orientación de cada cara.
    """
    f, area, momento = np.zeros((len(malla.nodos), 3)), 0.0, np.zeros(3)
    for tipo, con in caras:
        forma, X = FORMAS[tipo], malla.nodos[con]
        for p, w in zip(*forma.integracion):
            N, dN = forma.N(p)[0], forma.dN(p)[0]
            t = np.einsum("eni,nj->eij", X, dN)
            n = np.cross(t[..., 0], t[..., 1])
            dA = np.linalg.norm(n, axis=1)
            x = np.einsum("eni,n->ei", X, N)
            area += (dA * w).sum()
            momento += (dA * w) @ x
            if campo is not None:
                q = np.broadcast_to(np.asarray(campo(x, n / dA[:, None]), float), x.shape)
                np.add.at(f, con, (q * (dA * w)[:, None])[:, None, :] * N[None, :, None])
    return f, area, momento / area if area else momento


def orientar_hacia_afuera(malla, caras):
    """Invierte las caras cuya normal apunta hacia el elemento que las contiene."""
    claves, _, centros = malla.caras_de_elementos()
    orden = np.lexsort(claves.T[::-1])
    unicas, primero, veces = np.unique(claves[orden], axis=0, return_index=True, return_counts=True)
    salida = []
    giro = {"tri3": [0, 2, 1], "tri6": [0, 2, 1, 5, 4, 3], "cua4": [0, 3, 2, 1], "cua8": [0, 3, 2, 1, 7, 6, 5, 4]}
    vista = _como_registro(unicas)
    for tipo, con in caras:
        ne = len(FORMAS[tipo].esquinas)
        k = np.sort(con[:, :ne], axis=1)
        if ne == 3:
            k = np.hstack([np.full((len(k), 1), -1), k])
        pos = np.searchsorted(vista, _como_registro(k))
        pos = np.minimum(pos, len(unicas) - 1)
        if not (unicas[pos] == k).all():
            raise ErrorModelo("una cara cargada no pertenece a ningún elemento")
        if (veces[pos] > 1).any():
            raise ErrorModelo("la presión no se puede aplicar en una cara interior, entre dos cuerpos")
        X = malla.nodos[con[:, :ne]]
        n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        adentro = np.einsum("ei,ei->e", n, X.mean(1) - centros[orden][primero[pos]]) < 0
        con = con.copy()
        con[adentro] = con[adentro][:, giro[tipo]]
        salida.append((tipo, con))
    return salida


def _como_registro(a):
    a = np.ascontiguousarray(a, dtype=np.int64)
    return a.view([(f"c{i}", np.int64) for i in range(a.shape[1])]).ravel()


# ---- restricciones -------------------------------------------------------------
class Restricciones:
    """Condiciones d · u = v por nodo, con cualquier dirección d."""

    # Dos direcciones que difieren menos que esto cuentan como la misma. Pasa en la
    # unión de dos caras curvas, donde sus normales casi coinciden.
    PARALELAS = np.sin(np.radians(5))

    def __init__(self, n):
        self.n = n
        self.filas = {}

    def agregar(self, nodos, direcciones, valor=0.0):
        nodos = np.asarray(nodos, int)
        d = np.broadcast_to(np.asarray(direcciones, float), (len(nodos), 3))
        v = np.broadcast_to(np.asarray(valor, float), len(nodos))
        norma = np.linalg.norm(d, axis=1)
        for i, di, vi, ni in zip(nodos.tolist(), d, v.tolist(), norma.tolist()):
            if ni < 1e-9:  # por ejemplo, la punta de un cono no tiene normal
                continue
            di, vi = di / ni, vi / ni
            self.filas.setdefault(i, []).append((di, vi))

    def base(self):
        """(Q, fijo, valor): ejes por nodo (n, 3, 3) por columnas y qué ejes están fijos."""
        Q = np.tile(np.eye(3), (self.n, 1, 1))
        fijo, valor = np.zeros((self.n, 3), bool), np.zeros((self.n, 3))
        for i, filas in self.filas.items():
            q, vq = [], []
            for d, v in filas:
                c = [float(d @ e) for e in q]
                r = d - sum((ci * e for ci, e in zip(c, q)), np.zeros(3))
                resto = v - sum(ci * vi for ci, vi in zip(c, vq))
                norma = np.linalg.norm(r)
                if norma < self.PARALELAS:
                    escala = max(abs(v), *(abs(ci * vi) for ci, vi in zip(c, vq)))
                    if abs(resto) > (1e-6 + 2 * norma) * escala:
                        raise ErrorModelo(
                            f"dos apoyos piden desplazamientos distintos en el nodo {i + 1}"
                        )
                    continue
                q.append(r / norma)
                vq.append(resto / norma)
            m = len(q)
            if m < 3:
                # Completa la base con las direcciones libres.
                U = np.linalg.svd(np.array(q), full_matrices=True)[2]
                q += list(U[m:])
            Q[i] = np.array(q).T
            fijo[i, :m] = True
            valor[i, :m] = vq
        return Q, fijo, valor


def comprobar_apoyos(malla, Q, fijo):
    """Busca movimientos de cuerpo rígido que los apoyos no impiden.

    Los elementos unidos por caras forman piezas rígidas. Las piezas que solo
    comparten nodos sueltos o aristas pueden girar entre sí, y también se revisa.
    """
    claves, dueno, _ = malla.caras_de_elementos()
    vista = _como_registro(claves)
    orden = np.argsort(vista, kind="stable")
    igual = np.flatnonzero(vista[orden][1:] == vista[orden][:-1])
    a, b = dueno[orden[igual]], dueno[orden[igual + 1]]
    ne = malla.elementos
    nc, pieza = connected_components(sp.coo_matrix((np.ones(len(a)), (a, b)), (ne, ne)), False)

    centro = malla.nodos.mean(0)
    X = (malla.nodos - centro) / malla.tamano()
    pares, inicio = [], 0
    for bl in malla.bloques:
        p = np.repeat(pieza[inicio : inicio + len(bl.con)], bl.con.shape[1])
        pares.append(np.unique(np.column_stack([bl.con.ravel(), p]), axis=0))
        inicio += len(bl.con)
    pares = np.unique(np.vstack(pares), axis=0)
    nodo, pz = pares.T

    def filas(nodos):
        """Desplazamiento de cada nodo por los 6 movimientos rígidos, (n, 3, 6)."""
        x, y, z = X[nodos].T
        o, u = np.zeros_like(x), np.ones_like(x)
        return np.array(
            [[u, o, o, o, z, -y], [o, u, o, -z, o, x], [o, o, u, y, -x, o]]
        ).transpose(2, 0, 1)

    G = np.zeros((6 * nc, 6 * nc))
    primero = np.r_[True, nodo[1:] != nodo[:-1]]
    F = filas(nodo[primero])
    A = np.einsum("nji,njk->nik", Q[nodo[primero]], F) * fijo[nodo[primero]][..., None]
    np.add.at(
        G.reshape(nc, 6, nc, 6).transpose(0, 2, 1, 3),
        (pz[primero], pz[primero]),
        np.einsum("nij,nik->njk", A, A),
    )
    # Nodos que comparten dos piezas: ambas se mueven igual ahí.
    for i in np.flatnonzero(~primero):
        f = filas(nodo[[i]])[0]
        d = np.zeros((3, 6 * nc))
        d[:, 6 * pz[i - 1] : 6 * pz[i - 1] + 6] = f
        d[:, 6 * pz[i] : 6 * pz[i] + 6] -= f
        G += d.T @ d
    w, V = np.linalg.eigh(G)
    if w[0] > 1e-13 * max(w[-1], 1e-300):
        return
    v = V[:, 0].reshape(nc, 6)
    p = int(np.abs(v).max(1).argmax())
    cuerpos = np.concatenate([np.full(len(b.con), b.cuerpo) for b in malla.bloques])
    cuerpo = int(cuerpos[np.flatnonzero(pieza == p)[0]])
    nulos = int((w <= 1e-13 * max(w[-1], 1e-300)).sum())
    raise Mecanismo(
        f"los apoyos dejan {nulos} movimiento(s) libre(s): el cuerpo {cuerpo} se puede desplazar o girar "
        "sin deformarse. Agrega apoyos, o une sus caras con las de otro cuerpo (unir_caras)"
    )


# ---- sistema de ecuaciones -------------------------------------------------------
def _directo(K):
    lu = splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    return lu.solve


def _iterativo(K, modos):
    import pyamg

    ml = pyamg.smoothed_aggregation_solver(
        K.tobsr((3, 3)), B=modos, strength=("symmetric", {"theta": 0.0}), max_coarse=300
    )
    M = ml.aspreconditioner(cycle="V")
    P = LinearOperator(K.shape, M.matvec)
    avance = Avance()

    def resolver(b):
        vueltas, total = [0], np.linalg.norm(b)

        def aviso(x):
            vueltas[0] += 1
            avance(lambda: f"  Iteración {vueltas[0]}: error {np.linalg.norm(b - K @ x) / total:.1e}")

        return cg(K, b, rtol=1e-8, maxiter=300, M=P, callback=aviso)[0]

    return resolver


def _refinar(K, b, resolver):
    """Resuelve y corrige con el residuo. Devuelve (x, error relativo estimado).

    El tamaño de la última corrección mide el error de x mejor que el residuo, que en
    piezas esbeltas parece grande aunque la solución sea buena.
    """
    x, error = resolver(b), np.inf
    for _ in range(4):
        r = b - K @ x
        if not np.isfinite(r).all():
            return x, np.inf
        dx = resolver(r) if r.any() else r
        nuevo = np.linalg.norm(dx) / max(np.linalg.norm(x), 1e-300)
        if not nuevo < error:
            break
        x, error = x + dx, nuevo
        if error < 1e-9:
            break
    return x, error


def resolver(malla, materiales, restricciones, fuerzas, aceleracion=(0, 0, 0), formulacion="mejorada", metodo="auto",
             T=None, T0=0.0):
    """Resuelve K u = f y devuelve `ResultadosSolido`."""
    if formulacion not in FORMULACIONES:
        raise ErrorModelo(f"formulacion debe ser una de {', '.join(FORMULACIONES)}")
    if metodo not in ("auto", "directo", "iterativo"):
        raise ErrorModelo('metodo debe ser "auto", "directo" o "iterativo"')
    n = len(malla.nodos)
    Q, fijo, valor = restricciones.base()
    comprobar_apoyos(malla, Q, fijo)
    informar(f"Rigidez: {malla.elementos} elementos, {3 * n} incógnitas, {int(fijo.sum())} fijas")
    K, f = ensamblar(malla, materiales, formulacion, aceleracion, T, T0)
    f = f + fuerzas

    ejes = sp.bsr_matrix((Q, np.arange(n), np.arange(n + 1)), (3 * n, 3 * n)).tocsr()
    Kq = (ejes.T @ K @ ejes).tocsr()
    fq = ejes.T @ f.ravel()
    fijo, u = fijo.ravel(), valor.ravel().copy()
    # Las incógnitas fijas quedan como ecuaciones u = 0, para conservar los bloques 3x3.
    escala = K.diagonal().mean()
    libre = sp.diags((~fijo).astype(float))
    b = np.where(fijo, 0.0, fq - Kq @ u)
    Ks = (libre @ Kq @ libre + sp.diags(np.where(fijo, escala, 0.0))).tocsr()
    if np.any(b):
        error = np.inf
        if metodo == "iterativo" or (metodo == "auto" and 3 * n > DIRECTO):
            c = malla.nodos - malla.nodos.mean(0)
            c = c / malla.tamano()
            R = np.zeros((n, 3, 6))
            R[:, [0, 1, 2], [0, 1, 2]] = 1
            R[:, 0, 4], R[:, 0, 5], R[:, 1, 3] = c[:, 2], -c[:, 1], -c[:, 2]
            R[:, 1, 5], R[:, 2, 3], R[:, 2, 4] = c[:, 0], c[:, 1], -c[:, 0]
            informar("Solución por gradiente conjugado con multimalla")
            modos = (Q.transpose(0, 2, 1) @ R).reshape(-1, 6) * ~fijo[:, None]
            x, error = _refinar(Ks, b, _iterativo(Ks, modos))
        if metodo == "directo" or (metodo == "auto" and not error < 1e-6):
            informar("Solución directa (LU)")
            x, error = _refinar(Ks, b, _directo(Ks))
        if not error < 1e-4:
            raise ErrorPrecision(
                f"la solución no converge (error relativo estimado {error:.1e}). Suele pasar con piezas "
                "muy esbeltas o rigideces muy distintas; revisa también las unidades"
            )
        informar(f"Solución lista: error estimado {error:.1e}")
        u = u + np.where(fijo, 0.0, x)
    r = np.where(fijo, Kq @ u - fq, 0.0)
    return ResultadosSolido(
        malla, materiales, (ejes @ u).reshape(-1, 3), (ejes @ r).reshape(-1, 3), f, formulacion, T, T0
    )


# ---- resultados ------------------------------------------------------------------
def von_mises(s):
    s = np.asarray(s)
    x, y, z, xy, yz, zx = np.moveaxis(s, -1, 0)
    return np.sqrt(((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2) / 2 + 3 * (xy**2 + yz**2 + zx**2))


def principales(s):
    """Esfuerzos principales, de mayor a menor."""
    s = np.asarray(s)
    m = s[..., [0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(*s.shape[:-1], 3, 3)
    malos = ~np.isfinite(m).all((-1, -2))
    w = np.linalg.eigvalsh(np.where(malos[..., None, None], 0.0, m))[..., ::-1]
    return np.where(malos[..., None], np.nan, w)


COMPONENTES = {"sx": 0, "sy": 1, "sz": 2, "sxy": 3, "syz": 4, "szx": 5}


class ResultadosSolido:
    """Desplazamientos, reacciones y esfuerzos de un sólido resuelto."""

    def __init__(self, malla: Malla, materiales, u, reacciones, fuerzas, formulacion, T=None, T0=0.0):
        self.malla, self.materiales = malla, materiales
        self.u, self.reacciones, self.fuerzas = u, reacciones, fuerzas
        self._formulacion = formulacion
        self.T, self.T0 = T, T0
        self._esfuerzos = None

    @property
    def esfuerzos_elemento(self):
        """Lista con un arreglo (elementos, nodos, 6) por bloque, sin promediar."""
        if self._esfuerzos is None:
            self._esfuerzos = []
            for b in self.malla.bloques:
                partes = []
                for s in _lotes(len(b.con)):
                    con = b.con[s]
                    T = None if self.T is None else self.T[con]
                    c = _Calculo(
                        FORMAS[b.tipo], self.malla.nodos[con], self.materiales[b.cuerpo], self._formulacion, T, self.T0
                    )
                    partes.append(c.esfuerzos(self.u[con].reshape(len(con), -1)))
                self._esfuerzos.append(np.concatenate(partes))
        return self._esfuerzos

    def esfuerzo(self, cuerpos=None):
        """Esfuerzo promediado en cada nodo, (nodos, 6).

        Solo promedia entre elementos del mismo material. En la frontera entre dos
        materiales queda el lado con mayor von Mises. Con `cuerpos` usa solo esos
        cuerpos, y los demás nodos quedan en NaN.
        """
        n = len(self.malla.nodos)
        salida, mayor = np.full((n, 6), np.nan), np.full(n, -1.0)
        usados = [
            (b, s)
            for b, s in zip(self.malla.bloques, self.esfuerzos_elemento)
            if cuerpos is None or b.cuerpo in cuerpos
        ]
        for m in dict.fromkeys(self.materiales[b.cuerpo] for b, _ in usados):
            suma, veces = np.zeros((n, 6)), np.zeros(n)
            for b, s in usados:
                if self.materiales[b.cuerpo] == m:
                    np.add.at(suma, b.con, s)
                    np.add.at(veces, b.con, 1)
            hay = veces > 0
            suma[hay] /= veces[hay, None]
            vm = np.where(hay, von_mises(suma), -2.0)
            cambia = vm > mayor
            salida[cambia], mayor[cambia] = suma[cambia], vm[cambia]
        return salida

    def campo(self, nombre, cuerpos=None):
        """Un valor por nodo: ux uy uz u T, sx sy sz sxy syz szx, vm, s1 s2 s3."""
        if nombre in ("ux", "uy", "uz"):
            return self.u[:, "xyz".index(nombre[1])].copy()
        if nombre == "T":
            if self.T is None:
                raise ErrorModelo("el modelo se resolvió sin temperaturas")
            return self.T.copy()
        if nombre == "u":
            return np.linalg.norm(self.u, axis=1)
        s = self.esfuerzo(cuerpos)
        if nombre in COMPONENTES:
            return s[:, COMPONENTES[nombre]]
        if nombre == "vm":
            return von_mises(s)
        if nombre in ("s1", "s2", "s3"):
            return principales(s)[:, int(nombre[1]) - 1]
        raise ErrorModelo(f"resultado desconocido: {nombre!r}")

    def nodo_cercano(self, punto):
        return int(np.linalg.norm(self.malla.nodos - np.asarray(punto, float), axis=1).argmin())

    def en(self, punto, nombre):
        """Valor en el nodo más cercano a `punto`."""
        return float(self.campo(nombre)[self.nodo_cercano(punto)])

    def maximo(self, nombre):
        """(valor, punto) donde el resultado es mayor."""
        c = self.campo(nombre)
        i = int(np.nanargmax(c))
        return float(c[i]), self.malla.nodos[i].copy()

    def volumen(self):
        v = 0.0
        for b in self.malla.bloques:
            for s in _lotes(len(b.con)):
                v += volumen_nodal(FORMAS[b.tipo], self.malla.nodos[b.con[s]]).sum()
        return float(v)

    def equilibrio(self):
        """Suma de cargas y reacciones [F, M respecto al origen]. Debe ser casi cero."""
        t = self.fuerzas + self.reacciones
        return np.r_[t.sum(0), np.cross(self.malla.nodos, t).sum(0)]

    def guardar_vtk(self, archivo):
        """Escribe la malla y los resultados para abrirlos en ParaView."""
        m, s = self.malla, self.esfuerzo()
        with open(archivo, "w", encoding="ascii") as a:
            m.escribir_vtk(a)
            a.write(f"POINT_DATA {len(m.nodos)}\nVECTORS desplazamiento double\n")
            np.savetxt(a, self.u, "%.10g")
            campos = {"von_mises": von_mises(s), **{k: s[:, i] for k, i in COMPONENTES.items()}}
            if self.T is not None:
                campos["temperatura"] = self.T
            for nombre, v in campos.items():
                a.write(f"SCALARS {nombre} double 1\nLOOKUP_TABLE default\n")
                np.savetxt(a, v, "%.10g")
