"""Rigidez, solución y resultados de sólidos 3D en elasticidad lineal.

Los esfuerzos y deformaciones van en el orden xx, yy, zz, xy, yz, zx.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, splu

from .errores import ModelError, PrecisionError, MechanismError
from .formas import FORMAS
from .informe import Avance, informar
from .mesh import Malla
from .propiedades import MaterialSolido  # noqa: F401  (se usa desde fuera)

LOTE = 4000  # elementos por lote, para acotar la memoria
DIRECTO = 30_000  # con más incógnitas conviene el método iterativo
FORMULACIONES = ("enhanced", "bbar", "full")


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


def _modos_internos(X, shape, p, det):
    """B de los nueve modos internos de Wilson-Taylor para el hexaedro de 8 nodos."""
    _, det0, J0 = _jacobiano(X, shape.dN(np.zeros((1, 3)))[0])
    G = np.einsum("nj,eji->eni", np.diag(-2 * p), np.linalg.inv(J0))
    return _b(G * (det0 / det)[:, None, None])


def _dilatacion_media(X, shape, points, pesos):
    total, vol = 0.0, 0.0
    for p, w in zip(points, pesos):
        dN, det, _ = _jacobiano(X, shape.dN(p)[0])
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

    def __init__(self, shape, X, material, formulation, T=None, T0=0.0):
        self.shape, self.X, self.material = shape, X, material
        self.T, self.T0 = T, T0  # temperatura de los nodos (elementos, nodos) y sin esfuerzos
        self.formulation = formulation if shape.name == "hex8" else "full"
        self.media = None
        if self.formulation == "bbar":
            if T is not None:
                # La dilatación del elemento es constante, y la térmica debe serlo también: si no,
                # aparecen presiones falsas que crecen sin límite cuando nu se acerca a 0.5.
                N = shape.N(shape.integracion[0])
                V = np.stack([_jacobiano(X, shape.dN(p)[0])[1] * w for p, w in zip(*shape.integracion)], 1)
                media = ((T @ N.T) * V).sum(1) / V.sum(1)
                self.T = np.repeat(media[:, None], T.shape[1], 1)
            self.media = _dilatacion_media(X, shape, *shape.integracion)

    def B(self, p):
        """(B, B de los modos internos o None, determinante)."""
        dN, det, _ = _jacobiano(self.X, self.shape.dN(p)[0])
        B = _b(dN)
        if self.formulation == "bbar":
            return _bbar(B, dN, self.media), None, det
        if self.formulation == "enhanced":
            return B, _modos_internos(self.X, self.shape, p, det), det
        return B, None, det

    def constitutiva(self, p):
        """(D, esfuerzo térmico D·e o None) en un punto natural."""
        if self.T is None:
            return self.material.D(), None
        T = self.T @ self.shape.N(p)[0]
        D = self.material.D(T)
        e = self.material.deformacion_termica(T, self.T0)
        return D, e[:, None] * D[..., :3].sum(-1)

    def rigidez(self):
        """(K, fuerza térmica, S, s): los modos internos valen S u + s, o None si no hay."""
        n = 3 * len(self.shape.points)
        ne = len(self.X)
        interna = self.formulation == "enhanced"
        K = np.zeros((ne, n, n))
        Kua, Kaa = np.zeros((ne, n, 9)), np.zeros((ne, 9, 9))
        f, fa = np.zeros((ne, n)), np.zeros((ne, 9))
        for p, w in zip(*self.shape.integracion):
            B, Ba, det = self.B(p)
            if det.min() <= 0:
                raise ModelError(
                    "the mesh has inverted or degenerate elements; try another element size"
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
        if self.formulation == "enhanced":
            _, _, S, s0 = self.rigidez()
            a = np.einsum("eij,ej->ei", S, u) + s0
        s = []
        for p in self.shape.muestreo[0]:
            B, Ba, _ = self.B(p)
            eps = np.einsum("eij,ej->ei", B, u)
            if a is not None:
                eps += np.einsum("eij,ej->ei", Ba, a)
            D, st = self.constitutiva(p)
            s.append((D @ eps[..., None])[..., 0] - (0 if st is None else st))
        return np.einsum("np,pec->enc", self.shape.extrapolacion, np.array(s))


def _lotes(n):
    return (slice(i, min(i + LOTE, n)) for i in range(0, n, LOTE))


def _gdl(con):
    return (3 * con[..., None] + np.arange(3)).reshape(len(con), -1)


def ensamblar(mesh, materials, formulation="enhanced", aceleracion=(0, 0, 0), T=None, T0=0.0):
    """Rigidez global y fuerzas de cuerpo y térmicas (n, 3)."""
    n = 3 * len(mesh.nodes)
    K, f = sp.csr_matrix((n, n)), np.zeros((len(mesh.nodes), 3))
    g = np.asarray(aceleracion, float)
    for b in mesh.bloques:
        shape, m = FORMAS[b.kind], materials[b.body]
        for s in _lotes(len(b.con)):
            con = b.con[s]
            c = _Calculo(shape, mesh.nodes[con], m, formulation, None if T is None else T[con], T0)
            k, ft, _, _ = c.rigidez()
            gdl, nn = _gdl(con), k.shape[1]
            K = K + sp.coo_matrix(
                (k.ravel(), (np.repeat(gdl, nn, 1).ravel(), np.tile(gdl, (1, nn)).ravel())), (n, n)
            ).tocsr()
            if T is not None:
                np.add.at(f, con, ft.reshape(*con.shape, 3))
            if m.density is not None and g.any():
                np.add.at(f, con, volumen_nodal(shape, c.X, m, None if T is None else T[con])[..., None] * g)
    return (K + K.T) / 2, f


def volumen_nodal(shape, X, material=None, T=None):
    """Integral de cada función de forma en cada elemento, (elementos, nodos); con material, por su densidad."""
    v = 0.0
    for p, w in zip(*shape.regla_masa):
        N = shape.N(p)[0]
        rho = 1.0 if material is None else material.rho(None if T is None else T @ N)
        v = v + (rho * _jacobiano(X, shape.dN(p)[0])[1])[:, None] * w * N
    return v


# ---- cargas de superficie ------------------------------------------------------
def integrar_caras(mesh, faces, field=None):
    """Integra sobre una lista de (tipo, con).

    `campo(x, normal)` devuelve la tracción (puntos, 3). Entrega (fuerzas nodales, área,
    centroide). La normal sigue la orientación de cada cara.
    """
    f, area, moment = np.zeros((len(mesh.nodes), 3)), 0.0, np.zeros(3)
    for kind, con in faces:
        shape, X = FORMAS[kind], mesh.nodes[con]
        for p, w in zip(*shape.integracion):
            N, dN = shape.N(p)[0], shape.dN(p)[0]
            t = np.einsum("eni,nj->eij", X, dN)
            n = np.cross(t[..., 0], t[..., 1])
            dA = np.linalg.norm(n, axis=1)
            x = np.einsum("eni,n->ei", X, N)
            area += (dA * w).sum()
            moment += (dA * w) @ x
            if field is not None:
                q = np.broadcast_to(np.asarray(field(x, n / dA[:, None]), float), x.shape)
                np.add.at(f, con, (q * (dA * w)[:, None])[:, None, :] * N[None, :, None])
    return f, area, moment / area if area else moment


def orientar_hacia_afuera(mesh, faces):
    """Invierte las caras cuya normal apunta hacia el elemento que las contiene."""
    claves, _, centros = mesh.caras_de_elementos()
    order = np.lexsort(claves.T[::-1])
    unicas, primero, veces = np.unique(claves[order], axis=0, return_index=True, return_counts=True)
    salida = []
    giro = {"tri3": [0, 2, 1], "tri6": [0, 2, 1, 5, 4, 3], "cua4": [0, 3, 2, 1], "cua8": [0, 3, 2, 1, 7, 6, 5, 4]}
    vista = _como_registro(unicas)
    for kind, con in faces:
        ne = len(FORMAS[kind].esquinas)
        k = np.sort(con[:, :ne], axis=1)
        if ne == 3:
            k = np.hstack([np.full((len(k), 1), -1), k])
        pos = np.searchsorted(vista, _como_registro(k))
        pos = np.minimum(pos, len(unicas) - 1)
        if not (unicas[pos] == k).all():
            raise ModelError("a loaded face does not belong to any element")
        if (veces[pos] > 1).any():
            raise ModelError("pressure cannot be applied to an internal face between two bodies")
        X = mesh.nodes[con[:, :ne]]
        n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        adentro = np.einsum("ei,ei->e", n, X.mean(1) - centros[order][primero[pos]]) < 0
        con = con.copy()
        con[adentro] = con[adentro][:, giro[kind]]
        salida.append((kind, con))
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

    def agregar(self, nodes, direcciones, valor=0.0):
        nodes = np.asarray(nodes, int)
        d = np.broadcast_to(np.asarray(direcciones, float), (len(nodes), 3))
        v = np.broadcast_to(np.asarray(valor, float), len(nodes))
        norma = np.linalg.norm(d, axis=1)
        for i, di, vi, ni in zip(nodes.tolist(), d, v.tolist(), norma.tolist()):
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
                        raise ModelError(
                            f"two supports prescribe different displacements at node {i + 1}"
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


def comprobar_apoyos(mesh, Q, fijo, uniones=None):
    """Busca movimientos de cuerpo rígido que los apoyos no impiden.

    Los elementos unidos por caras forman piezas rígidas. Las piezas que solo
    comparten nodos sueltos o aristas pueden girar entre sí, y también se revisa.
    """
    if uniones is not None:
        uniones.preparar(fijo)
    claves, dueno, _ = mesh.caras_de_elementos()
    vista = _como_registro(claves)
    order = np.argsort(vista, kind="stable")
    igual = np.flatnonzero(vista[order][1:] == vista[order][:-1])
    a, b = dueno[order[igual]], dueno[order[igual + 1]]
    ne = mesh.elements
    nc, pieza = connected_components(sp.coo_matrix((np.ones(len(a)), (a, b)), (ne, ne)), False)

    center = mesh.nodes.mean(0)
    X = (mesh.nodes - center) / mesh.size()
    pares, inicio = [], 0
    for bl in mesh.bloques:
        p = np.repeat(pieza[inicio : inicio + len(bl.con)], bl.con.shape[1])
        pares.append(np.unique(np.column_stack([bl.con.ravel(), p]), axis=0))
        inicio += len(bl.con)
    pares = np.unique(np.vstack(pares), axis=0)
    node, pz = pares.T

    def filas(nodes):
        """Desplazamiento de cada nodo por los 6 movimientos rígidos, (n, 3, 6)."""
        x, y, z = X[nodes].T
        o, u = np.zeros_like(x), np.ones_like(x)
        return np.array(
            [[u, o, o, o, z, -y], [o, u, o, -z, o, x], [o, o, u, y, -x, o]]
        ).transpose(2, 0, 1)

    G = np.zeros((6 * nc, 6 * nc))
    primero = np.r_[True, node[1:] != node[:-1]]
    F = filas(node[primero])
    A = np.einsum("nji,njk->nik", Q[node[primero]], F) * fijo[node[primero]][..., None]
    np.add.at(
        G.reshape(nc, 6, nc, 6).transpose(0, 2, 1, 3),
        (pz[primero], pz[primero]),
        np.einsum("nij,nik->njk", A, A),
    )
    # Nodos que comparten dos piezas: ambas se mueven igual ahí.
    for i in np.flatnonzero(~primero):
        f = filas(node[[i]])[0]
        d = np.zeros((3, 6 * nc))
        d[:, 6 * pz[i - 1] : 6 * pz[i - 1] + 6] = f
        d[:, 6 * pz[i] : 6 * pz[i] + 6] -= f
        G += d.T @ d
    if uniones is not None and len(uniones.de):
        # Un nodo unido se mueve igual que la pieza a la que sigue, salvo donde lo sujeta un apoyo.
        nodos, elemento = uniones.de.T
        suya = np.zeros(len(mesh.nodes), int)
        suya[node] = pz
        F = np.einsum("nji,njk->nik", Q[nodos], filas(nodos)) * ~fijo[nodos][..., None]
        M, a, b = np.einsum("nij,nik->njk", F, F), suya[nodos], pieza[elemento]
        bloques = G.reshape(nc, 6, nc, 6).transpose(0, 2, 1, 3)
        for i, j, signo in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
            np.add.at(bloques, (i, j), signo * M)
    w, V = np.linalg.eigh(G)
    if w[0] > 1e-13 * max(w[-1], 1e-300):
        return
    v = V[:, 0].reshape(nc, 6)
    p = int(np.abs(v).max(1).argmax())
    bodies = np.concatenate([np.full(len(b.con), b.body) for b in mesh.bloques])
    body = int(bodies[np.flatnonzero(pieza == p)[0]])
    nulos = int((w <= 1e-13 * max(w[-1], 1e-300)).sum())
    raise MechanismError(
        f"the supports leave {nulos} rigid body mode(s): body {body} can translate or rotate without "
        "deforming. Add supports, or join it to another body (bond or tie)"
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

    def solve(b):
        vueltas, total = [0], np.linalg.norm(b)

        def aviso(x):
            vueltas[0] += 1
            avance(lambda: f"  Iteration {vueltas[0]}: error {np.linalg.norm(b - K @ x) / total:.1e}")

        return cg(K, b, rtol=1e-8, maxiter=300, M=P, callback=aviso)[0]

    return solve


def _refinar(K, b, solve):
    """Resuelve y corrige con el residuo. Devuelve (x, error relativo estimado).

    El tamaño de la última corrección mide el error de x mejor que el residuo, que en
    piezas esbeltas parece grande aunque la solución sea buena.
    """
    x, error = solve(b), np.inf
    for _ in range(4):
        r = b - K @ x
        if not np.isfinite(r).all():
            return x, np.inf
        dx = solve(r) if r.any() else r
        nuevo = np.linalg.norm(dx) / max(np.linalg.norm(x), 1e-300)
        if not nuevo < error:
            break
        x, error = x + dx, nuevo
        if error < 1e-9:
            break
    return x, error


def solve(mesh, materials, restricciones, forces, aceleracion=(0, 0, 0), formulation="enhanced", method="auto",
             T=None, T0=0.0, uniones=None):
    """Resuelve K u = f y devuelve `ResultadosSolido`. `uniones` ata nodos de mallas distintas (ver uniones.py)."""
    if formulation not in FORMULACIONES:
        raise ModelError(f"formulation must be one of {', '.join(FORMULACIONES)}")
    if method not in ("auto", "direct", "iterative"):
        raise ModelError('method must be "auto", "direct" or "iterative"')
    n = len(mesh.nodes)
    Q, fijo, valor = restricciones.base()
    comprobar_apoyos(mesh, Q, fijo, uniones)
    informar(f"Stiffness: {mesh.elements} elements, {3 * n} degrees of freedom, {int(fijo.sum())} constrained")
    K, f = ensamblar(mesh, materials, formulation, aceleracion, T, T0)
    f = f + forces

    axes = sp.bsr_matrix((Q, np.arange(n), np.arange(n + 1)), (3 * n, 3 * n)).tocsr()
    Kq = (axes.T @ K @ axes).tocsr()
    fq = axes.T @ f.ravel()
    P, apoyado = None, fijo.ravel()
    if uniones is not None:
        P, quita = uniones.mecanica(Q, fijo)
        Kq, fq = (P.T @ Kq @ P).tocsr(), P.T @ fq
        fijo, valor = fijo | quita, np.where(quita, 0.0, valor)
    fijo, u = fijo.ravel(), valor.ravel().copy()
    # Las incógnitas fijas quedan como ecuaciones u = 0, para conservar los bloques 3x3.
    escala = K.diagonal().mean()
    libre = sp.diags((~fijo).astype(float))
    b = np.where(fijo, 0.0, fq - Kq @ u)
    Ks = (libre @ Kq @ libre + sp.diags(np.where(fijo, escala, 0.0))).tocsr()
    if np.any(b):
        error = np.inf
        if method == "iterative" or (method == "auto" and 3 * n > DIRECTO):
            c = mesh.nodes - mesh.nodes.mean(0)
            c = c / mesh.size()
            R = np.zeros((n, 3, 6))
            R[:, [0, 1, 2], [0, 1, 2]] = 1
            R[:, 0, 4], R[:, 0, 5], R[:, 1, 3] = c[:, 2], -c[:, 1], -c[:, 2]
            R[:, 1, 5], R[:, 2, 3], R[:, 2, 4] = c[:, 0], c[:, 1], -c[:, 0]
            informar("Conjugate gradient solution with algebraic multigrid")
            modos = (Q.transpose(0, 2, 1) @ R).reshape(-1, 6) * ~fijo[:, None]
            x, error = _refinar(Ks, b, _iterativo(Ks, modos))
        if method == "direct" or (method == "auto" and not error < 1e-6):
            informar("Direct solution (LU)")
            x, error = _refinar(Ks, b, _directo(Ks))
        if not error < 1e-4:
            raise PrecisionError(
                f"the solution does not converge (estimated relative error {error:.1e}). This usually happens "
                "with very slender parts or very different stiffnesses; check the units as well"
            )
        informar(f"Solution ready: estimated error {error:.1e}")
        u = u + np.where(fijo, 0.0, x)
    r = np.where(apoyado, Kq @ u - fq, 0.0)
    if P is not None:
        u = P @ u
    return SolidResults(
        mesh, materials, (axes @ u).reshape(-1, 3), (axes @ r).reshape(-1, 3), f, formulation, T, T0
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


class SolidResults:
    """Displacements, reactions and stresses of a solved solid."""

    def __init__(self, mesh: Malla, materials, u, reactions, forces, formulation, T=None, T0=0.0):
        self.mesh, self.materials = mesh, materials
        self.u, self.reactions, self.forces = u, reactions, forces
        self._formulacion = formulation
        self.T, self.T0 = T, T0
        self._esfuerzos = None

    @property
    def element_stresses(self):
        """List with an array (elements, nodes, 6) per block, without averaging."""
        if self._esfuerzos is None:
            self._esfuerzos = []
            for b in self.mesh.bloques:
                partes = []
                for s in _lotes(len(b.con)):
                    con = b.con[s]
                    T = None if self.T is None else self.T[con]
                    c = _Calculo(
                        FORMAS[b.kind], self.mesh.nodes[con], self.materials[b.body], self._formulacion, T, self.T0
                    )
                    partes.append(c.esfuerzos(self.u[con].reshape(len(con), -1)))
                self._esfuerzos.append(np.concatenate(partes))
        return self._esfuerzos

    def stress(self, bodies=None):
        """Averaged stress at each node, (nodes, 6).

        It averages only between elements of the same material. At the boundary between two
        materials, the side with the higher von Mises stress is kept. With `bodies` it uses only
        those bodies, and the other nodes are NaN.
        """
        n = len(self.mesh.nodes)
        salida, mayor = np.full((n, 6), np.nan), np.full(n, -1.0)
        usados = [
            (b, s)
            for b, s in zip(self.mesh.bloques, self.element_stresses)
            if bodies is None or b.body in bodies
        ]
        for m in dict.fromkeys(self.materials[b.body] for b, _ in usados):
            suma, veces = np.zeros((n, 6)), np.zeros(n)
            for b, s in usados:
                if self.materials[b.body] == m:
                    np.add.at(suma, b.con, s)
                    np.add.at(veces, b.con, 1)
            hay = veces > 0
            suma[hay] /= veces[hay, None]
            vm = np.where(hay, von_mises(suma), -2.0)
            cambia = vm > mayor
            salida[cambia], mayor[cambia] = suma[cambia], vm[cambia]
        return salida

    def field(self, name, bodies=None):
        """One value per node: ux uy uz u T, sx sy sz sxy syz szx, vm, s1 s2 s3."""
        if name in ("ux", "uy", "uz"):
            return self.u[:, "xyz".index(name[1])].copy()
        if name == "T":
            if self.T is None:
                raise ModelError("the model was solved without temperatures")
            return self.T.copy()
        if name == "u":
            return np.linalg.norm(self.u, axis=1)
        s = self.stress(bodies)
        if name in COMPONENTES:
            return s[:, COMPONENTES[name]]
        if name == "vm":
            return von_mises(s)
        if name in ("s1", "s2", "s3"):
            return principales(s)[:, int(name[1]) - 1]
        raise ModelError(f"unknown result: {name!r}")

    def nearest_node(self, point):
        return int(np.linalg.norm(self.mesh.nodes - np.asarray(point, float), axis=1).argmin())

    def at(self, point, name):
        """Value at the node closest to `point`."""
        return float(self.field(name)[self.nearest_node(point)])

    def maximum(self, name):
        """(value, point) where the result is highest."""
        c = self.field(name)
        i = int(np.nanargmax(c))
        return float(c[i]), self.mesh.nodes[i].copy()

    def volume(self):
        v = 0.0
        for b in self.mesh.bloques:
            for s in _lotes(len(b.con)):
                v += volumen_nodal(FORMAS[b.kind], self.mesh.nodes[b.con[s]]).sum()
        return float(v)

    def equilibrium(self):
        """Sum of loads and reactions [F, M about the origin]. It must be almost zero."""
        t = self.forces + self.reactions
        return np.r_[t.sum(0), np.cross(self.mesh.nodes, t).sum(0)]

    def save_vtk(self, file):
        """Writes the mesh and the results to open them in ParaView."""
        m, s = self.mesh, self.stress()
        with open(file, "w", encoding="ascii") as a:
            m.escribir_vtk(a)
            a.write(f"POINT_DATA {len(m.nodes)}\nVECTORS displacement double\n")
            np.savetxt(a, self.u, "%.10g")
            campos = {"von_mises": von_mises(s), **{k: s[:, i] for k, i in COMPONENTES.items()}}
            if self.T is not None:
                campos["temperature"] = self.T
            for name, v in campos.items():
                a.write(f"SCALARS {name} double 1\nLOOKUP_TABLE default\n")
                np.savetxt(a, v, "%.10g")
