"""Capas delgadas junto a una superficie, agregadas a una malla ya hecha.

Los nodos de la superficie se quedan en su lugar y los elementos que la tocaban se corren hacia
adentro. En el hueco van las capas: un prisma por cada triángulo y un hexaedro por cada cuadrilátero.
"""

from __future__ import annotations

import gmsh
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg

from .errores import ModelError
from .formas import FORMAS
from .piezas import comprobar, orientar_cara, orientar_volumen, parametros, proyectar


def poner_capas(p, topo, faces, volumenes, espesores):
    """Agrega capas a las `caras`, hacia adentro de los `volumenes`, con esos espesores."""
    total = float(np.sum(espesores))
    alturas = np.cumsum(espesores)
    n = len(alturas)
    faces = set(faces)
    vecinas = {v: [f for f in topo.faces[v] if f not in faces] for v in volumenes}
    borde = {k for f in faces for k in _cierre(topo, f)}
    x = p.posiciones()

    normales = _normales(p, topo, faces, volumenes, borde, x)
    base = np.array(sorted(normales))
    lugar = np.full(p.siguiente, -1)
    lugar[base] = np.arange(len(base))
    entidad = {int(t): k for k in borde for t in p.nodes[k][0]}
    avance = _avances(base, normales, total)

    # ¿Sobre qué entidad se mueve cada nodo?
    lados_de = {k: {f for v in volumenes for f in vecinas[v] if k in _cierre(topo, f)} for k in borde}
    donde = {}
    for k in borde:
        g = lados_de[k]
        if not g:
            donde[k] = (3, _dueno(topo, k, volumenes, faces))
        elif len(g) == 1:
            donde[k] = (2, next(iter(g)))
        else:
            comunes = [e for e in set.intersection(*(set(topo.lados[f]) for f in g)) if (1, e) not in borde]
            comunes = [e for e in comunes if k[0] == 0 and k[1] in topo.ends[e]]
            if len(comunes) != 1:
                raise ModelError(
                    "the inflation layers cannot be closed at a corner of these faces; select the adjacent faces "
                    "as well"
                )
            donde[k] = (1, comunes[0])
    tocadas = {k for k in donde.values() if k[0] < 3} | {(2, f) for g in lados_de.values() for f in g}
    for v in p.volumenes - volumenes:
        if tocadas & set(topo.entidades([v], (1, 2))):
            raise ModelError(
                "the inflation layers end at a face or edge shared with a neighbor that is already meshed, "
                "mapped or swept. Continue the layers on the neighbor's face and mesh both together, or mesh "
                "the neighbor with tetrahedra after this body"
            )

    # Nodos nuevos de cada nivel.
    niveles = np.empty((len(base), n + 1), int)
    niveles[:, 0] = base
    por_destino = {}
    for i, t in enumerate(base):
        por_destino.setdefault(donde[entidad[int(t)]], []).append(i)
    for k, i in sorted(por_destino.items()):
        i = np.array(i)
        q = x[base[i]][:, None] + avance[i][:, None] * (alturas / total)[None, :, None]
        q = proyectar(*k, q.reshape(-1, 3))
        niveles[i, 1:] = p.agregar_nodos(k, q).reshape(len(i), n)
    x = p.posiciones()

    # Lo que tocaba la superficie pasa al último nivel.
    traduce = np.arange(p.siguiente)
    traduce[base] = niveles[:, -1]
    cambian = [(3, v) for v in volumenes] + sorted(tocadas)
    interior = {}
    for k in cambian:
        interior[k] = {t: traduce[c] for t, c in p.elements[k].items()}
        p.elements[k] = dict(interior[k])
    _acomodar(p, topo, interior, base, niveles[:, -1], x)
    x = p.posiciones()

    # Las capas.
    for e in {e for d, e in borde if d == 1}:
        con = lugar[p.elements[1, e]["lin2"]]
        a, b = niveles[con[:, 0]], niveles[con[:, 1]]
        q = np.stack([a[:, :-1], b[:, :-1], b[:, 1:], a[:, 1:]], -1).reshape(-1, 4)
        for f in lados_de[1, e]:
            p.agregar_elementos((2, f), "cua4", orientar_cara(f, q, x))
    for k, (dim, e) in donde.items():
        if dim == 1:
            _alargar(p, e, niveles[lugar[p.vertice(k[1])]])
    for f in faces:
        (v,) = set(topo.volumenes[f]) & volumenes
        for kind, con in p.elements[2, f].items():
            c = niveles[lugar[con]]
            q = np.concatenate([c[:, :, :-1], c[:, :, 1:]], 1).transpose(0, 2, 1).reshape(-1, 2 * con.shape[1])
            solido = "pri6" if kind == "tri3" else "hex8"
            p.agregar_elementos((3, v), solido, orientar_volumen(solido, q, x))
    for v in volumenes:
        comprobar(p, v, f"the inflation layers have a total thickness of {total:.4g} and do not fit: reduce the "
                        "thickness or the element size")
    nivel = np.tile(np.arange(1, n + 1), len(base))
    p.layers.append((niveles[:, 1:].ravel(), np.repeat(base, n), nivel))


def _cierre(topo, f):
    return [(2, f), *((1, e) for e in topo.lados[f]), *((0, q) for e in topo.lados[f] for q in topo.ends[e])]


def _dueno(topo, k, volumenes, faces):
    (v,) = {v for f in faces if k in _cierre(topo, f) for v in topo.volumenes[f] if v in volumenes}
    return v


def _normales(p, topo, faces, volumenes, borde, x):
    """{nodo: [(normal hacia afuera, si la cara lleva capas)]} de los nodos de la superficie."""
    r = {}
    for v in volumenes:
        centros = _centros_junto_a_caras(p, v, x)
        for f in topo.faces[v]:
            cierre = [k for k in _cierre(topo, f) if k in borde]
            if not cierre:
                continue
            nodes = np.concatenate([p.nodes[k][0] for k in dict.fromkeys(cierre)]).astype(int)
            con = next(iter(p.elements[2, f].values()))[:1]
            q = x[con[0]]
            normal = np.array(gmsh.model.getNormal(f, parametros(2, f, q.mean(0)[None])))
            signo = 1 if normal @ (q.mean(0) - centros[tuple(sorted(con[0]))]) > 0 else -1
            m = signo * np.array(gmsh.model.getNormal(f, parametros(2, f, x[nodes]))).reshape(-1, 3)
            for t, u in zip(nodes.tolist(), m):
                r.setdefault(t, []).append((u, f in faces))
    return r


def _centros_junto_a_caras(p, v, x):
    r = {}
    for kind, con in p.elements[3, v].items():
        c = x[con].mean(1)
        for cara in FORMAS[kind].faces:
            r.update(zip(map(tuple, np.sort(con[:, cara], 1).tolist()), c))
    return r


def _avances(base, normales, total):
    """Desplazamiento de cada nodo: `total` hacia adentro, resbalando por las caras sin capas."""
    d = np.empty((len(base), 3))
    for i, t in enumerate(base.tolist()):
        filas = normales[t]
        if len(filas) == 1:
            d[i] = -total * filas[0][0]
            continue
        A = np.array([u for u, _ in filas])
        b = np.array([-total if s else 0.0 for _, s in filas])
        d[i] = np.linalg.lstsq(A, b, rcond=1e-6)[0]
        if np.abs(A @ d[i] - b).max() > 1e-3 * total or np.linalg.norm(d[i]) > 8 * total:
            raise ModelError("the inflation layers cannot be extended at a corner of these faces; select the adjacent faces "
                             "as well")
    return d


def _acomodar(p, topo, interior, base, ultimos, x):
    """Reparte el corrimiento entre los nodos cercanos, para que no se aplaste lo que quedó junto a las capas."""
    d = np.full_like(x, np.nan)
    d[ultimos] = x[ultimos] - x[base]
    y = x.copy()
    y[ultimos] = x[base]  # donde estaban, para medir las distancias de la malla original
    # Primero las aristas, luego las caras y al final los volúmenes; cada uno toma lo ya resuelto.
    for k in sorted(interior):
        etiquetas = p.nodes[k][0]
        con = interior[k]
        usados = np.unique(np.concatenate([c.ravel() for c in con.values()]))
        libres = np.intersect1d(usados, etiquetas)
        libres = libres[np.isnan(d[libres, 0])]
        fijos = np.setdiff1d(usados, libres)
        d[fijos] = np.nan_to_num(d[fijos])
        if not libres.size:
            continue
        a, b = [], []
        for c in con.values():
            for i in range(c.shape[1]):
                for j in range(i):
                    a.append(c[:, i]), b.append(c[:, j])
        a, b = np.concatenate(a), np.concatenate(b)
        num = np.full(len(x), -1)
        num[usados] = np.arange(len(usados))
        w = 1 / np.linalg.norm(y[a] - y[b], axis=1)
        N = len(usados)
        W = sparse.coo_matrix((w, (num[a], num[b])), (N, N)).tocsr()
        W = W + W.T
        L = sparse.diags(np.asarray(W.sum(1)).ravel()) - W
        i, f = num[libres], num[fijos]
        A, B = L[i][:, i], -L[i][:, f] @ d[fijos]
        M = sparse.diags(1 / A.diagonal())
        for c in range(3):
            d[libres, c] = cg(A, B[:, c], rtol=1e-6, M=M, maxiter=2000)[0] if np.any(B[:, c]) else 0.0
        z = proyectar(*k, x[libres] + d[libres])
        d[libres] = z - x[libres]
        t, q, par = p.nodes[k]
        q = q.copy()
        order = np.argsort(t)
        q[order[np.searchsorted(t, libres, sorter=order)]] = z
        p.mover_nodos(k, q)


def _alargar(p, arista, fila):
    """Agrega a una arista los tramos de las capas que empiezan en uno de sus extremos."""
    con = p.elements[1, arista]["lin2"]
    if con[0, 0] == fila[-1]:
        nuevos = [np.stack([fila[:-1], fila[1:]], 1), con]
    else:
        fila = fila[::-1]
        nuevos = [con, np.stack([fila[:-1], fila[1:]], 1)]
    p.elements[1, arista] = {"lin2": np.vstack(nuevos)}


def curvar(mesh, layers, curvas):
    """Da a los niveles la misma curva que tiene la superficie de donde salen.

    Sin esto, en una superficie curva una capa muy delgada se invierte: el nodo intermedio de su
    cara de afuera queda más adentro que el de la siguiente. `curvas` son los nodos de las caras
    laterales curvas, que ya están en su lugar.
    """
    if not layers or not any(FORMAS[b.kind].edges for b in mesh.bloques):
        return
    pares, medios = [], []
    for b in mesh.bloques:
        f = FORMAS[b.kind]
        for k, (i, j) in enumerate(f.edges):
            pares.append(np.sort(b.con[:, [i, j]], 1))
            medios.append(b.con[:, len(f.esquinas) + k])
    pares, unico = np.unique(np.vstack(pares), axis=0, return_index=True)
    medios = np.concatenate(medios)[unico]
    x, n = mesh.nodes, len(mesh.nodes)
    claves = pares[:, 0] * n + pares[:, 1]
    for nuevos, origen, nivel in layers:
        de, alto = np.full(n, -1), np.zeros(n, int)
        hay = nuevos >= 0
        de[nuevos[hay]], alto[nuevos[hay]] = origen[hay], nivel[hay]
        a, b = pares.T
        s = (de[a] >= 0) & (de[b] >= 0) & (alto[a] == alto[b])
        s &= ~np.isin(medios, curvas)
        c = np.sort(np.stack([de[a[s]], de[b[s]]], 1), 1)
        c = c[:, 0] * n + c[:, 1]
        i = np.minimum(np.searchsorted(claves, c), len(claves) - 1)
        ok = claves[i] == c
        a, b, m, i = a[s][ok], b[s][ok], medios[s][ok], i[ok]
        flecha = x[medios[i]] - (x[pares[i, 0]] + x[pares[i, 1]]) / 2
        x[m] = (x[a] + x[b]) / 2 + flecha
