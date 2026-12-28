"""Pirámides entre una cara de cuadriláteros y un sólido de tetraedros.

Gmsh recibe cada cuadrilátero partido en dos triángulos. Después se abre la diagonal: un nodo nuevo
la divide, y con ella a los tetraedros que la rodean, y al moverse hacia adentro deja lugar para una
pirámide con base en el cuadrilátero (Owen, Canann y Saigal, 1997).
"""

from __future__ import annotations

import gmsh
import numpy as np

from .formas import FORMAS
from .piezas import gmsh_sin_errores

_ARISTAS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def partir_cuadros(con, x):
    """Los dos triángulos de cada cuadrilátero, por su diagonal más corta, y esa diagonal."""
    largo = [np.linalg.norm(x[con[:, i]] - x[con[:, i + 2]], axis=1) for i in (0, 1)]
    i = (largo[1] < largo[0] * (1 - 1e-9)).astype(int)[:, None]
    g = np.take_along_axis(con, (i + np.arange(4)) % 4, 1)
    return np.vstack([g[:, [0, 1, 2]], g[:, [0, 2, 3]]]), g


def calidad_tetraedros(q):
    """De 1, el regular, a 0, el plano; negativa si está invertido. `q` es (..., 4, 3)."""
    a, b, c = (q[..., i, :] - q[..., 0, :] for i in (1, 2, 3))
    v = np.einsum("...i,...i->...", np.cross(a, b), c) / 6
    l2 = sum(((q[..., i, :] - q[..., j, :]) ** 2).sum(-1) for i, j in _ARISTAS)
    return np.sign(v) * 12 * np.cbrt(3 * np.abs(v)) ** 2 / np.maximum(l2, 1e-300)


def _esquinas(piramides):
    """Tetraedro de cada esquina de la base: una pirámide sirve si ninguno se invierte."""
    p = np.asarray(piramides)
    return np.stack([p[:, [i, (i + 1) % 4, (i + 3) % 4, 4]] for i in range(4)], 1).reshape(-1, 4)


def abrir(p, volumen, cuadros):
    """Cambia los tetraedros de un volumen para que use los `cuadros` (con su diagonal en 0 y 2).

    Devuelve en cuáles no cupo una pirámide: si hay alguno, la malla no sirve.
    """
    x = p.posiciones()
    tets, cuadros = _sin_tapas(p.elementos[3, volumen]["tet4"], cuadros)
    tets = tets.tolist()
    claves = {frozenset((q[0], q[2])): k for k, q in enumerate(cuadros.tolist())}
    con = np.array(tets)
    alrededor = [set() for _ in cuadros]
    n = p.siguiente
    diagonales = np.sort(cuadros[:, [0, 2]], 1)
    diagonales = diagonales[:, 0] * n + diagonales[:, 1]
    for i, j in _ARISTAS:
        par = np.sort(con[:, [i, j]], 1)
        for t in np.flatnonzero(np.isin(par[:, 0] * n + par[:, 1], diagonales)).tolist():
            alrededor[claves[frozenset((tets[t][i], tets[t][j]))]].add(t)

    piramides = []
    x = np.vstack([x, np.empty((len(cuadros), 3))])
    for k, (a, b, c, d) in enumerate(cuadros.tolist()):
        punta = n + k
        viejos, hijos = sorted(alrededor[k]), []
        for t in viejos:
            antes = tets[t]
            tets.append(None)
            for cambia, lugar in ((a, t), (c, len(tets) - 1)):
                hijo = tets[lugar] = [punta if i == cambia else i for i in antes]
                hijos.append(hijo)
                for i, j in _ARISTAS:
                    otra = claves.get(frozenset((antes[i], antes[j])))
                    if otra is not None and otra != k:
                        dentro = antes[i] in hijo and antes[j] in hijo
                        (alrededor[otra].add if dentro else alrededor[otra].discard)(lugar)
        base = x[[a, b, c, d]]
        medio, talla = base.mean(0), np.sqrt(np.linalg.norm(np.cross(base[2] - base[0], base[3] - base[1])) / 2)
        hacia = np.cross(base[2] - base[0], base[3] - base[1])
        hacia /= np.linalg.norm(hacia)
        # Los tetraedros de la diagonal dicen de qué lado está el cuerpo.
        vecinos = np.unique([i for h in hijos for i in h if i not in (a, b, c, d, punta)])
        if ((x[vecinos] - medio) @ hacia).mean() < 0:
            hacia = -hacia
            a, b, c, d = a, d, c, b
        # La punta va tan adentro como convenga a la pirámide y a los tetraedros que la rodean.
        centro = (x[a] + x[c]) / 2
        altos = talla * 0.7 * 0.7 ** np.arange(12)
        puntas = np.vstack([medio + altos[:, None] * hacia, centro + altos[:, None] * hacia])
        cerca = np.vstack([hijos, _esquinas([[a, b, c, d, punta]])])
        q = np.where((cerca == punta)[None, :, :, None], puntas[:, None, None], x[cerca][None])
        x[punta] = puntas[calidad_tetraedros(q).min(1).argmax()]
        piramides.append([a, b, c, d, punta])
    p.agregar_nodos((3, volumen), x[n:])
    p.elementos[3, volumen] = {"tet4": np.array(tets), "pir5": np.array(piramides)}
    for vuelta in range(12):
        _suavizar(p, volumen)
        malos = _malos(p, volumen)
        if vuelta >= 2 and not len(malos):
            return np.zeros(len(cuadros), bool)
        if not len(malos):
            _optimizar(p, volumen)
    piramides = p.elementos[3, volumen]["pir5"]
    culpables = np.isin(piramides[:, 4], malos)
    return culpables if culpables.any() else np.isin(piramides, malos).any(1)


def _sin_tapas(tets, cuadros):
    """Quita los tetraedros que solo tapan un cuadrilátero: sus cuatro nodos son los de él.

    Al quitarlos, el cuadrilátero queda partido por su otra diagonal.
    """
    iguales = np.concatenate([np.sort(cuadros, 1), np.sort(tets, 1)])
    _, grupo = np.unique(iguales, axis=0, return_inverse=True)
    de_cuadro, de_tet = np.split(grupo.ravel(), [len(cuadros)])
    tapado = np.isin(de_cuadro, de_tet)
    cuadros = np.where(tapado[:, None], np.roll(cuadros, -1, 1), cuadros)
    return tets[~np.isin(de_tet, de_cuadro)], cuadros


def _malos(p, volumen):
    """Nodos de los elementos invertidos o aplastados."""
    e, x = p.elementos[3, volumen], p.posiciones()
    con = np.vstack([e["tet4"], _esquinas(e["pir5"])])
    return np.unique(con[calidad_tetraedros(x[con]) <= 1e-4])


def _optimizar(p, volumen):
    """Pide a Gmsh que cambie aristas y caras de los tetraedros, con las pirámides fijas.

    Solo sirve si ninguno está invertido: Gmsh los voltea y quedarían encimados.
    """
    tets, piramides = (p.elementos[3, volumen][t] for t in ("tet4", "pir5"))
    x = p.posiciones()
    caras = np.vstack([tets[:, c] for c in FORMAS["tet4"].caras])
    _, primera, veces = np.unique(np.sort(caras, 1), axis=0, return_index=True, return_counts=True)
    borde = caras[primera[veces == 1]]
    fijos = np.unique(borde)
    dentro = np.setdiff1d(tets, fijos)
    m = gmsh.model
    actual = m.getCurrent()
    m.add("piramides")
    opcion = gmsh.option.setNumber
    try:
        m.addDiscreteEntity(2, 1)
        m.addDiscreteEntity(3, 1, [1])
        m.mesh.addNodes(2, 1, fijos, x[fijos].ravel())
        m.mesh.addNodes(3, 1, dentro, x[dentro].ravel())
        m.mesh.addElementsByType(1, 2, [], borde.ravel())
        m.mesh.addElementsByType(1, 4, [], tets.ravel())
        opcion("Mesh.OptimizeThreshold", 0.4)
        gmsh_sin_errores(lambda: m.mesh.optimize("", True))
        t, y, _ = m.mesh.getNodes(3, 1)
        nuevos = m.mesh.getElementsByType(4)[1].astype(int).reshape(-1, 4)
    finally:
        opcion("Mesh.OptimizeThreshold", 0.3)
        m.remove()
        m.setCurrent(actual)
    viejos, otros = x[tets], _posiciones(x, t, y)[nuevos]
    mismo = np.isclose(*(np.abs(np.linalg.det(z[:, 1:] - z[:, :1])).sum() for z in (viejos, otros)), rtol=1e-9)
    if not mismo or calidad_tetraedros(otros).min() <= calidad_tetraedros(viejos).min():
        return
    apoyos = np.unique(piramides[:, 4])
    propios = p.nodos[3, volumen][0]
    quedan = np.isin(propios, np.union1d(nuevos, apoyos))
    tabla = np.arange(max(p.siguiente, int(nuevos.max()) + 1))
    y = _posiciones(x, t, y)
    agregados = np.setdiff1d(nuevos, np.union1d(propios, fijos))
    p.nodos[3, volumen] = propios[quedan], y[propios[quedan]], np.empty(0)
    tabla[agregados] = p.agregar_nodos((3, volumen), y[agregados])
    p.elementos[3, volumen] = {"tet4": tabla[nuevos], "pir5": piramides}


def _posiciones(x, etiquetas, y):
    etiquetas = etiquetas.astype(int)
    r = np.vstack([x, np.full((max(0, etiquetas.max(initial=0) + 1 - len(x)), 3), np.nan)])
    r[etiquetas] = y.reshape(-1, 3)
    return r


def _suavizar(p, volumen, vueltas=4):
    """Mueve las puntas y los nodos interiores vecinos si así mejora el peor elemento que los toca."""
    x = p.posiciones()
    tets, piramides = (p.elementos[3, volumen][t] for t in ("tet4", "pir5"))
    con = np.vstack([tets, _esquinas(piramides)])
    etiquetas = p.nodos[3, volumen][0]
    propio = np.zeros(len(x), bool)
    propio[etiquetas] = True
    cerca = np.zeros(len(x), bool)
    cerca[piramides.ravel()] = True
    libre = np.zeros(len(x), bool)
    libre[con[cerca[con].any(1)].ravel()] = True
    libre &= propio
    con = con[libre[con].any(1)]
    fila, lugar = np.nonzero(libre[con])
    nodo = con[fila, lugar]
    # Nodos que no comparten elementos se mueven a la vez.
    color = np.full(len(x), -1)
    de_nodo = {}
    for f, v in zip(fila.tolist(), nodo.tolist()):
        de_nodo.setdefault(v, []).append(f)
    lista = con.tolist()
    colores = color.tolist()
    for v, fs in de_nodo.items():
        usados = {colores[w] for f in fs for w in lista[f]}
        c = 0
        while c in usados:
            c += 1
        colores[v] = c
    color = np.array(colores)
    ordenes = [np.flatnonzero(color[nodo] == c) for c in range(color.max() + 1)]
    ideal = np.full_like(x, np.nan)  # donde la pirámide quedaría pareja
    q = x[piramides[:, :4]]
    normal = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]) / 2
    talla = np.sqrt(np.linalg.norm(normal, axis=1))[:, None]
    ideal[piramides[:, 4]] = q.mean(1) + 0.7 * normal / talla
    for _ in range(vueltas):
        for s in ordenes:
            v, indice = np.unique(nodo[s], return_inverse=True)
            c = con[fila[s]]
            q = x[c]
            suma, veces = np.zeros((len(v), 3)), np.zeros(len(v))
            np.add.at(suma, indice, q.sum(1) - x[nodo[s]])
            np.add.at(veces, indice, 3.0)
            meta = suma / veces[:, None]
            mejor, donde = np.full(len(v), -np.inf), x[v].copy()
            punta = np.where(np.isnan(ideal[v]), meta, ideal[v])
            for hacia, avance in ((meta, 0.0), (meta, 1.0), (meta, 0.5), (meta, 0.2), (meta, -0.2), (punta, 1.0),
                                  (punta, 0.5), (punta, 0.2)):  # fmt: skip
                y = x[v] + avance * (hacia - x[v])
                q[np.arange(len(s)), lugar[s]] = y[indice]
                peor = np.full(len(v), np.inf)
                np.minimum.at(peor, indice, calidad_tetraedros(q))
                gana = peor > mejor + 1e-9
                mejor[gana], donde[gana] = peor[gana], y[gana]
            x[v] = donde
    p.mover_nodos((3, volumen), x[etiquetas])
