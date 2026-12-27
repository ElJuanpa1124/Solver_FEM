"""Rigideces y cargas de los elementos lineales, en ejes locales.

Orden de los grados de libertad: ux uy uz rx ry rz en el nodo i, y luego en el j.
El eje local x va de i a j. Iz es la inercia de la flexión en el plano local x-y,
e Iy la de la flexión en el plano local x-z.
"""

from __future__ import annotations

import numpy as np

# Posición de (desplazamiento, giro) en i y j para cada plano de flexión.
# En el plano x-z la pendiente es dw/dx = -ry, de ahí el signo de los giros.
PLANO_XY = (np.array([1, 5, 7, 11]), np.array([1.0, 1.0, 1.0, 1.0]))
PLANO_XZ = (np.array([2, 4, 8, 10]), np.array([1.0, -1.0, 1.0, -1.0]))


def ejes_locales(xi, xj, eje_y=None):
    """Devuelve (R, L); las filas de R son los ejes locales en coordenadas globales.

    Sin `eje_y`, el eje local y es horizontal (paralelo al plano global X-Y), y
    coincide con el Y global cuando el elemento es paralelo a Z.
    """
    d = np.asarray(xj, float) - np.asarray(xi, float)
    L = float(np.linalg.norm(d))
    if L == 0:
        raise ValueError("los dos nodos están en el mismo punto")
    x = d / L
    if eje_y is None:
        y = np.cross([0.0, 0.0, 1.0], x)
        if np.linalg.norm(y) < 1e-6:
            y = np.array([0.0, 1.0, 0.0])
    else:
        y = np.asarray(eje_y, float)
    y = y - (y @ x) * x
    norma = np.linalg.norm(y)
    if norma < 1e-9:
        raise ValueError("eje_y no puede ser paralelo al elemento")
    y = y / norma
    return np.array([x, y, np.cross(x, y)]), L


def rigidez_barra(E, A, L):
    k = np.zeros((12, 12))
    k[np.ix_([0, 6], [0, 6])] = E * A / L * np.array([[1, -1], [-1, 1]])
    return k


def rigidez_flexion(EI, L, GAs=None):
    """Rigidez 4x4 en un plano. Con `GAs` incluye la deformación por cortante."""
    phi = 0.0 if GAs is None else 12 * EI / (GAs * L**2)
    a = EI / ((1 + phi) * L**3)
    return a * np.array(
        [
            [12, 6 * L, -12, 6 * L],
            [6 * L, (4 + phi) * L**2, -6 * L, (2 - phi) * L**2],
            [-12, -6 * L, 12, -6 * L],
            [6 * L, (2 - phi) * L**2, -6 * L, (4 + phi) * L**2],
        ]
    )


def rigidez_viga(E, G, A, Iy, Iz, J, L, Asy=None, Asz=None):
    k = rigidez_barra(E, A, L)
    k[np.ix_([3, 9], [3, 9])] = G * J / L * np.array([[1, -1], [-1, 1]])
    for (gdl, s), I, As in ((PLANO_XY, Iz, Asy), (PLANO_XZ, Iy, Asz)):
        kf = rigidez_flexion(E * I, L, None if As is None else G * As)
        k[np.ix_(gdl, gdl)] += np.outer(s, s) * kf
    return k


def cargas_flexion(q0, q1, L, EI, GAs=None):
    """Cargas nodales equivalentes exactas de una carga lineal de q0 (en i) a q1 (en j)."""
    dq = q1 - q0
    # Extremo libre de un voladizo empotrado en i bajo la misma carga.
    v = (q0 / 8 + dq * 11 / 120) * L**4 / EI
    giro = (q0 / 6 + dq / 8) * L**3 / EI
    if GAs is not None:
        v += (q0 / 2 + dq / 3) * L**2 / GAs
    vj, mj = rigidez_flexion(EI, L, GAs)[2:, 2:] @ [v, giro]
    vi = (q0 + dq / 2) * L - vj
    mi = (q0 / 2 + dq / 3) * L**2 - mj - vj * L
    return np.array([vi, mi, vj, mj])


def cargas_viga(q0, q1, L, E, G, Iy, Iz, Asy=None, Asz=None):
    """Cargas equivalentes (12) de una carga distribuida lineal en ejes locales."""
    p = np.zeros(12)
    p[0] = (2 * q0[0] + q1[0]) * L / 6
    p[6] = (q0[0] + 2 * q1[0]) * L / 6
    for (gdl, s), c, I, As in ((PLANO_XY, 1, Iz, Asy), (PLANO_XZ, 2, Iy, Asz)):
        # Sin inercia no hay flexión en ese plano: el modelo rechaza cargas fuera del suyo.
        if I == 0:
            continue
        p[gdl] += s * cargas_flexion(q0[c], q1[c], L, E * I, None if As is None else G * As)
    return p


def condensar(k, p, libres):
    """Condensa los grados de libertad liberados (articulaciones) del elemento."""
    if not libres:
        return k, p
    r = np.array(libres)
    a = np.setdiff1d(np.arange(12), r)
    inv = np.linalg.inv(k[np.ix_(r, r)])
    kc, pc = np.zeros_like(k), np.zeros_like(p)
    kc[np.ix_(a, a)] = k[np.ix_(a, a)] - k[np.ix_(a, r)] @ inv @ k[np.ix_(r, a)]
    pc[a] = p[a] - k[np.ix_(a, r)] @ inv @ p[r]
    return kc, pc


def sin_movimiento_rigido(d, L):
    """Desplazamientos locales (..., 12) vistos desde el nodo i, que queda en cero.

    Las fuerzas no cambian, pero k @ d deja de restar números enormes casi iguales
    cuando el elemento es muy corto o se mueve mucho sin deformarse.
    """
    r = np.zeros_like(d)
    r[..., 6:] = d[..., 6:] - d[..., :6]
    r[..., 7] -= d[..., 5] * L
    r[..., 8] += d[..., 4] * L
    return r


def recuperar(k, p, libres, u):
    """Desplazamientos locales completos, con los giros propios de las articulaciones."""
    u = u.copy()
    if libres:
        r = np.array(libres)
        a = np.setdiff1d(np.arange(12), r)
        u[r] = np.linalg.solve(k[np.ix_(r, r)], p[r] - k[np.ix_(r, a)] @ u[a])
    return u
