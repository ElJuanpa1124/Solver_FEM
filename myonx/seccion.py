"""Propiedades de una sección transversal a partir de su contorno.

Los contornos son listas de lazos (n, 2) con las coordenadas (y, z): primero el exterior y luego los huecos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .errores import ModelError
from .formas import FORMAS


def momentos(lazos):
    """(área, centroide, [Iyy, Izz, Iyz] respecto al centroide); Iyy es la integral de z², e Izz la de y²."""
    s = np.zeros(6)
    for k, lazo in enumerate(lazos):
        y, z = np.asarray(lazo, float).T
        y1, z1 = np.roll(y, -1), np.roll(z, -1)
        c = y * z1 - y1 * z
        m = np.array([
            c.sum() / 2, ((y + y1) * c).sum() / 6, ((z + z1) * c).sum() / 6,
            ((z * z + z * z1 + z1 * z1) * c).sum() / 12, ((y * y + y * y1 + y1 * y1) * c).sum() / 12,
            ((y * z1 + 2 * y * z + 2 * y1 * z1 + y1 * z) * c).sum() / 24,
        ])  # fmt: skip
        s += m * (np.sign(m[0]) if k == 0 else -np.sign(m[0]))
    A = s[0]
    if not A > 0:
        raise ModelError("the outline of the section encloses no area")
    y, z = s[1:3] / A
    return float(A), np.array([y, z]), s[3:] - A * np.array([z * z, y * y, y * z])


def principales(Iyy, Izz, Iyz):
    """(Iz, Iy, giro): inercias principales y cuánto giran sus ejes, de y hacia z.

    El giro es el menor posible: el eje y principal es el más cercano al eje y de la sección.
    """
    if abs(Iyz) <= 1e-9 * (Iyy + Izz):
        return float(Izz), float(Iyy), 0.0
    if abs(Izz - Iyy) <= 1e-9 * (Iyy + Izz):  # un ángulo de lados iguales: 45 grados, con la mayor inercia en Iz
        a = math.copysign(math.pi / 4, Iyz)
    else:
        a = 0.5 * math.atan(2 * Iyz / (Izz - Iyy))
    c, s = math.cos(a), math.sin(a)
    return (
        float(Izz * c * c + Iyy * s * s + 2 * Iyz * s * c), float(Iyy * c * c + Izz * s * s - 2 * Iyz * s * c), a,
    )  # fmt: skip


def girar(puntos, a):
    """Las coordenadas de los puntos en unos ejes girados un ángulo `a`, de y hacia z."""
    c, s = math.cos(a), math.sin(a)
    return np.asarray(puntos, float) @ np.array([[c, -s], [s, c]])


@dataclass
class Propiedades:
    A: float
    Iy: float
    Iz: float
    J: float
    Asy: float
    Asz: float
    giro: float  # de los ejes principales, a los que se refieren las inercias
    contorno: list = field(default_factory=list)  # con el origen en el centroide, en los ejes de la sección


def _mallar(lazos, talla):
    """Triángulos de seis nodos de la sección, con un modelo de Gmsh que se borra al terminar."""
    import gmsh

    if not gmsh.isInitialized():
        gmsh.initialize(interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
    antes = gmsh.model.getCurrent()
    gmsh.model.add("seccion")
    g, opciones = gmsh.model.geo, {"Mesh.MeshSizeMax": talla, "Mesh.MeshSizeMin": 0, "Mesh.Algorithm": 6, "Mesh.RecombineAll": 0,
                                   "Mesh.ElementOrder": 1, "Mesh.MeshSizeFromPoints": 0, "Mesh.MeshSizeExtendFromBoundary": 1,
                                   "Mesh.MeshSizeFromCurvature": 0}  # fmt: skip
    previas = {k: gmsh.option.getNumber(k) for k in opciones}
    try:
        for k, v in opciones.items():
            gmsh.option.setNumber(k, v)
        vueltas = []
        for lazo in lazos:
            p = [g.addPoint(y, z, 0) for y, z in lazo]
            vueltas.append(g.addCurveLoop([g.addLine(a, b) for a, b in zip(p, p[1:] + p[:1])]))
        g.addPlaneSurface(vueltas)
        g.synchronize()
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(2)
        ids, x, _ = gmsh.model.mesh.getNodes()
        tipos, _, con = gmsh.model.mesh.getElements(2)
        lugar = np.zeros(int(ids.max()) + 1, int)
        lugar[ids.astype(int)] = np.arange(len(ids))
        return x.reshape(-1, 3)[:, :2], lugar[con[list(tipos).index(9)].astype(int)].reshape(-1, 6)
    except Exception as e:
        raise ModelError(f"the section could not be meshed: {e}") from None
    finally:
        gmsh.model.setCurrent("seccion")
        gmsh.model.remove()
        for k, v in previas.items():
            gmsh.option.setNumber(k, v)
        if antes:
            gmsh.model.setCurrent(antes)


def propiedades(lazos):
    """Área, inercias principales, constante de torsión y áreas de cortante.

    La torsión sale de la función de alabeo de Saint-Venant y el cortante, de la energía de los esfuerzos
    que lo equilibran sin el efecto de Poisson. Las dos se resuelven con elementos finitos en la sección.
    """
    A, c, I = momentos(lazos)
    lazos = [np.asarray(x, float) - c for x in lazos]
    y, z = lazos[0].T
    if (y * np.roll(z, -1) - np.roll(y, -1) * z).sum() < 0:
        lazos = [x[::-1] for x in lazos]  # así los triángulos salen con área positiva
    Iz, Iy, giro = principales(*I)
    ejes = [girar(x, giro) for x in lazos]
    escala = math.sqrt(A)
    perimetro = sum(np.linalg.norm(x - np.roll(x, 1, 0), axis=1).sum() for x in ejes)
    # Dos veces el área entre el perímetro es el espesor de una sección delgada.
    x, con = _mallar([p / escala for p in ejes], max(min(1.5 * A / perimetro, 0.12 * escala), perimetro / 1500) / escala)
    f, n = FORMAS["tri6"], len(x)
    X = x[con]
    K, b = sp.csr_matrix((n, n)), np.zeros((n, 3))
    puntos = []
    for p, w in zip(*f.integracion):
        N, dN = f.N(p)[0], f.dN(p)[0]
        jac = np.einsum("eni,nj->eij", X, dN)
        dA = np.linalg.det(jac) * w
        B = np.einsum("nj,eji->eni", dN, np.linalg.inv(jac))
        q = X.transpose(0, 2, 1) @ N
        puntos.append((B, dA, q))
        k = np.einsum("e,eni,emi->enm", dA, B, B)
        K = K + sp.coo_matrix((k.ravel(), (np.repeat(con, 6, 1).ravel(), np.tile(con, (1, 6)).ravel())), (n, n)).tocsr()
        # Torsión: grad(w) = (z, -y) más el esfuerzo. Cortante en y o en z: -div(grad f) = y / Iz o z / Iy.
        np.add.at(b[:, 0], con, dA[:, None] * (B[..., 0] * q[:, 1:] - B[..., 1] * q[:, :1]))
        for j in (0, 1):
            np.add.at(b[:, 1 + j], con, (dA * q[:, j])[:, None] * N)
    b -= b.mean(0)
    # La solución queda determinada al fijar un nodo.
    u = np.zeros((n, 3))
    u[1:] = splu(K[1:, 1:].tocsc()).solve(b[1:])
    energia = np.einsum("ij,ij->j", u, b)
    polar = sum((dA * (q**2).sum(1)).sum() for _, dA, q in puntos)
    J = polar - energia[0]
    Asy, Asz = ((i / escala**4) ** 2 / e for i, e in zip((Iz, Iy), energia[1:]))
    return Propiedades(A, Iy, Iz, J * escala**4, Asy * escala**2, Asz * escala**2, giro, lazos)
