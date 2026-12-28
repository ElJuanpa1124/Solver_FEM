"""Propiedades de los materiales, constantes o según la temperatura."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .archivos import PROPIEDADES, leer_propiedad, localizar
from .errores import ModelError
from .informe import informar


@dataclass(frozen=True)
class Tabla:
    """Valor que varía linealmente entre puntos y queda constante fuera de ellos."""

    x: tuple[float, ...]
    y: tuple[float, ...]

    def __call__(self, x):
        return np.interp(x, self.x, self.y)

    def integral(self, x):
        """Integral desde el primer punto hasta `x`."""
        a, b = np.array(self.x), np.array(self.y)
        acumulada = np.r_[0.0, np.cumsum(np.diff(a) * (b[1:] + b[:-1]) / 2)]
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(a, x) - 1, 0, len(a) - 1)
        y = self(x)
        return np.where(x <= a[0], (x - a[0]) * b[0], acumulada[i] + (x - a[i]) * (b[i] + y) / 2)

    @property
    def constante(self):
        return min(self.y) == max(self.y)


def tabla(name, v, axis="temperature"):
    """Convierte un número o una lista de pares (x, valor) en `Tabla`."""
    if isinstance(v, Tabla):
        return v
    if isinstance(v, (bool, np.bool_, str)):
        raise ModelError(f"{name} must be a number or a list of ({axis}, value) pairs, not {v!r}")
    if np.isscalar(v):
        pares = [(0.0, v)]
    else:
        try:
            pares = [(float(a), float(b)) for a, b in v]
        except (TypeError, ValueError):
            raise ModelError(f"{name} must be a number or a list of ({axis}, value) pairs") from None
    x, y = zip(*pares) if pares else ((), ())
    if not x or not all(math.isfinite(a) for a in (*x, *y)):
        raise ModelError(f"{name} needs finite values")
    if any(b <= a for a, b in zip(x, x[1:])):
        raise ModelError(f"in {name}, the values of {axis} must be in increasing order")
    return Tabla(tuple(map(float, x)), tuple(map(float, y)))


class Producto:
    """Producto de dos tablas, con su integral exacta. Sirve para la capacidad térmica, densidad por calor específico."""

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.x = np.unique(np.r_[a.x, b.x])
        self._acumulada = np.r_[0.0, np.cumsum(self._tramo(self.x[:-1], self.x[1:]))]

    def __call__(self, x):
        return self.a(x) * self.b(x)

    def _tramo(self, p, q):
        """Regla de Simpson: exacta, porque en cada tramo el producto es de segundo grado."""
        return (q - p) * (self(p) + 4 * self((p + q) / 2) + self(q)) / 6

    def integral(self, x):
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(self.x, x) - 1, 0, len(self.x) - 1)
        return self._acumulada[i] + self._tramo(self.x[i], x)

    @property
    def constante(self):
        return self.a.constante and self.b.constante


def _de_archivo(name, ruta):
    """Lee la tabla de una propiedad y cuenta lo que leyó."""
    c = leer_propiedad(localizar(ruta), name)
    ut, uy = c.unidades
    informar(
        f"{PROPIEDADES[name][1]} from {Path(ruta).name}: {len(c.T)} points, {c.T[0]:g} to {c.T[-1]:g} {ut}".rstrip()
        + f", {min(c.y):.5g} to {max(c.y):.5g} {uy}".rstrip()
    )
    return Tabla(c.T, c.y)


class Serie:
    """Valor de una carga en el tiempo: un número, una tabla [(tiempo, valor), ...] o una función."""

    def __init__(self, name, v, min_size=-math.inf):
        self.name, self.min_size = name, min_size
        self.tabla = None if callable(v) else tabla(name, v, "time")
        self._f = v if callable(v) else self.tabla
        self.fija = self.tabla is not None and self.tabla.constante
        for y in self.tabla.y if self.tabla else ():
            self._comprobar(y)

    def _comprobar(self, y):
        if not (math.isfinite(y) and y >= self.min_size):
            falta = "cannot be negative" if math.isfinite(y) else "must be a finite number"
            raise ModelError(f"{self.name} {falta}")
        return y

    def __call__(self, t=None):
        if self.fija:
            return self.tabla.y[0]
        if t is None:
            otro = ", or set varies_with if it depends on temperature" if self.name == "h" else ""
            raise ModelError(f"{self.name} changes with time; use solve_transient{otro}")
        return self._comprobar(float(self._f(t)))

    def media(self, a, b):
        """Valor medio entre dos instantes: exacto en una tabla, con ocho puntos de Gauss en una función."""
        if self.fija:
            return self.tabla.y[0]
        if self.tabla:
            return float(self.tabla.integral(b) - self.tabla.integral(a)) / (b - a)
        x, w = np.polynomial.legendre.leggauss(8)
        return float(sum(wi * self((a + b + xi * (b - a)) / 2) for xi, wi in zip(x, w))) / 2


class Pelicula:
    """Coeficiente de convección que depende de la temperatura: una tabla [(temperatura, h), ...] o una función.

    `segun` dice qué temperatura se usa: la de la "superficie", la de la "pelicula" (media entre
    superficie y fluido) o la "diferencia" entre ambas, sin signo.
    """

    MODOS = ("surface", "film", "difference")

    def __init__(self, h, varies_with):
        if varies_with not in self.MODOS:
            raise ModelError('varies_with must be "time", "surface", "film" or "difference"')
        self.varies_with, self._referencias = varies_with, {}
        self.tabla = None if callable(h) else tabla("h", h)
        self._f = h if callable(h) else self.tabla
        if self.tabla and min(self.tabla.y) < 0:
            raise ModelError("h cannot be negative")

    def _evaluar(self, x):
        if self.tabla:
            return self.tabla(x)
        try:
            h = np.asarray(self._f(x.copy()), float)
            if h.shape not in ((), x.shape):
                raise ValueError
        except Exception:  # puede ser una función que solo acepta un número a la vez
            try:
                h = np.array([float(self._f(float(v))) for v in x.ravel()]).reshape(x.shape)
            except Exception as e:
                raise ModelError(f"the function for h does not return a number at temperatures such as {x.flat[0]:.4g}: {e}") from e
        return np.broadcast_to(h, x.shape)

    def _valor(self, x):
        """h en `x`. Si sale negativo cuenta como cero: puede pasar a medio cálculo y no en la solución."""
        h = self._evaluar(x)
        malo = ~np.isfinite(h)
        if malo.any():
            raise ModelError(f"h must be a finite number; it is not at {self._nombre()} {x[malo][0]:.4g}")
        return np.maximum(h, 0.0)

    def _nombre(self):
        return "a temperature difference of" if self.varies_with == "difference" else "a temperature of"

    def _argumento(self, T, Ta):
        return {"surface": T, "film": (T + Ta) / 2, "difference": np.abs(T - Ta)}[self.varies_with]

    def __call__(self, T, Ta):
        return self._valor(self._argumento(T, Ta))

    def revisar(self, T, Ta):
        """Comprueba que h no sea negativo en la solución."""
        x = self._argumento(T, Ta)
        mal = self._evaluar(x) < 0
        if mal.any():
            raise ModelError(f"h cannot be negative; it is at {self._nombre()} {x[mal][0]:.4g}")

    def pendiente(self, T, Ta):
        """Derivada de h (T - Ta) respecto a T, sin bajar de una parte de h para no perder la sujeción."""
        x = self._argumento(T, Ta)
        h = self._valor(x)
        if self.tabla:
            a, b = np.array(self.tabla.x), np.array(self.tabla.y)
            tramos = np.r_[0.0, np.diff(b) / np.diff(a), 0.0]
            dh = tramos[np.searchsorted(a, x, side="right")]
        else:
            paso = 1e-4 * (1 + np.abs(x))
            dh = (self._valor(x + paso) - h) / paso
        dx = {"surface": 1.0, "film": 0.5, "difference": np.sign(T - Ta)}[self.varies_with]
        return np.maximum(h + dh * dx * (T - Ta), np.maximum(0.1 * h, 1e-6 * self.referencia(Ta)))

    def referencia(self, Ta):
        """Un valor representativo de h, para empezar a iterar."""
        if self.tabla:
            return max(self.tabla.y)
        if Ta not in self._referencias:
            self._referencias[Ta] = self._muestrear(0.0 if self.varies_with == "difference" else Ta)
        return self._referencias[Ta]

    def _muestrear(self, base):
        """El mayor h cerca del fluido; donde la función no sirve se ignora, quizá nunca llegue ahí."""
        values = []
        for d in (0.0, 1.0, 10.0, 100.0, 1000.0):
            if d == 1000.0 and values and max(values) > 0:
                break
            try:
                with np.errstate(all="ignore"):
                    h = float(self._evaluar(np.array([base + d]))[0])
            except ModelError:
                continue
            if math.isfinite(h):
                values.append(h)
        if values and max(values) < 0:
            raise ModelError("h cannot be negative")
        return max(values, default=0.0) or 1.0


@dataclass(frozen=True)
class MaterialSolido:
    """Propiedades de un material. Cada una es un número, una `Tabla` según la temperatura o un archivo con ella."""

    E: Tabla | float | None = None
    nu: Tabla | float = 0.3
    density: Tabla | float | None = None
    conductivity: Tabla | float | None = None
    specific_heat: Tabla | float | None = None
    expansion: Tabla | float | None = None
    # Temperatura desde la que se midió la dilatación; None es la del modelo sin esfuerzos.
    T_expansion: float | None = None

    def __post_init__(self):
        for n in ("E", "nu", "density", "conductivity", "specific_heat", "expansion"):
            v = getattr(self, n)
            if v is not None:
                object.__setattr__(self, n, _de_archivo(n, v) if isinstance(v, (str, Path)) else tabla(n, v))
        Td = self.T_expansion
        if Td is not None and (isinstance(Td, (bool, str)) or not math.isfinite(Td)):
            raise ModelError("T_expansion must be a finite number")
        for n in ("E", "conductivity", "specific_heat"):
            v = getattr(self, n)
            if v is not None and min(v.y) <= 0:
                raise ModelError(f"{n} must be greater than zero")
        if not (min(self.nu.y) > -1 and max(self.nu.y) < 0.5):
            raise ModelError("nu must be greater than -1 and less than 0.5")
        if self.density is not None and min(self.density.y) < 0:
            raise ModelError("the density cannot be negative")

    def rho(self, T=None):
        """Densidad a la temperatura T; cero si el material no la tiene."""
        if self.density is None:
            return 0.0
        if self.density.constante:
            return self.density.y[0]
        if T is None:
            raise ModelError("the density depends on temperature; specify it with apply_temperature")
        return self.density(T)

    @property
    def capacidad(self):
        """Calor por unidad de volumen y grado, según la temperatura."""
        if self.density.constante:
            return Tabla(self.specific_heat.x, tuple(self.density.y[0] * c for c in self.specific_heat.y))
        return Producto(self.density, self.specific_heat)

    @property
    def elastico_constante(self):
        return self.E.constante and self.nu.constante

    def D(self, T=None):
        """Matriz elástica (6, 6), o (elementos, 6, 6) si depende de la temperatura."""
        if self.E is None:
            raise ModelError("a material has no Young's modulus E")
        if self.elastico_constante:
            E, nu = np.array(self.E.y[0]), np.array(self.nu.y[0])
        elif T is None:
            raise ModelError(
                "the elastic properties depend on temperature; specify it with apply_temperature"
            )
        else:
            E, nu = self.E(T), self.nu(T)
        la, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        D = np.zeros((*E.shape, 6, 6))
        D[..., :3, :3] = la[..., None, None]
        for i in range(3):
            D[..., i, i] += 2 * mu
            D[..., i + 3, i + 3] = mu
        return D

    def deformacion_termica(self, T, T0):
        """Dilatación libre al pasar de T0 a T, con el coeficiente secante de la tabla."""
        if self.expansion is None:
            raise ModelError("a material has no thermal expansion coefficient, needed to solve with temperatures")
        if self.T_expansion is None:
            return self.expansion(T) * (T - T0)
        Td = self.T_expansion
        return self.expansion(T) * (T - Td) - self.expansion(T0) * (T0 - Td)
