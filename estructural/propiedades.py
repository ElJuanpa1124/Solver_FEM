"""Propiedades de los materiales, constantes o según la temperatura."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .errores import ErrorModelo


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


def tabla(nombre, v, eje="temperatura"):
    """Convierte un número o una lista de pares (x, valor) en `Tabla`."""
    if isinstance(v, Tabla):
        return v
    if isinstance(v, (bool, np.bool_, str)):
        raise ErrorModelo(f"{nombre} debe ser un número o una lista de pares ({eje}, valor), no {v!r}")
    if np.isscalar(v):
        pares = [(0.0, v)]
    else:
        try:
            pares = [(float(a), float(b)) for a, b in v]
        except (TypeError, ValueError):
            raise ErrorModelo(f"{nombre} debe ser un número o una lista de pares ({eje}, valor)") from None
    x, y = zip(*pares) if pares else ((), ())
    if not x or not all(math.isfinite(a) for a in (*x, *y)):
        raise ErrorModelo(f"{nombre} necesita valores finitos")
    if any(b <= a for a, b in zip(x, x[1:])):
        raise ErrorModelo(f"en {nombre}, los valores de {eje} deben ir en orden creciente")
    return Tabla(tuple(map(float, x)), tuple(map(float, y)))


class Serie:
    """Valor de una carga en el tiempo: un número, una tabla [(tiempo, valor), ...] o una función."""

    def __init__(self, nombre, v, minimo=-math.inf):
        self.nombre, self.minimo = nombre, minimo
        self.tabla = None if callable(v) else tabla(nombre, v, "tiempo")
        self._f = v if callable(v) else self.tabla
        self.fija = self.tabla is not None and self.tabla.constante
        for y in self.tabla.y if self.tabla else ():
            self._comprobar(y)

    def _comprobar(self, y):
        if not (math.isfinite(y) and y >= self.minimo):
            falta = "no puede ser negativo" if math.isfinite(y) else "debe ser un número finito"
            raise ErrorModelo(f"{self.nombre} {falta}")
        return y

    def __call__(self, t=None):
        if self.fija:
            return self.tabla.y[0]
        if t is None:
            otro = ", o indica segun si depende de la temperatura" if self.nombre == "h" else ""
            raise ErrorModelo(f"{self.nombre} cambia con el tiempo; usa resolver_transitorio{otro}")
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

    MODOS = ("superficie", "pelicula", "diferencia")

    def __init__(self, h, segun):
        if segun not in self.MODOS:
            raise ErrorModelo('segun debe ser "tiempo", "superficie", "pelicula" o "diferencia"')
        self.segun, self._referencias = segun, {}
        self.tabla = None if callable(h) else tabla("h", h)
        self._f = h if callable(h) else self.tabla
        if self.tabla and min(self.tabla.y) < 0:
            raise ErrorModelo("h no puede ser negativo")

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
                raise ErrorModelo(f"la función de h no da un número con temperaturas como {x.flat[0]:.4g}: {e}") from e
        return np.broadcast_to(h, x.shape)

    def _valor(self, x):
        """h en `x`. Si sale negativo cuenta como cero: puede pasar a medio cálculo y no en la solución."""
        h = self._evaluar(x)
        malo = ~np.isfinite(h)
        if malo.any():
            raise ErrorModelo(f"h debe ser un número finito; no lo es con {self._nombre()} {x[malo][0]:.4g}")
        return np.maximum(h, 0.0)

    def _nombre(self):
        return "una diferencia de" if self.segun == "diferencia" else "una temperatura de"

    def _argumento(self, T, Ta):
        return {"superficie": T, "pelicula": (T + Ta) / 2, "diferencia": np.abs(T - Ta)}[self.segun]

    def __call__(self, T, Ta):
        return self._valor(self._argumento(T, Ta))

    def revisar(self, T, Ta):
        """Comprueba que h no sea negativo en la solución."""
        x = self._argumento(T, Ta)
        mal = self._evaluar(x) < 0
        if mal.any():
            raise ErrorModelo(f"h no puede ser negativo; lo es con {self._nombre()} {x[mal][0]:.4g}")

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
        dx = {"superficie": 1.0, "pelicula": 0.5, "diferencia": np.sign(T - Ta)}[self.segun]
        return np.maximum(h + dh * dx * (T - Ta), np.maximum(0.1 * h, 1e-6 * self.referencia(Ta)))

    def referencia(self, Ta):
        """Un valor representativo de h, para empezar a iterar."""
        if self.tabla:
            return max(self.tabla.y)
        if Ta not in self._referencias:
            self._referencias[Ta] = self._muestrear(0.0 if self.segun == "diferencia" else Ta)
        return self._referencias[Ta]

    def _muestrear(self, base):
        """El mayor h cerca del fluido; donde la función no sirve se ignora, quizá nunca llegue ahí."""
        valores = []
        for d in (0.0, 1.0, 10.0, 100.0, 1000.0):
            if d == 1000.0 and valores and max(valores) > 0:
                break
            try:
                with np.errstate(all="ignore"):
                    h = float(self._evaluar(np.array([base + d]))[0])
            except ErrorModelo:
                continue
            if math.isfinite(h):
                valores.append(h)
        if valores and max(valores) < 0:
            raise ErrorModelo("h no puede ser negativo")
        return max(valores, default=0.0) or 1.0


@dataclass(frozen=True)
class MaterialSolido:
    """Propiedades de un material. Cada una es un número o una `Tabla` según la temperatura."""

    E: Tabla | float | None = None
    nu: Tabla | float = 0.3
    densidad: Tabla | float | None = None
    conductividad: Tabla | float | None = None
    calor_especifico: Tabla | float | None = None
    dilatacion: Tabla | float | None = None
    # Temperatura desde la que se midió la dilatación; None es la del modelo sin esfuerzos.
    T_dilatacion: float | None = None

    def __post_init__(self):
        for n in ("E", "nu", "densidad", "conductividad", "calor_especifico", "dilatacion"):
            v = getattr(self, n)
            if v is not None:
                object.__setattr__(self, n, tabla(n, v))
        Td = self.T_dilatacion
        if Td is not None and (isinstance(Td, (bool, str)) or not math.isfinite(Td)):
            raise ErrorModelo("T_dilatacion debe ser un número finito")
        for n in ("E", "conductividad", "calor_especifico"):
            v = getattr(self, n)
            if v is not None and min(v.y) <= 0:
                raise ErrorModelo(f"{n} debe ser mayor que cero")
        if not (min(self.nu.y) > -1 and max(self.nu.y) < 0.5):
            raise ErrorModelo("nu debe ser mayor que -1 y menor que 0.5")
        if self.densidad is not None and min(self.densidad.y) < 0:
            raise ErrorModelo("la densidad no puede ser negativa")
        if self.densidad is not None and not self.densidad.constante:
            raise ErrorModelo("la densidad es constante: la masa no cambia al calentarse")

    @property
    def rho(self):
        return self.densidad.y[0] if self.densidad else 0.0

    @property
    def elastico_constante(self):
        return self.E.constante and self.nu.constante

    def D(self, T=None):
        """Matriz elástica (6, 6), o (elementos, 6, 6) si depende de la temperatura."""
        if self.E is None:
            raise ErrorModelo("falta el módulo de elasticidad E de un material")
        if self.elastico_constante:
            E, nu = np.array(self.E.y[0]), np.array(self.nu.y[0])
        elif T is None:
            raise ErrorModelo(
                "las propiedades elásticas dependen de la temperatura; indica cuál con aplicar_temperatura"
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
        if self.dilatacion is None:
            raise ErrorModelo("falta la dilatación de un material para calcular con temperaturas")
        if self.T_dilatacion is None:
            return self.dilatacion(T) * (T - T0)
        Td = self.T_dilatacion
        return self.dilatacion(T) * (T - Td) - self.dilatacion(T0) * (T0 - Td)
