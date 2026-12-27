"""Cambios al texto del script: parámetros, comandos nuevos y plantillas."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

TERMICOS = ("resolver_termico", "resolver_transitorio")
CALCULO = ("resolver", *TERMICOS, "mallar", "malla", "calidad")

SOLIDO = '''"""Modelo nuevo. Usa unidades coherentes, por ejemplo N, mm y MPa."""

from estructural import ModeloSolido

m = ModeloSolido()
'''
BARRAS = '''"""Estructura nueva. Usa unidades coherentes, por ejemplo N, m y Pa."""

from estructural import Modelo

m = Modelo()
'''


@dataclass
class Parametro:
    """Un número asignado a una variable al principio del script."""

    nombre: str
    texto: str
    linea: int  # desde 1
    inicio: int  # columna en caracteres
    fin: int


def _arbol(codigo):
    try:
        return ast.parse(codigo)
    except (SyntaxError, ValueError):
        return None


def _columna(linea, n):
    """El módulo ast cuenta bytes; aquí se cuentan caracteres."""
    return len(linea.encode("utf-8")[:n].decode("utf-8", "ignore"))


def es_numero(texto):
    try:
        return isinstance(ast.literal_eval(texto.strip()), (int, float)) and texto.strip() not in ("True", "False")
    except (ValueError, SyntaxError):
        return False


def parametros(codigo):
    """Las asignaciones `nombre = número` y `a, b = 1, 2` del nivel principal."""
    arbol, lineas, r = _arbol(codigo), codigo.split("\n"), []
    for s in arbol.body if arbol else ():
        if not isinstance(s, ast.Assign) or len(s.targets) != 1:
            continue
        a, b = s.targets[0], s.value
        pares = [(a, b)]
        if isinstance(a, ast.Tuple) and isinstance(b, ast.Tuple) and len(a.elts) == len(b.elts):
            pares = zip(a.elts, b.elts)
        for x, v in pares:
            if isinstance(x, ast.Name) and v.lineno == v.end_lineno:
                linea = lineas[v.lineno - 1]
                i, f = _columna(linea, v.col_offset), _columna(linea, v.end_col_offset)
                if es_numero(linea[i:f]):
                    r.append(Parametro(x.id, linea[i:f], v.lineno, i, f))
    return r


def cambiar_parametro(codigo, p: Parametro, texto):
    lineas = codigo.split("\n")
    linea = lineas[p.linea - 1]
    lineas[p.linea - 1] = linea[: p.inicio] + texto + linea[p.fin :]
    return "\n".join(lineas)


def es_expresion(texto):
    try:
        ast.parse(texto.strip(), mode="eval")
        return "\n" not in texto.strip()
    except (SyntaxError, ValueError):
        return False


def nombre_libre(codigo, base):
    """`base`, o `base2`, `base3`... si ya se usa."""
    usados = set(re.findall(r"\w+", codigo))
    n, nombre = 1, base
    while nombre in usados:
        n += 1
        nombre = f"{base}{n}"
    return nombre


def variable_del_modelo(codigo):
    """(variable, "solido" o "barras") del primer modelo que crea el script, o None."""
    arbol = _arbol(codigo)
    for s in ast.walk(arbol) if arbol else ():
        if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call) and isinstance(s.targets[0], ast.Name):
            f = s.value.func
            clase = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if clase in ("ModeloSolido", "Modelo"):
                return s.targets[0].id, "solido" if clase == "ModeloSolido" else "barras"
    return None


def _llama(sentencia, nombres):
    return any(isinstance(n, ast.Attribute) and n.attr in nombres for n in ast.walk(sentencia))


def _primera_linea(s):
    return min([s.lineno, *(d.lineno for d in getattr(s, "decorator_list", ()))])


def insertar(codigo, orden, lugar="modelo"):
    """Agrega una línea al script. Devuelve (código, número de la línea nueva).

    lugar: "modelo" la pone antes del primer cálculo, para que cuente en él; "acoplar",
    después del último cálculo térmico; "final", al final.
    """
    lineas = codigo.rstrip().split("\n") if codigo.strip() else []
    arbol = _arbol(codigo)
    cuerpo = arbol.body if arbol else []
    en = len(lineas)
    if lugar == "modelo":
        en = next((_primera_linea(s) - 1 for s in cuerpo if _llama(s, CALCULO)), en)
        # Antes del comentario que describe el cálculo.
        while 0 < en < len(lineas) and lineas[en - 1].lstrip().startswith("#"):
            en -= 1
    elif lugar == "acoplar":
        termicos = [k for k, s in enumerate(cuerpo) if _llama(s, TERMICOS)]
        desde = termicos[-1] + 1 if termicos else 0
        en = next((_primera_linea(s) - 1 for s in cuerpo[desde:] if _llama(s, ("resolver",))), en)
    lineas.insert(en, orden)
    return "\n".join(lineas) + "\n", en + 1
