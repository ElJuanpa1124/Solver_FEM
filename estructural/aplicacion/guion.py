"""Cambios al texto del script: parámetros, comandos nuevos y plantillas."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from ..errores import ErrorModelo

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


def cuantos(texto):
    """Cuántos argumentos forma el texto dentro de una llamada; 0 si no se entiende."""
    try:
        # compile rechaza lo que ast.parse deja pasar, como un argumento con nombre repetido.
        arbol = compile(f"f({texto}\n)", "campo", "eval", ast.PyCF_ONLY_AST)
        compile(f"f({texto}\n)", "campo", "eval")
    except (SyntaxError, ValueError):
        return 0
    f = arbol.body
    if "\n" in texto or not isinstance(f, ast.Call) or not isinstance(f.func, ast.Name) or f.keywords:
        return 0
    return 0 if any(isinstance(a, ast.Starred) for a in f.args) else len(f.args)


def nombre_libre(codigo, base):
    """`base`, o `base2`, `base3`... si ya se usa."""
    usados = set(re.findall(r"\w+", codigo))
    n, nombre = 1, base
    while nombre in usados:
        n += 1
        nombre = f"{base}{n}"
    return nombre


def _bloques(s):
    """Los bloques de sentencias de un if, for, while, with o try; ninguno si define algo."""
    if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return []
    r = [getattr(s, n) for n in ("body", "orelse", "finalbody") if getattr(s, n, None)]
    return r + [h.body for h in getattr(s, "handlers", ())]


def _sentencias(bloque):
    for s in bloque:
        yield s
        for b in _bloques(s):
            yield from _sentencias(b)


def variable_del_modelo(codigo):
    """(variable, "solido" o "barras") del primer modelo que crea el script, o None.

    No cuenta los que se crean dentro de una función: ahí no se puede agregar una línea.
    """
    arbol = _arbol(codigo)
    for s in _sentencias(arbol.body if arbol else ()):
        if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call) and isinstance(s.targets[0], ast.Name):
            f = s.value.func
            clase = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if clase in ("ModeloSolido", "Modelo"):
                return s.targets[0].id, "solido" if clase == "ModeloSolido" else "barras"
    return None


def _llama(s, nombres):
    """Si la sentencia llama a un método al ejecutarse, no solo al definir una función."""
    if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return False
    if isinstance(s, ast.Attribute) and s.attr in nombres:
        return True
    return any(_llama(n, nombres) for n in ast.iter_child_nodes(s))


def _define(s, variable):
    """Si la sentencia asigna la variable, sin contar los bloques que tenga dentro."""
    destinos = s.targets if isinstance(s, ast.Assign) else [getattr(s, "target", None)]
    return any(isinstance(n, ast.Name) and n.id == variable for d in destinos if d is not None for n in ast.walk(d))


def _bloque_de(bloque, variable):
    """(bloque, posición siguiente a la que define la variable), o None."""
    for k, s in enumerate(bloque):
        if _define(s, variable) and isinstance(s, (ast.Assign, ast.AnnAssign)):
            return bloque, k + 1
        for b in _bloques(s):
            if r := _bloque_de(b, variable):
                return r
    return None


def _usa_funciones(s, funciones):
    """Si llama a una función del script que hace un cálculo."""
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in funciones for n in ast.walk(s))


def _primera_linea(s):
    return min([s.lineno, *(d.lineno for d in getattr(s, "decorator_list", ()))])


def insertar(codigo, orden, lugar="modelo", variable="m"):
    """Agrega una línea al script. Devuelve (código, número de la línea nueva).

    lugar: "modelo" la pone después de crear el modelo y antes de su primer cálculo, para
    que cuente en él; "acoplar", después del último cálculo térmico; "final", al final.
    """
    lineas = codigo.rstrip().split("\n") if codigo.strip() else []
    arbol = _arbol(codigo)
    if arbol is None:
        raise ErrorModelo("el script tiene un error de sintaxis; corrígelo antes de agregar comandos")
    encontrado = _bloque_de(arbol.body, variable)
    if encontrado is None:
        raise ErrorModelo(f"el script no define {variable} fuera de una función; escribe el comando a mano")
    bloque, desde = encontrado
    funciones = {
        s.name for s in arbol.body
        if isinstance(s, ast.FunctionDef) and any(isinstance(n, ast.Attribute) and n.attr in CALCULO for n in ast.walk(s))
    }  # fmt: skip
    resto = bloque[desde:]

    def linea_de(sentencias, nombres, con_funciones=False):
        return next(
            (
                _primera_linea(s) - 1
                for s in sentencias
                if _llama(s, nombres) or (con_funciones and _usa_funciones(s, funciones))
            ),
            None,
        )

    fin = bloque[-1].end_lineno
    if lugar == "modelo":
        en = linea_de(resto, CALCULO, True)
    elif lugar == "acoplar":
        termicos = [k for k, s in enumerate(resto) if _llama(s, TERMICOS)]
        en = linea_de(resto[termicos[-1] + 1 if termicos else 0 :], ("resolver",))
    else:
        en = None
    if en is None:
        # Al final del nivel principal quedan también los comentarios; en un bloque, no.
        en = len(lineas) if bloque is arbol.body else fin
    else:
        # Antes del comentario que describe el cálculo.
        while en > 0 and lineas[en - 1].lstrip().startswith("#"):
            en -= 1
    sangria = lineas[bloque[0].lineno - 1][: bloque[0].col_offset] if bloque is not arbol.body else ""
    orden = sangria + orden
    lineas.insert(en, orden)
    return "\n".join(lineas) + "\n", en + 1
