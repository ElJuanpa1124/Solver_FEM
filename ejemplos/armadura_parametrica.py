"""Puente de armadura Pratt definido por parámetros. Unidades: N, m, Pa."""

from estructural import Modelo

claro, altura, tableros = 24.0, 4.0, 6  # cambia estos valores y vuelve a ejecutar
carga_por_nudo = 50e3

m = Modelo("plano")
m.material("acero", E=200e9, nu=0.3)
m.seccion("cordon", A=0.006)
m.seccion("alma", A=0.003)

d = claro / tableros
abajo = [m.nodo(i * d, 0) for i in range(tableros + 1)]
arriba = [m.nodo(i * d, altura) for i in range(1, tableros)]

for cordon in (abajo, arriba):
    for i, j in zip(cordon, cordon[1:]):
        m.barra(i, j, "acero", "cordon")
m.barra(abajo[0], arriba[0], "acero", "cordon")
m.barra(abajo[-1], arriba[-1], "acero", "cordon")
for k, n in enumerate(arriba, start=1):
    m.barra(abajo[k], n, "acero", "alma")
    if k < tableros / 2:
        m.barra(n, abajo[k + 1], "acero", "alma")
    elif k > tableros / 2:
        m.barra(n, abajo[k - 1], "acero", "alma")

m.apoyo(abajo[0], "ux uy")
m.apoyo(abajo[-1], "uy")
for n in abajo[1:-1]:
    m.carga(n, fy=-carga_por_nudo)

r = m.resolver()
print(r.resumen())
peor = max(m.elementos, key=lambda e: abs(r.esfuerzo(e)))
print(f"\nMayor esfuerzo: barra {peor}, {r.esfuerzo(peor) / 1e6:.1f} MPa")
