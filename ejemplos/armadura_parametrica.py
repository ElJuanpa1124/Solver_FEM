"""Puente de armadura Pratt definido por parámetros. Unidades: N, m, Pa."""

from myonx import FrameModel

claro, altura, tableros = 24.0, 4.0, 6  # cambia estos valores y vuelve a ejecutar
carga_por_nudo = 50e3

m = FrameModel("plane")
m.material("acero", E=200e9, nu=0.3)
m.section("cordon", A=0.006)
m.section("alma", A=0.003)

d = claro / tableros
abajo = [m.node(i * d, 0) for i in range(tableros + 1)]
arriba = [m.node(i * d, altura) for i in range(1, tableros)]

for cordon in (abajo, arriba):
    for i, j in zip(cordon, cordon[1:]):
        m.truss(i, j, "acero", "cordon")
m.truss(abajo[0], arriba[0], "acero", "cordon")
m.truss(abajo[-1], arriba[-1], "acero", "cordon")
for k, n in enumerate(arriba, start=1):
    m.truss(abajo[k], n, "acero", "alma")
    if k < tableros / 2:
        m.truss(n, abajo[k + 1], "acero", "alma")
    elif k > tableros / 2:
        m.truss(n, abajo[k - 1], "acero", "alma")

m.support(abajo[0], "ux uy")
m.support(abajo[-1], "uy")
for n in abajo[1:-1]:
    m.load(n, fy=-carga_por_nudo)

r = m.solve()
print(r.summary())
peor = max(m.elements, key=lambda e: abs(r.stress(e)))
print(f"\nMayor esfuerzo: barra {peor}, {r.stress(peor) / 1e6:.1f} MPa")
