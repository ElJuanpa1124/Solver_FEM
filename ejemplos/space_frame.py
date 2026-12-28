"""Single-story space frame with vertical load and wind. Units: N, m, Pa."""

from myonx import FrameModel

a, b, h = 6.0, 5.0, 3.5

m = FrameModel()
m.material("concrete", E=25e9, nu=0.2)
m.rectangular_section("column", 0.4, 0.4)
m.rectangular_section("beam", b=0.5, h=0.25)  # the vertical depth is b (local z axis)

corners = [(0, 0), (a, 0), (a, b), (0, b)]
bases = [m.node(x, y, 0) for x, y in corners]
tops = [m.node(x, y, h) for x, y in corners]
for p, c in zip(bases, tops):
    m.beam(p, c, "concrete", "column")
    m.support(p, "fixed")
beams = [m.beam(tops[i], tops[(i + 1) % 4], "concrete", "beam") for i in range(4)]
for v in beams:
    m.distributed_load(v, (0, 0, -20e3))
for c in (tops[0], tops[3]):
    m.load(c, fx=15e3)

r = m.solve()
print(r.summary())
for v in beams:
    d = r.diagram(v, 51)
    print(f"Beam {v}: My between {d['My'].min() / 1e3:.1f} and {d['My'].max() / 1e3:.1f} kN·m")
