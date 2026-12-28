# Validation report

The program compares its results with exact solutions, published cases (NAFEMS) and examples from the book by Kattan, *MATLAB Guide to Finite Elements*. There are 59 cases and 333 values, and all of them meet their tolerance.

To repeat it: `myonx.exe --validate --detail`. Every value is listed in [reporte_validacion.txt](../reporte_validacion.txt).

The difference is the largest of the case, relative to the reference. In the examples from the book it includes the rounding of the printed values. Values whose reference is zero are not in that column: they are compared with their own tolerance.

## Beams and trusses

| Case | Values | Largest difference |
|---|---:|---:|
| Kattan 5.1: plane truss | 9 | 2.5% |
| Kattan 5.2: plane truss with an inclined support | 14 | 0.028% |
| Kattan 6.1: space truss | 15 | 5% |
| Kattan 7.1: beam with a point load | 14 | 0.0064% |
| Kattan 7.2: continuous beam with a distributed load | 15 | 0.9% |
| Kattan 8.1: plane frame | 30 | 2.1% |
| Kattan 8.2: plane frame with a distributed load | 18 | 0.063% |
| Kattan 9.1: grid | 15 | 3% |
| Kattan 10.1: space frame | 24 | 4.9% |
| Exact: cantilever with shear deformation and triangular load | 3 | below 0.001% |
| Exact: simply supported beam, midspan deflection and moment | 3 | below 0.001% |
| Exact: fixed-hinged beam | 3 | below 0.001% |

## Solids

| Case | Values | Largest difference |
|---|---:|---:|
| Kattan 15.1: plate with five linear tetrahedra | 30 | 12% |
| Exact: uniform stress in an irregular mesh of tet4 | 4 | below 0.001% |
| Exact: uniform stress in an irregular mesh of tet10 | 4 | below 0.001% |
| Exact: uniform stress in an irregular mesh of hex8 | 4 | below 0.001% |
| Exact: uniform stress in an irregular mesh of hex20 | 4 | below 0.001% |
| Exact: uniform stress in an irregular mesh of pri6 | 4 | below 0.001% |
| Exact: uniform stress in an irregular mesh of pri15 | 4 | below 0.001% |
| Exact: uniform stress in an irregular mesh of pir5 | 4 | below 0.001% |
| Exact: uniform stress in an irregular mesh of pir13 | 4 | below 0.001% |
| Kattan 16.1 (problem statement): plate in tension, one brick | 4 | below 0.001% |
| Cantilever in bending with linear and quadratic hexahedra, and tetrahedra | 6 | 0.33% |
| Lamé: thick-walled tube with internal pressure (hexahedra) | 3 | 0.79% |
| Lamé: tube rotated 25° with inclined frictionless supports (tetrahedra) | 3 | 0.14% |
| Lamé: nearly incompressible tube, nu = 0.4999 (linear hexahedra) | 2 | 0.23% |
| NAFEMS LE10: elliptic thick plate under pressure | 1 | 0.75% |
| Bar in torsion with a moment on its face | 3 | 0.29% |
| Two-material bar with bonded faces | 5 | below 0.001% |
| Hanging column under self-weight | 3 | below 0.001% |
| Water pressure on a wall (variable load) | 2 | below 0.001% |

## Thermal and thermomechanical

| Case | Values | Largest difference |
|---|---:|---:|
| Two-material wall with convection on both faces | 4 | below 0.001% |
| Tube with prescribed wall temperatures | 2 | 0.019% |
| NAFEMS T4: conduction with convection on two faces | 1 | 0.15% |
| Temperature-dependent conductivity with heat generation | 4 | below 0.001% |
| NAFEMS T3: transient with sinusoidal temperature | 1 | 0.044% |
| Plate cooled by convection, transient | 2 | below 0.001% |
| Temperature-dependent specific heat: energy conservation | 1 | below 0.001% |
| Free expansion: deformation without stress | 8 | below 0.001% |
| Bar fixed at both ends and heated, temperature-dependent E | 2 | below 0.001% |
| Bar with a gradient: computed temperature, temperature-dependent E and expansion | 1 | below 0.001% |
| Tube with a radial gradient: Timoshenko thermal stresses | 2 | 0.46% |
| Heated bimetallic plate (Timoshenko) | 1 | 0.024% |
| Natural convection: h as a function of the temperature difference | 2 | below 0.001% |
| Cooling of a small cube by natural convection | 2 | 0.029% |

## Mesh methods

| Case | Values | Largest difference |
|---|---:|---:|
| Exact: linear temperature and free expansion with mapped mesh next to tetrahedra | 4 | below 0.001% |
| Exact: linear temperature and free expansion with automatic mesh | 4 | below 0.001% |
| Exact: linear temperature and free expansion with sweep with prisms | 4 | below 0.001% |
| Exact: linear temperature and free expansion with Frontal and HXT tetrahedra | 4 | below 0.001% |
| Exact: linear temperature and free expansion with quadrilaterals on one face | 4 | below 0.001% |
| Exact: linear temperature and free expansion with inflation layers | 4 | below 0.001% |
| Exact: linear temperature and free expansion with tetrahedra split into hexahedra | 4 | below 0.001% |
| Exact: linear temperature and free expansion with separately meshed solids | 4 | below 0.001% |
| Lamé: half tube with straight sweep | 2 | 0.31% |
| Lamé: half tube with sweep revolved 180° | 2 | 0.35% |
| Lamé: half tube with inflation layers next to the pressure | 2 | 0.099% |
| Lamé: half tube with automatic mesh | 2 | 0.59% |
| Lamé: half tube with tetrahedra split into hexahedra | 2 | 0.16% |
| Mesh graded toward a suddenly heated face | 1 | 0.19% |

## Notes

- **Kattan 5.2:** the printed stresses of members 2, 4 and 6 do not satisfy equilibrium. The reference for those members was computed from equilibrium.
- **Kattan 16.1:** the book reaches a singular matrix and discards its result. The reference is the exact solution.
- **Examples from the book with differences of 1% to 12%:** they come from the printed rounding. For example, the book gives -4e-9 where the program obtains -3.503e-9.
- In the other solid cases, the difference depends on the mesh size used in the test and decreases with refinement.
