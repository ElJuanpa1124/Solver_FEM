# Myon-X

<img src="recursos/portada.png" alt="Myon-X, Thermomechanical structural analysis" width="480">

An open source finite element program for structural and thermal analysis, for students and researchers.

It solves linear static models of beams, trusses and 3D solids, and steady-state or transient heat transfer in solids. Every model is a Python script.

```
pip install -e ".[desarrollo]"
myonx --validate --detail
myonx ejemplos/parametric_truss.py
pytest
```

## Desktop application

`myonx-app` opens the window (`pip install -e ".[app]"`). On Windows, every GitHub Actions run leaves the installer in the `windows-installer` artifact. See the [user guide](docs/guia.md).

- Everything you do in the window writes one line in the script, so the model can always be repeated, edited and saved.
- The Geometry, Thermal and Structural tabs separate the work. Materials are defined once, in Geometry. Each analysis has its own mesh, and the Temperature mapping section interpolates temperatures onto the structural mesh.
- Each material property is a constant or a file of points with a header, and its curve can be plotted.
- Solving a saved script leaves the console output and the results in the `<script>_results` folder, next to it.
- Click bodies, faces, edges or points in the 3D view to use them in a command. The Model panel highlights a body by its name and filters the list.
- Messages shows each command, the output of Gmsh and the progress of the solution in real time.
- The Parameters tab shows the named numbers of the script. Change one and the model is rebuilt.
- F5 draws the geometry, F6 the mesh and F7 solves. Right-click a solid to mesh only that one. Esc stops the calculation.

## Beams and trusses

- `FrameModel("plane")`: trusses and frames in X-Y. `FrameModel("grid")`: structure in X-Y loaded along Z. `FrameModel()`: 3D.
- Use any consistent system of units (N, m, Pa or kN, m, kPa).
- The local `x` axis goes from node i to node j. `Iz` bends in the local x-y plane and `Iy` in x-z. Without `y_axis`, the local `y` axis is horizontal.
- Reactions are the forces of the support on the structure.
- Sections: `standard_section("W12X26", units="in")` takes one of 1551 commercial profiles; `rectangular_section` `circular_section` `i_section` `channel_section` `angle_section` `tee_section` `box_section` `outline_section` and `section` define others. `change_section` replaces the one of existing elements.
- The catalog comes from the packages `steelpy` and `structuralcodes`, both under the Apache 2.0 license; `herramientas/catalogo_perfiles.py` generates it.

## 3D solids

`SolidModel` holds the geometry, mesh, loads and solution. See `ejemplos/solid_bracket.py`, `ejemplos/split_block.py` and `ejemplos/mesh_methods.py`.

| Task | Commands |
|---|---|
| Create | `box` `cylinder` `elliptic_cylinder` `cone` `sphere` `torus` `extrude` `revolve` `import_cad` (STEP, IGES, BREP) |
| Modify | `unite` `subtract` `intersect` `split` `bond` `fillet` `chamfer` `move` `rotate` `copy` `delete` |
| Prepare | `find_contacts` `find_interference` `find_gaps` `find_holes` `find_cavities` `find_connections`, and `imprint` `close_gap` `remove_faces` `extract_volume` |
| Join different meshes | `find_ties` `find_spot_welds` `find_welds`, and `tie` `spot_weld` `weld` |
| Convert to beams | `find_beams` `to_beams`: a `FrameModel` with the center lines and sections of slender bodies |
| Repair | `find_stitches` `find_surface_gaps` `find_duplicate_faces` `find_bad_faces` `find_inexact_edges` `find_short_edges` `find_small_faces` `find_split_edges` `find_extra_edges` `find_smooth_faces`, and `stitch` `remove_surfaces` `repair_faces` `refine_edges` `collapse_edges` `remove_small_faces` `merge_edges` `remove_edges` `merge_faces` |
| Select | `faces` `edges` `points`, with filters such as `x="max"`, `normal="z"`, `radius=5`, `inside=...`, and the operations `+` `-` `&` |
| Mesh | `mesh_settings` (size, order, curvature) `refine` (face, edge, point, body, box or sphere) `divide_edges` `inflation` `face_mesh` `generate_mesh` (everything or only some bodies) `clear_mesh` `quality` |
| Mesh method | `automatic_mesh` `mapped_mesh` (mapped hexahedra) `sweep_mesh` (hexahedra or prisms) `tetrahedra` (Delaunay, Frontal or HXT) `split_into_hexahedra` |
| Load | `support` `pressure` `traction` `force` `moment` `gravity` |
| Results | `field` `values` `maximum` `at` `reaction` `summary` `save_vtk` (ParaView) |

- Two touching bodies are not bonded until you use `bond`. There is no contact with separation or friction.
- Elements: tetrahedra, hexahedra, prisms and pyramids, linear or quadratic. Mapped hexahedra need bodies with six faces; `split` helps to obtain them. Pyramids connect hexahedra to tetrahedra.
- Open CASCADE, through the package `cadquery-ocp-novtk`, repairs the geometry. Its license is LGPL 2.1 with an exception; its notices go with the program.
- Gmsh generates the geometry and the mesh. Its license is GPL 2 or later, and it applies to the program when it is distributed with it.

## Thermal analysis

The same `SolidModel` computes temperatures and applies them to the structural analysis. See `ejemplos/brake_disk.py`.

| Task | Commands |
|---|---|
| Load | `temperature` `convection` `heat_flux` `heat_flow` `heat_generation` `clear_thermal_loads` |
| Solve | `solve_thermal` (steady state) `solve_transient` |
| Apply to the structural model | `apply_temperature` and then `solve` |
| Results | `temperature` `heat_flux` `field` `history` `at` `maximum` `summary` `nodal_heat` `save_vtk` |

- `E`, `nu`, `density`, `conductivity`, `specific_heat` and `expansion` can be a number, a table `[(temperature, value), ...]` or a file. Outside the table, the value at the end is used.
- Thermal expansion is the mean (secant) coefficient measured from the stress-free temperature. If your table starts from another temperature, give it in `T_expansion`.
- Thermal loads can change with time: a table `[(time, value), ...]` or a function of time.
- `h` can also depend on temperature: `m.convection(faces, [(0, 5), (50, 12)], 20, varies_with="difference")`. The options are the temperature of the `"surface"`, of the `"film"` (mean of surface and fluid) and the `"difference"` between both.
- After a sudden change, a time step too short for the element size gives temperatures outside the possible range. The result warns about it in `warnings` and `summary`.
- With `m.analysis("thermal")` and `m.analysis("structural")`, each analysis keeps its mesh settings and its mesh. Temperatures are taken by position: if you move a body, compute them again. There is no radiation.
