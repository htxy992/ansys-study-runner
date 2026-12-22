# ansys-study-runner

Unattended mesh and geometry studies for 2D airfoils with Ansys Workbench (Ansys Meshing) and Fluent. Runs for days on its own, from any number of PCs at once, with every result in a Supabase database you (and Claude) can query from anywhere.

Built on [ansys-workbench-mcp](https://github.com/htxy992/ansys-workbench-mcp), which drives Workbench without gRPC, so it runs on Ansys Student.

## What a run does

1. **Geometry**: NACA 4-digit section written as STEP: trailing edge, point count, point spacing and far-field radius are study parameters.
2. **Mesh**: Ansys Meshing in Workbench: named boundaries, inflation from a target y+, edge sizing with bias, global size and growth, mesh method. Quality (skewness, orthogonal quality, aspect ratio) is recorded.
3. **Solve**: Fluent as its own batch process, driven by a Python journal (Fluent settings API): SST k-ω or Spalart-Allmaras, Cl/Cd/Cm at fixed angle or as a polar, y+ on the wall, convergence on Cl/Cd.
4. **Report**: the result goes to Supabase immediately (and to a local outbox if the connection is down).

The trailing edge matters because the NACA 4-digit formula leaves it open (0.252 % chord for 12 % thickness) and doesn't say how to close it:

| `te_mode` | |
|---|---|
| `sharp` | thickness coefficient −0.1036, closes at x = 1 |
| `blunt` | original −0.1015, open TE closed by a straight edge |
| `truncated` | cut at `te_cut` (e.g. 0.98), closed by a straight edge |
| `round` | open TE closed by a semicircle |

The surface is one cubic B-spline through `n_points` per side (`cosine`, `half_cosine` or `uniform` spacing), split exactly at the leading edge.

## Study workflow

| Phase | Command | Purpose |
|---|---|---|
| Refinement | queued by `init` | 4 systematically refined meshes (ratio √2) for a Richardson/GCI reference |
| DOE | queued by `init` | Latin hypercube over all `[space]` parameters |
| Reference | `ansys-study reference NAME` | extrapolated Cl, Cd and GCI from the refinement runs |
| Optimise | `ansys-study enqueue NAME --optimise 20` | Optuna (TPE) batch: closest to the reference with the fewest cells |
| Polar | `ansys-study enqueue NAME --polar 5` | full polar for the 5 best designs |

Brute force over every combination doesn't work: 14 parameters with only 3 values each is 4.8 million runs, while 5 days at ~3 min per run is about 2,400. The DOE + surrogate approach gets to the optimum in a few hundred.

## Setup (Windows, Ansys Student or commercial 2026 R1)

```powershell
git clone https://github.com/htxy992/ansys-workbench-mcp
git clone https://github.com/htxy992/ansys-study-runner
cd ansys-study-runner
py -m venv .venv
.venv\Scripts\pip install -e . -e ..\ansys-workbench-mcp -e ".[optimize]"
copy .env.example .env        # then paste the Supabase secret key
.venv\Scripts\ansys-study check
```

Supabase: create a project, run `supabase/schema.sql` in the SQL editor, then copy the project URL and a **secret** key (Project Settings → API Keys) into `.env`. Row level security is on with no policies, so only the secret key can read or write.

## Running

```powershell
.venv\Scripts\ansys-study try studies\naca2412_mesh.toml --set te_mode=round n_points=80   # one design, no database
.venv\Scripts\ansys-study init studies\naca2412_mesh.toml      # study + queue in Supabase
.venv\Scripts\ansys-study run naca2412-mesh-v1                 # work through the queue; start on as many PCs as you like
.venv\Scripts\ansys-study status naca2412-mesh-v1
```

`run` claims one run at a time, sends a heartbeat every minute and requeues runs whose worker disappeared (up to 3 attempts). Stop it with Ctrl+C; start it again any time.

For 5 unattended days: turn off sleep, and pause Windows Update for the period. `vm/setup-worker.ps1` does both and registers the worker as a task that starts at logon and restarts itself.

**Linux machine?** Run the worker in a Windows VM: see [vm/README.md](vm/README.md).

## GPU (CUDA, e.g. RTX 3060 Mobile)

The Fluent GPU solver runs on NVIDIA GPUs via CUDA, but it is 3D only. With `mode = "slab"` the runner meshes in 2D as usual and then extrudes the Fluent mesh by exactly one cell (`span`, default 0.05 chord) with a symmetry zone on each side: triangles become wedges, quads become hexahedra, the inflation layers stay identical. No 3D meshing involved. See `studies/naca2412_mesh_gpu.toml`.

```powershell
ansys-study check                                  # shows the GPU, VRAM, driver and CUDA version
ansys-study try studies\naca2412_mesh_gpu.toml --device gpu   # one test run first
ansys-study run naca2412-mesh-gpu-v1 --device gpu  # this worker only takes GPU runs
```

Tested on 2026-12-21 (Ansys Student 2026 R1, Ryzen 7 9700X, same design and mesh, 11.6k cells, α = 4°, Re = 1e6):

| Case | Cl | Cd | Solve |
|---|---|---|---|
| 2D, double precision | 0.5769 | 0.01726 | 53 s |
| Slab, double precision (CPU) | 0.5829 | 0.01611 | 59 s |
| Slab, single precision (CPU) | 0.5883 | 0.01565 | 57 s |

On this deliberately coarse mesh the slab differs from 2D by about 1 % in Cl and 7 % in Cd, and single precision moves it further away (the first cell is 46 µm in a 40 m domain). Use double precision, and before trusting GPU results run the refinement series in both modes and check that the difference shrinks.

Notes:
- The GPU solver needs a license and install that include it. On an AMD Radeon RX 9070 XT with Ansys Student, Fluent stopped with "GPU library loading failed"; the run is reported as failed, not as a result. Try `ansys-study try ... --device gpu` on the target machine first.
- Ansys Student runs on Windows 10/11 only, so a Linux laptop needs Windows (dual boot) or a university Linux license.
- 6 GB VRAM is plenty for the Student limit of 1M cells.
- CPU and GPU workers can share one study: a run's `device` column is `any`, `cpu` or `gpu`.
- `ansys-study geometry out.step --span 0.05` also writes the extruded domain as a solid STEP for other tools.

## SM mode: brief-conform mesh search (Systems Modelling NACA 2412 project)

`studies/sm_naca2412.toml` (study `kind = "sm"`) searches for the fixed mesh settings of the UPC
Systems Modelling LAB project without leaving the project brief. Everything the brief prescribes is
built in and never varied:

- geometry: the 35 points of the UIUC `naca2412.dat`, kept exactly, one natural cubic spline with
  chord-length parameter split at the leading edge (as project V9);
- C-domain: arc R = 12.5 m about the trailing edge, outlet 12.5 m downstream;
- air 1.225 kg/m3, 1.79e-5 Pa s, 43.84 m/s, TI 1 %, VR 10, outlet 0 Pa, SST k-omega, and the V9
  solver setup (read back from the V9 DP0 case: coupled + pseudo-transient, least squares,
  second order, production limiter);
- Quadrilateral Dominant with All Quad, ONE Face Sizing on the fluid face with Capture Curvature,
  Inflation on the airfoil edges, no other sizing control; every control is read back from the
  Mechanical API and stored with the run;
- the M2 family at 6 deg: only the Face Sizing Element Size P4 varies (0.5 ... 0.05 m), and the
  team's declared rule (CL 0.5 %, CD 1 %, Cp per surface, suction peak 2 %, three consecutive
  converged meshes, coarsest selected) picks the mesh;
- convergence: all monitors (cl, cd, net mass flow, outlet u, v, k, omega) stable over the final
  500 iterations, with an iterative range of at most 1/5 of the declared between-mesh tolerance.
  All scaled residuals must be level over the same window; if one still moves, the case is solved
  again up to the iteration limit;
- a pair of meshes passes only if the change *plus* the iterative ranges of both runs stays within the
  CL and CD tolerance; the plain declared rule and whether the CD change is larger than the
  iterative scatter are stored next to it;
- every mesh file is checked, not only the settings: at most 5 % triangles, all inflation layers built
  on at least half of the wall, first-layer height within 10 % of the setting.

Searched (the settings the brief leaves to the team, chosen once and then fixed): Curvature Normal
Angle, Local Min Size, sizing growth rate, the Inflation design (design y+ at the V9 pilot wall
shear, growth rate) and the shape that closes the 2.6 mm open trailing edge:

| `te_closure` | shape | parameters |
|---|---|---|
| `arc` | semicircle, as V9 | - |
| `superellipse` | \|x/a\|^n + \|y/b\|^n = 1; n = 2 ellipse, 1.5 pointed, 4 nearly square | `te_ext`, `te_n`, `te_asym`, `te_tilt` |
| `g1` | cubic Bezier, tangent-continuous to both surfaces | `te_ext`, `te_asym` |
| `g2` | quintic Bezier, also curvature-continuous | `te_ext`, `te_asym` |

`te_ext` is the reach behind x = 1 in half gaps (0.5 ... 4 = 0.65 ... 5.2 mm). The 35 file points are
the same for every shape.

A candidate is one such set; its whole P4 family is solved. Every shape also gets two reference
meshes from an independent mesher (`refmesh.py`: structured wall layer plus gmsh triangles, 600 and
1000 wall faces, refined wake). They are never part of a family. The score of a candidate is the CD
error plus half the CL error against that reference, each averaged between the selected mesh and the
whole family, plus penalties for mesh pairs that miss the declared
M2 rule, non-monotonic drag, wall outside the y+ band 1..5, cell count, bad
cells and P4 levels that fail. Agreement with the wind tunnel or XFOIL is deliberately not in the
score.

Checks done on 2026-12-22 (6 deg, V9 semicircle):

| case | wall faces | CL | CD |
|---|---|---|---|
| V9 DP0 as delivered | 95 | 0.84912 | 0.013856 |
| V9 DP0 mesh through this runner's Fluent journal | 95 | 0.84907 | 0.013857 |
| V9 settings meshed again by the runner (P4 0.5 m) | 100 | 0.85074 | 0.013435 |
| reference level 0 / 1 / 2 | 378 / 612 / 1020 | 0.8606 / 0.8603 / 0.8591 | 0.01288 / 0.01283 / 0.01281 |
| reference mesher with a wall as coarse as Ansys Meshing's | 93 | 0.85141 | 0.013610 |

Trial meshes with random settings (P4 0.18 m, all four shapes): with a Local Min Size of 0.8 mm or
more 19 of 19 were sound (max skewness 0.61 to 0.77), below that only 1 of 7. Ansys Meshing 2026 R1
crashed there or produced degenerate cells, which then crashed Fluent. The search therefore starts at
0.85 mm, and meshes with a skewness above 0.98 are skipped.

The whole V9 family (P4 0.5 ... 0.05 m), meshed again by the runner, gives CD 0.01323 ... 0.01363 with
jumps of 1.1 to 1.7 % between neighbours, so no three consecutive meshes pass the declared 1 % drag
rule. Such a family is not discarded; it gets a penalty, so the optimiser can still learn from it.

So the solver setup is identical to V9, the same settings can give 3 % different CD from one mesh to
the next (why the whole family is scored), and the offset between Ansys Meshing and the reference
comes from the coarse wall.

```
ansys-study try studies/sm_naca2412.toml --set face_size=0.5           # V9 baseline, one mesh
ansys-study try studies/sm_naca2412.toml --set te_closure=g2 te_ext=3 reference=1
ansys-study init studies/sm_naca2412.toml                              # V9 baseline + 40 LHS candidates
ansys-study run sm-naca2412-search                                     # workers; idle ones queue Optuna candidates
ansys-study status sm-naca2412-search                                  # ranking (also: view public.sm_ranking)
```

For weeks of unattended work use `vm/run-worker.ps1`: it restarts the worker, keeps the PC awake and
updates the code. Runs that crash are repeated once; while someone else uses the Ansys Student
license the worker waits. After `max_candidates` the best five are solved again with settings changed
by about 4 %, to separate real optima from lucky meshes.

The y+ band is a condition, not a bonus: only a candidate with at least 70 % of the wall nodes of *each*
surface in 1 <= y+ <= 5, y+ below 5 also at 8 deg, five converged meshes and a mesh selected by the rule
can win; among those the smallest error wins. `ansys-study status` lists what every other candidate
misses and ends with one RESULT block: the settings to enter in Workbench. After the confirmation runs
the mean of a candidate and its two repeats decides. (The brief names no share of the wall; 70 % is our
number. 100 % is impossible, because y+ drops below 1 near the stagnation point.)

`yplus_design` runs from 2.8 to 4.2. Scaled from the V9 pilot, a design value of 2.0 would leave the whole
lower surface under y+ = 1; above 4.2 the 8 deg point of the sweep would exceed 5 (y+max grows by a
factor of 1.17 from 6 to 8 deg).

What the result does and does not show:

- The runner finds settings; it does not produce the deliverable. A chosen candidate still has to be
  built and solved as Workbench Design Points in the team's own project, as Milestone 2 requires.
- The best of some hundred candidates is a selected result, so its score is optimistic. Say how it was
  chosen, declare the acceptance rule before solving it again, and judge it by that new run.
- A closure with `te_ext` = 4 makes the airfoil 0.5 % longer; the reference chord stays 1 m, as in V9 (0.13 %).

## Study file

See `studies/naca2412_mesh.toml`. `[space]` lists the varied parameters (`{kind = "int"|"float"|"log", low, high}` or a list of choices), `[fixed]` pins others, everything else uses the defaults in `config.py`.

| Parameter | Meaning |
|---|---|
| `te_mode`, `te_cut` | trailing-edge closure, cut position for `truncated` |
| `n_points`, `spacing` | points per side defining the spline, and their distribution |
| `farfield_radius` | domain radius in chords |
| `method` | `quad_dominant`, `triangles`, `multizone` |
| `yplus_target` | first-layer height from a flat-plate estimate at the given Re |
| `inflation_layers`, `inflation_growth` | prism layers on the airfoil |
| `surface_divisions`, `surface_bias` | divisions per side, clustered at LE and TE |
| `te_divisions` | divisions across a blunt/round TE |
| `farfield_size`, `growth_rate` | global element size (chords) and growth |

## Data

Tables `studies`, `runs` (one row per design: parameters, cells, quality, y+, Cl/Cd/Cm, convergence, timings, errors), `polar_points`, `workers`, and the view `study_progress`. Every run's files stay in `~/AnsysStudy/<study>/runs/<idx>/` (STEP, mesh, Fluent journal and transcript).

Example query:

```sql
select r.params->>'te_mode' as te, count(*), avg(cd) as cd, avg(cells) as cells
from runs r join studies s on s.id = r.study_id
where s.name = 'naca2412-mesh-v1' and status = 'done' and converged
group by 1 order by 3;
```

## Notes

- Ansys Student runs one application at a time: the runner closes Meshing before Fluent starts.
- Convergence: Cl and Cd change less than `tolerance` (relative) over two chunks of iterations. If they keep swinging (shedding at a blunt TE), the mean of the last samples is reported and the run counts as converged when the swing is below `loose_tolerance`; the swing is stored in `runs.info`.
- Cells above `cell_limit` are skipped without solving.
- A run fails (instead of reporting numbers) when the mesh has non-positive cell volumes or Fluent reports floating point exceptions or divergence.

## Tests

```powershell
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\pytest
```

Geometry tests check every STEP file with OpenCascade (valid face/solid, exact area/volume); no Ansys needed.

## License

MIT
