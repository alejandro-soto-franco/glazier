# glazier

![Rust · Cellular Potts](https://img.shields.io/badge/Rust-Cellular%20Potts-26675f?style=flat-square)

Describe a layer of cells or a three-dimensional tissue in JSON. Glazier evolves the lattice on a CPU or GPU. The same description can be read by CompuCell3D and PhysiCell for comparisons between engines.

The model includes contact and shape energies, chemotaxis, division and a connectivity check. The library takes its name from James Glazier.

[Install](#install) · [Model](#model) · [Layout](#layout)

<img src="figures/tissue.png" alt="Six tissue configurations produced by the serial engine" width="610">

<details>
<summary>Packages, documentation and build status</summary>

[![crates.io](https://img.shields.io/crates/v/glazier-cpm.svg)](https://crates.io/crates/glazier-cpm)
[![PyPI](https://img.shields.io/pypi/v/glazier.svg)](https://pypi.org/project/glazier/)
[![docs.rs](https://docs.rs/glazier-cpm/badge.svg)](https://docs.rs/glazier-cpm)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#licence)

</details>

## Install

```bash
cargo add glazier-cpm                       # library, used as `glazier::...`
cargo install glazier-cpm --features cuda   # binary with the CUDA engine
pip install glazier                         # Python bindings
```

```bash
glazier --model blueprints/monolayer.json --out runs/gpu --engine gpu
```

## Layout

The engine is Rust. A Python harness drives the other engines and measures their output. Both read the same descriptions.

- `glazier-core/` · lattice, energies, serial sweep, the Blueprint reader, the `.npy` writer
- `glazier-cuda/` · the checkerboard sweep on the device
- `glazier/` · the facade crate and the `glazier` binary
- `glazier-py/` · PyO3 bindings, built as `glazier._native`
- `glazier-tests/` · Rust integration tests
- `python/glazier/` · descriptions, engine backends, measurement
- `blueprints/` · model descriptions that every engine reads
- `bench/` · the round trip against mermin, and every engine on one description
- `sims/` · CompuCell3D models written directly, outside the Blueprint path
- `tests/` · Python tests, including the comparison of the two readers

A Blueprint is parsed twice, by serde and by `glazier.blueprint`. `tests/test_blueprint_conformance.py` compares the two field by field over every description in the tree, through the compiled module and through the binary.

Cargo builds the Rust side. The Python side runs under pixi, because CompuCell3D installs from a conda channel and pins its interpreter. `mermin`, the cell-image analysis software used for the round trip, keeps its own environment and `bench/roundtrip.py` reaches it through files.

## Model

The energy has four terms: a contact energy per unlike-label bond, `lambda (V - V_target)^2` per cell, `lambda (S - S_target)^2` on the surface counted as bonds to any other label, and `lambda (L - L_target)^2` on the major axis of the cell's second-moment ellipse. CompuCell3D defines the first three identically.

One Monte Carlo step makes as many copy attempts as there are sites. The chemical fields then diffuse and decay, cells secrete into and take up from the sites they own, cells past their division volume split, and cells of a type with a death rate die. The engine refuses a copy that would empty a cell. A cell leaves the lattice only by dying. A cell with a chemotactic sensitivity prices each copy against the field at the two sites it runs between.

- `blueprints/monolayer.json` · contact and volume on four engines
- `blueprints/monolayer-surface.json` · the surface term against CompuCell3D
- `blueprints/monolayer-physicell.json` · the same model across a geometry class
- `blueprints/infection.json` · two fields, secretion and uptake, death
- `blueprints/immune-chemotaxis.json` · a cytokine, chemotaxis, the length term
- `blueprints/volume.json` · the same engine on a three-dimensional lattice

Two hundred steps of `infection.json` leave 229 of 256 cells alive with 2914 of virus and 654 of interferon on the lattice.

<img src="figures/infection.png" alt="An epithelial sheet under infection" width="610">

## GPU sweep

Two copy attempts are independent when neither target lies in the other's neighbourhood. Colouring sites by `(x mod 2, y mod 2)` puts same-colour targets two apart, outside a Moore neighbourhood. The attempts of one colour run at once. A step runs the four colours in turn.

The device engine differs from the serial engine in two ways:

- The serial engine draws targets with replacement and the device visits every site once per step.
- The device reads a cell's volume before it prices a copy and writes the volume with an atomic afterwards. Several accepted copies on one cell within a colour each price their move against the same volume.

The comparison measures cell counts and volume distributions. `glazier-tests/tests/gpu_matches_cpu.rs` checks cell count, mean volume and the spread about target. The spreads stay within a quarter of each other.

## Benchmarks

The table times 100 Monte Carlo steps of cells of side 8 on an RTX 5060 Laptop GPU against one CPU thread.

| Lattice | Cells | CPU (s) | GPU (s) | Speedup |
|---|---|---|---|---|
| 128 x 128 | 256 | 0.043 | 0.002 | 25 |
| 256 x 256 | 1024 | 0.171 | 0.002 | 77 |
| 512 x 512 | 4096 | 0.772 | 0.007 | 116 |
| 1024 x 1024 | 16384 | 3.146 | 0.024 | 129 |
| 2048 x 2048 | 65536 | 14.402 | 0.097 | 148 |
| 4096 x 4096 | 262144 | 135.620 | 0.446 | 304 |

<img src="docs/readme/example.png" alt="Time on one CPU thread and on the RTX 5060 Laptop GPU for six lattice sizes. Both axes use logarithmic spacing." width="610">

Six square lattices, with the side length doubling at each point. The vertical scale is logarithmic. The timings exclude GPU setup. [Figure source](docs/readme/example.tex)

The GPU uses `f32` and the CPU reference uses `f64`. On this card the double-precision rate is one seventy-first of the single-precision rate.

The random draws are counter-based. Each is a hash of site, step, colour and index. No generator state is stored. A xoshiro256++ state per site moved 64 bytes per site per colour, more traffic than the lattice itself, and ran 1.7 times slower on a card limited by bandwidth.

A short run through the CLI reads slower on the device than these figures, because the first call compiles the kernel with nvrtc and uploads the lattice. The CLI reports that setup apart from the steps.

On the same model against CompuCell3D (512 by 512, 4096 cells, 200 steps) CompuCell3D takes 5.650 s, the serial reference 1.605 s and the device 0.067 s. The device is 84 times faster than CompuCell3D on a model written the same way for both.

A coordinate wraps by comparison, because every caller steps one neighbour offset from a coordinate already in range. A remainder is a division in the innermost loop of the sweep. The comparison took the serial engine from 4.05 s to 3.15 s at 1024 by 1024.

## Engine comparison

`bench/engines.py` runs `blueprints/monolayer-physicell.json` on CompuCell3D 4.10, on both glazier engines and on PhysiCell 1.14.2, at 128 by 128 with 256 cells and 200 steps.

| Quantity | CompuCell3D | glazier CPU | glazier GPU | PhysiCell |
|---|---|---|---|---|
| Cells | 256 | 256 | 256 | 256 |
| Mean area | 64.0 | 64.0 | 64.0 | 58.5 |
| Area rms from target | 1.57 | 1.58 | 2.07 | 5.73 |
| Mean eccentricity | 0.402 | 0.397 | 0.392 | 0.042 |
| Nematic order | 0.093 | 0.064 | 0.052 | 0.164 |
| Disclinations | 44 | 56 | 50 | 16 |
| Net charge | 0.000 | 0.000 | 0.000 | 0.000 |
| Seconds | 0.260 | 0.146 | 0.106 | 1.254 |

<img src="docs/readme/area.png" width="610" alt="Area deviations are 1.57, 1.58, 2.07 and 5.73 for the four engines.">

The comparison uses 256 cells in a 128 by 128 domain. [All six comparisons](figures/engines.png) · [Figure source](docs/readme/area.tex)

Cell count and net charge agree across all four engines. Cell shape differs: a Potts cell is an irregular polygon at eccentricity 0.4 and a PhysiCell agent is a disc at 0.04. The orientational quantities in the PhysiCell column describe its rasterisation.

## Surface term across engines

`blueprints/monolayer-surface.json` adds `lambda_surface` 0.1 at a target of 34 bonds. The three lattice engines round their cells by the same amount.

| Quantity | CompuCell3D | glazier CPU | glazier GPU |
|---|---|---|---|
| Mean eccentricity, no surface term | 0.402 | 0.394 | 0.394 |
| Mean eccentricity, with it | 0.378 | 0.371 | 0.359 |
| Area rms from target | 1.59 | 1.61 | 1.72 |
| Disclinations | 38 | 34 | 44 |

The global nematic order over 256 cells fluctuates by roughly `1/sqrt(N)` and varies most between runs. Eccentricity and defect count are steady.

## Three dimensions

A description sets `depth`. A depth of one is a plane. The lattice, the neighbourhoods, the field solver, the moments and both engines take the third axis. At depth one the arithmetic reduces to the two-dimensional case, because every offset with a nonzero `z` falls outside the neighbourhood and the third variance is zero.

Neighbour orders on a cubic lattice are the six faces, the eighteen faces and edges, and all twenty-six. In a plane, orders two and three are both the eight Moore neighbours, the usual meaning in a two-dimensional model.

The dimension changes two further quantities. Explicit diffusion is stable to `D dt / dx^2` of a quarter in a plane and a sixth in a volume. The same diffusion constant needs half again as many sub-steps in a volume. The device checkerboard needs eight colours in a volume against four in a plane, because same-colour targets stay two apart on every axis.

`blueprints/volume.json` is a 64 by 64 by 32 lattice of 256 cells of 512 sites with a secreted field. It runs 50 steps in 1.60 s on the serial engine and 0.092 s on the device. `blueprints/infection-volume.json` puts the whole stack in a slab: an epithelium shedding virus with a death rate, and motile immune cells that take it up and follow its gradient. It runs 60 steps in 1.09 s on the serial engine and 0.081 s on the device.

Two terms take different parameters in a volume. A drift moves the centroid of a 512-site cell by a five-hundredth of a site per accepted copy, against a sixty-fourth for a 64-site cell in a plane. A site in a volume also has eighteen neighbours against eight in a plane, and the geometric mean the memory reads drops to zero far more readily. `max_activity` 20 moves a cell three times as far in a plane and does not move a cell in a volume. A cell in a volume needs `max_activity` 100. `glazier-tests/tests/volume_terms.rs` records both.

## Device coverage

The device runs every term of the serial engine: contact, volume, surface and length, the field solver, chemotaxis, division and death. The engines agree on the tissue they produce but not bit for bit, since the sweeps are different chains. `glazier-tests/tests/` records each agreement as a measured band.

The field solver uses one thread per site over a double buffer and sub-steps from the stated diffusion constant like the serial one. Totals on a secreting sheet land within two percent of the serial engine.

Division and death need a decision per cell over a set of sites scattered across the lattice. The reductions and the relabelling run on the device in three passes: a circular-mean pass for the centroid (a cell straddling the edge still has one, whatever the wrap), a pass for the moments about it, and a pass that cuts or clears. The decisions cross to the host as one entry per cell, thousands of numbers and not millions. Both counters are rebuilt from the lattice afterwards, since either event changes every neighbour's boundary.

A neighbourhood around a copy cannot see a cell's major axis, and the length term prices the copy against that axis. The device keeps ten running sums per cell in a frame set by the cell's own centroid and rebuilds them at the top of every step. It reads the axis from the largest eigenvalue of the three by three matrix in closed form. The rebuild limits the f32 accumulation to one step of rounding for the whole run.

On `blueprints/infection-512.json` (4096 cells, two fields, a death rate) 200 steps take 9.72 s on the serial engine and 1.66 s on the device. The final cell counts agree within half a percent. The margin is narrower than for the bare sweep because the field solve sub-steps and the population step synchronises once a step.

## Connectivity

A copy that would pinch a cell in two is refused, on either engine. The test is local. It reads the neighbourhood of the site being taken and asks whether the sites there belonging to the losing cell form one piece. CompuCell3D walks the cell's whole site graph in a serial walk. The engines refuse different sets of copies, and both keep cells whole as the description asks.

The condition is sufficient and unnecessary. It stops every local pinch. A cell can still separate through a sequence of moves that is nowhere locally disconnecting. On the device the neighbourhood has at most twenty-six positions, and the test is a bitmask with a bitwise search that needs no array and no local memory.

`blueprints/monolayer-connected.json` is the worked case: a sheet at a temperature and contact energy that tear cells apart when nothing stops them. Over 200 steps the unconstrained sheet fragments and the constrained sheet stays at one piece per cell, on both engines.

The three lattice engines agree there on cell count, mean area, the spread about target and a net disclination charge of zero. They differ in shape: mean eccentricity is 0.512 under CompuCell3D's global rule and 0.404 and 0.405 under the local one. Refusing a different set of copies makes a different tissue. Two engines realise one stated intent differently.

## Polarity

A cell moves by one of two terms. Both are priced along the move and neither is a term in a total energy.

Memory: every site remembers how recently it was taken, and a copy is priced against the difference in that memory between the two sites it runs between. A cell that extends in one direction leaves a trail of recent sites behind its front. The energy difference favours extending the same way over turning, so the cell polarises and travels. The neighbourhood average is a geometric mean and is zero as soon as one neighbour has forgotten. The memory is a front. The term is the Act model of Niculescu, Textor and de Boer.

Over 400 steps a cell at `max_activity` 20 and `lambda_activity` 60 travels more than three times as far as the same cell without it, on either engine, and stays at its target volume.

Drift: a force per axis whose work is the displacement along it. A cell with a drift travels that way whatever its neighbours do, and needs `"connected": true` to stay whole while dragged.

<img src="figures/motility.png" alt="Displacement under the memory term" width="610">

Both terms take their parameters from the volume constraint. The memory bonus is bounded by `lambda_activity`. A value far past `lambda_volume` inflates the cell without moving it. A cell driven hard enough can wrap medium into a ring that the connectivity veto then locks. `blueprints/immune-motile.json` gives a working regime.

## Nematic coupling

A type with `lambda_nematic` aligns its cells to an external nematic field. The description names the field as `nematic_field`, a `.npy` of shape `(height, width, 2)` whose pairs are (Q_xx, Q_xy) at each site. The energy is

    H = -lambda_nematic * sum over cells of dot(F, a)

with F the field summed over the cell's sites and a = ((c_xx - c_yy), 2 c_xy) / (c_xx + c_yy) the anisotropy from the cell's second moments. A cell lowers the energy by elongating along the director, at half the angle of (Q_xx, Q_xy). Both engines update the per-cell field sums and moments on every accepted copy.

`initial.labels` names a `.npy` label image to start from in place of the tiled grid. Together the two options let a run alternate with a continuum solver. glazier moves the cells under the field, the cells' anisotropy is averaged onto the solver's grid, the solver evolves the field, and the next glazier run starts from the last labels. volterra's `run_active_nematic_hydro` uses the same (q1, q2) = (Q_xx, Q_xy) components.

For that loop the Python module has `GpuSession` in a build with the `cuda` feature (`maturin build --features cuda`). It compiles the kernel once and keeps the lattice on the device. Between rounds `set_nematic_field` uploads the new field and `labels` copies the lattice back. On a 512 by 512 lattice a round of 250 steps takes 0.21 s of steps and 0.08 s of transfer. The binary takes 1.3 s for the same round because it starts a process and compiles the kernel every time.

The tests check three properties. The energy change of a copy matches a full recomputation to 1e-8. The running field sums match a recount. Cells under a uniform field lie within 0.15 rad of the director with order above 0.7, where uncoupled cells stay below 0.4, on the serial engine and on the GPU. `blueprints/monolayer-nematic.json` runs that case.

## Adhesion molecules

A description can name adhesion molecules, give the amount of each that a type presents, and add a binding matrix over them. The contact energy between two types follows from what their molecules bind, which replaces writing out an energy per pair of types. The energy depends on the two types alone and folds into the contact matrix before an engine sees it. A test runs a molecule description and the matrix it folds to on the same seed, and both reach the same lattice.

`blueprints/adhesion.json` has an epithelial type presenting cadherin, a mesenchymal type presenting less cadherin and some integrin, and a two by two binding matrix. The contact matrix the engine reads is 6.0 between epithelial cells, 9.5 across the pair and 9.1 between mesenchymal cells, from a stated 12.0 throughout.

Per-cell adhesion is excluded: two cells of one type presenting different amounts, with the amounts changing as the cell runs. That state belongs to a trajectory and not to a description, since it varies per cell and changes during a run.

## Unsupported

- Focal point plasticity: explicit links between cell pairs with their own creation and breaking rules. The links form a mutable list per cell, a poor fit for a declarative description and for a parallel sweep.

## Harness

`python/glazier` reads a description, drives CompuCell3D and PhysiCell through their own interfaces, and measures the output of any engine on one lattice.

- `blueprint.py` · the description, read as the Rust engine reads it
- `cc3d_backend.py` · CompuCell3D backend
- `physicell_backend.py` · PhysiCell backend, and the rasterisation that makes it comparable
- `director.py` · per-cell ellipse, Q tensor, director, nematic order, disclination charge
- `render.py` · a label field as a two-channel fluorescence image at microscopy resolution
- `compare.py` · angle residuals mod pi, and the axis-convention test

`bench/roundtrip.py` sends a simulated tissue through mermin and scores the recovered director against the one the model was given, at 0.34 degrees median over 121 cells.

## Figures

`pixi run figures` regenerates every image above from runs it makes. The largest lattice takes minutes and its table is cached under `runs/figures`.

## Licence

MIT or Apache-2.0, at your option.

### Correctness changes in 0.4

The medium now always uses type zero in contact energies. Earlier releases
initialised its type as one, so a model with a medium/cell contact distinct
from cell/cell contact did not realise its stated Hamiltonian. Existing
trajectories can change; to reproduce the previous effective contact for a
single cell type, explicitly set the symmetric medium/cell entries to the
old cell/cell coefficient. The exact tests include unequal coefficients and
periodic multigraphs with repeated wrapped neighbours.

For simultaneous diffusion and first-order decay, an explicit Euler
substep has nonnegative weights when
`2*d*D + decay <= N`, where `d` is spatial dimension and `N` is the
number of substeps. Glazier now chooses that joint count and evaluates the
nonnegative stencil directly. Omitted exchange tables mean zero exchange.
The CUDA transport buffers alternate per species; an odd substep count no
longer overwrites another species' more recent field.

The source includes exact finite contact/volume/surface fixtures and a
manufactured reaction-diffusion certificate example. The required-device
CUDA example exercises three species with different substep counts in 2D
and 3D and fails if no physical device is available. These tests qualify
specified manufactured configurations, not arbitrary biological models.

Version 0.4.1: a CUDA-enabled wheel on a CPU-only host now returns a normal
recoverable GPU initialisation error when the driver or NVRTC library is
absent; the CPU path remains available. No lattice dynamics changed.
