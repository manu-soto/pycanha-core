# Temperature-dependent IR emissivity

`radiative::RadiativeRetracer` keeps the radiative couplings (`GR`) of a thermal model in step with IR emissivities that depend on temperature. During a solve it traces the geometry again on the GPU when the temperatures have moved, writes the new couplings into the model and tells the solver when the couplings it used are recent enough to accept convergence. The couplings at convergence are those of a trace at the final temperatures.

Use it when the emissivity of a coating changes enough over the run to change the couplings between faces: variable-emittance coatings, or surfaces whose emissivity drifts strongly with temperature. When a coupling only depends on the emissivity of one node and the geometry does not matter, for example a node that sees only space, a formula is enough and needs no GPU:

```cpp
tm.formulas().add_formula("GR(1,1000)", "0.5 * eps_paint(T1)");   // 0.5 m² facing space
```

## Emissivity tables

The IR emissivity of an `gmm::OpticalMaterial` can name a table of the model's parameters, giving it against the temperature [K] of the face's node:

```cpp
tmm->parameters().add_table(
    "eps_paint", pycanha::LookupTable1D(Eigen::Vector2d(250.0, 350.0),
                                        Eigen::Vector2d(0.15, 0.75)));

auto paint = std::make_shared<gmm::OpticalMaterial>("paint", 0.5, 0.3);
paint->set_emissivity_ir_table("eps_paint");   // "" removes it
```

- The retracer reads only the IR emissivity table. The solar absorptivity may also be a table; it acts on absorbed loads, not on couplings ([Temperature-dependent absorptances and absorbed loads](optical_tables.md)). The specular reflectances and transmissivities stay numbers.
- The material keeps its number (`emissivity_ir()`), and everything except the retracer reads it: a plain trace, the material table of the geometry model, the solar and view-factor paths. `GeometryModel::material_table()` lists the table names in `MaterialTable::emissivity_ir_tables`, one per row (empty without a table).
- The table must extrapolate with `Constant` (the default) or `Throw`. `Linear` extrapolation is refused, because it can leave [0, 1], and so is `Periodic`.
- At every breakpoint the emissivity must be in [0, 1] and, with the IR specular reflectance and transmissivity of the material, add up to at most 1.
- The table is looked up and checked by `RadiativeRetracer::initialize()`, not when it is named. A lookup outside the table during a solve is reported with the other out-of-range table calls of that solve (a WARN and `SolverReport::warnings`).

## Construction

```cpp
RadiativeRetracer(Device& device,
                  const std::shared_ptr<const gmm::GeometryModel>& gmm,
                  std::shared_ptr<ThermalMathematicalModel> tmm,
                  NodeNum space_node, RetracerOptions options = {});
```

| Argument | Meaning |
|---|---|
| `device` | The GPU device that traces. It must outlive the retracer. |
| `gmm` | Read once, at construction, into the retracer's own scene. Later changes to the geometry are not seen: make a new retracer. |
| `tmm` | The thermal model whose radiative couplings the retracer writes. |
| `space_node` | The node that receives the couplings to space. It must be in the model when `initialize()` runs. |
| `options` | The knobs below. They are fixed once the retracer is made; `options()` returns them. |

| `RetracerOptions` | Meaning |
|---|---|
| `trace` | Rays per face, seed and the other trace settings. The seed is fixed, so two runs of the same model give the same couplings. |
| `accum` | Accumulator layout (`AccumLayout::Dense` by default, or `Tiled` with its `tile_rows`) and sparse threshold, as for any exchange trace. |
| `pattern_states` | Optical states (`LOW`, `MID` and `HIGH` by default) traced by `initialize()` to find which node pairs need a coupling (see below). |
| `retrace_dT` | Temperature change [K] above which a checked node may trigger a new trace, 0 by default: one value for every checked node, or a `std::map<NodeNum, double>` checked on the listed nodes only. `0` lets any change through. Must not be negative. |
| `write_back` | Whether the couplings that had no place in the model are inserted into it after the solve (`true` by default). |
| `existing.values` | What `initialize()` does with the radiative couplings that you or a file already gave: `keep` (default), `replace_zero` or `replace_all`. See the next section. |
| `retrace_d_emissivity` | Change of the IR emissivity of a face since the last trace, relative to its value then, above which a node that passed `retrace_dT` triggers a new trace: `0.01` traces again when an emissivity moved by 1 %. Below an emissivity of 0.01 the change is taken relative to 0.01, so an emissivity at or near 0 does not trace on every move. `0` traces again on any change of an emissivity. `std::nullopt` turns the emissivity test off: every node owning an active face is checked on its temperature alone. `0` by default. Must not be negative. |
| `method` | How the couplings follow the emissivities: `RetraceMethod::TRACE` (default) traces the geometry again, `RetraceMethod::GEBHART` traces once and recomputes the couplings without tracing (see [Recomputing instead of tracing](#recomputing-instead-of-tracing)). |

A face takes the optical properties of its material, with the IR emissivity read from the table at the temperature of the face's node. The node of an active face must be in the thermal model. An active face without a node is taken at 273.15 K and its couplings are dropped (one WARN). An inactive face only absorbs the rays that hit it, and its node need not be in the model. An active face without a material is a black body (one WARN per item). Only the IR band is traced: solar loads are not touched.

## What it owns

Every stored coupling records who made it: you, a file, or a computation (`Origin`). The retracer owns the radiative couplings that a trace made. `initialize()` writes all of them: the value of the trace at the current temperatures, or 0 where the trace has none, for example a coupling of an earlier geometry. Those zeros stay stored.

**Couplings that you or a file gave are kept**, and the value traced for them is dropped, in `initialize()`, in every trace of a solve and when couplings are written back after it. So a coupling the geometry does not produce, for example to a node without faces, can be added like any other:

```cpp
tmm->add_radiative_coupling(1, 50, 0.1);   // stays at 0.1
```

`existing.values` changes this for the couplings that the traces also find, each time `initialize()` runs. It is the option of the conduction builder (`TmmBuildOptions::existing`), with the same values:

| `existing.values` | Your value or the file's is 0 | It is not 0 | Your formula or the file's on the coupling |
|---|---|---|---|
| `keep` | stays | stays | stays |
| `replace_zero` | the traced value replaces it | stays | stays |
| `replace_all` | the traced value replaces it | the traced value replaces it | is deleted, also from a coupling the retracer already owned |

```cpp
rad::RetracerOptions options;
options.existing.values = ExistingValues::replace_zero;   // fill the zeros of a file
```

A replaced coupling belongs to the retracer from then on. Couplings of yours or a file's that no trace finds are never touched. `statistics().existing` counts the values kept (`user_values_kept`, `file_values_kept`), the values replaced and the formulas deleted, and `initialize()` logs them in its line: at WARN when `replace_all` replaced or deleted something, else at INFO.

A formula or a callback can write any radiative coupling during a solve: at each callback the solver calls the retracer first, then the formulas, then the user callbacks, so a formula on a coupling the retracer also writes wins.

```cpp
tmm->formulas().add_formula("GR(1,2)", 0.1);   // 0.1 during the solve
```

**A coupling of the network builder is kept too**: the one a blanket with a `through_emittance` has between its two faces. What the trace finds between the same two nodes, by reflection on the other surfaces, is one more path between them. The retracer carries it beside the stored coupling, as it does the [overflow](#pattern-and-overflow), and both count in the solve and in its derivatives. A formula of yours or a file's on that coupling gives the whole of it, and the traced path is left out. A coupling that a later build no longer makes is the retracer's from then on.

Conductive couplings, loads and capacities are not touched.

## Radiative couplings that do not change

When no emissivity depends on temperature, trace once and solve without a retracer. There are two ways.

**A retracer that is never attached to a solver.** `initialize()` makes one trace and writes the couplings, those to space included. They stay in the model, except the reflected paths across a blanket with a `through_emittance` (see [What it owns](#what-it-owns)), which only the retracer adds. The model remembers how many there were (`network().traced_aside()`), and a solve without a retracer warns of them. In such a model attach the retracer to the solver; without an emissivity table it traces nothing more.

```cpp
rad::RadiativeRetracer once(device, gmm, tmm, /*space_node=*/1000, options);
once.initialize();
```

**A trace of your own**, when you need the results per face or more control over the trace. Reduce it to nodes and add the couplings **as computed ones**, with `Origin::radiative`:

```cpp
rad::RadiativeScene scene(device, gmm->mesh_parts(), gmm->material_table());
rad::ExchangeAccumulator accumulator(scene, rad::Band::IR, {});
scene.accumulate_exchange(accumulator, trace);
const rad::ExchangeResult faces = accumulator.result();

const auto& numbers = gmm->mesh().node_numbers;
const std::vector<NodeNum> face_nodes(numbers.begin(), numbers.end());
const std::vector<NodeNum> nodes = rad::aggregate_nodes(face_nodes);
const auto exchange = rad::aggregate_matrix(faces.factors, face_nodes);

std::vector<NodeNum> n1, n2;
std::vector<double> values;
for (Index row = 0; row < exchange.matrix.outerSize(); ++row) {
    for (rad::SparseMatrix::InnerIterator it(exchange.matrix, row); it; ++it) {
        n1.push_back(nodes[row]);
        n2.push_back(nodes[it.col()]);
        values.push_back(it.value());
    }
}
tmm->radiative_couplings().add_couplings(n1, n2, values,
                                         CouplingMerge::OVERWRITE,
                                         Origin::radiative);
```

- Without the last argument the couplings count as yours, and no later trace or retracer replaces them, not even after the geometry changed.
- `add_couplings` writes only the couplings it is given. One that an earlier trace found and this one does not keeps its old value; a retracer sets it to 0.
- `OVERWRITE` replaces the coupling that the network builder made between the two faces of a blanket: add it to the traced value of that pair first.
- This call of `aggregate_matrix` leaves out the couplings to space. Its second form takes a node per column, so that the space column can be given the space node.

## Life cycle

```cpp
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/retracer.hpp"
#include "pycanha-core/solvers/steady_state.hpp"

namespace rad = pycanha::radiative;

rad::Device device = rad::Device::create();

rad::RetracerOptions options;
options.trace.rays_per_face = 2'000;
options.trace.seed = 1;

auto retracer = std::make_shared<rad::RadiativeRetracer>(
    device, gmm, tmm, /*space_node=*/1000, options);
retracer->initialize();           // before the solver's initialize()

pycanha::solvers::steady::SteadyState solver(tmm);
solver.set_retracer(retracer);
solver.initialize();
solver.solve();

const auto& report = solver.report();   // report.retraces, report.overflow_couplings
```

The same retracer works with `transient::CrankNicolson`. `JacobianPropagation` refuses a retracer (its sensitivities do not include couplings that change with temperature), and so does a solver with `fixed_couplings = true`.

- `initialize()` checks the model and the tables, traces at the pattern states and at the current temperatures, inserts the node pairs it found and writes the couplings it owns. It must run before the solver's `initialize()`, since it can add couplings to the model.
- `is_initialized()` says whether a solve can start without another `initialize()`. It becomes false when nodes are added, removed or retyped, when radiative couplings are added or removed, when a parameter or a table is added, removed or resized, and when the values of an emissivity table the geometry uses change (`set_table_values`, `set_table_x`). New temperatures and coupling values, formulas and conductive couplings do not matter to it.
- The solver's `is_initialized()` includes the attached retracer: it is true only when `solve()` can run. When it is false because of the retracer, `solve()` throws (`ModelChangedError` for a change of the model): call the retracer's `initialize()`, then the solver's when the solver needs it too.
- Building the thermal model again from the geometry keeps both initialised when the nodes and couplings stay the same (another thickness or material), as for any solver.
- The geometry is read when the retracer is made. A later change of shape, position or optical properties is not seen, and nothing reports it, also not after building the thermal model from the geometry again: make a new retracer.
- A solve that wrote couplings back (see below) leaves both the retracer and the solver uninitialised: initialise both again before the next solve.
- `statistics()` returns a `RetracerStatistics`: traces made, couplings of the pattern, checked nodes, faces without a node, the overflow of the last trace, the totals to space, to inactive faces and lost, and the time spent retracing.

## Pattern and overflow

The solver's matrices have a fixed structure: a coupling can change value during a solve, but no coupling can be added. `initialize()` therefore decides up front which node pairs get a coupling, from the union of a few traces:

| `PatternState` | Each tabled material takes |
|---|---|
| `LOW` | the lowest emissivity of its table |
| `MID` | the mean of its lowest and highest emissivity |
| `HIGH` | the highest emissivity of its table |

plus a trace at the current temperatures. When no material has a table, only the trace at the current temperatures is made. For coatings whose emissivity stays above 0, the pairs do not depend on the emissivity and an empty set (`std::set<PatternState>{}`) gives the same pattern with fewer traces. The states matter when an emissivity reaches 0, which removes pairs from a trace.

A traced coupling without a place in the model (the *overflow*) is not lost: it is carried as an internal load, added to the node loads in every load sum, which makes the result exact at convergence. That load is the one of the iteration before, so a solve in which the overflow carries much of the heat takes more iterations, and one with a fixed relaxation may not converge: keep the automatic one. The transient output `KR` includes it. The report gives `overflow_couplings` and `overflow_share`, the overflow's share of the sum of all couplings. With `write_back = true`, the overflow of the last trace is inserted into the model after the solve, so the next solve has those pairs in its pattern.

## Retrace trigger and convergence

A trace reads the temperatures only through the emissivity tables, so the couplings follow the temperatures of the nodes owning an active face whose emissivity is a table, and of no other node. Those are the *checked* nodes (`RetracerStatistics::checked_nodes`); with a per-node map, the listed nodes among them. A model without an emissivity table is traced by `initialize()` and never again.

Before each callback the retracer traces again when an emissivity table was edited (`set_table_values`, `set_table_x`; writing the values a table already holds is no edit) since the last trace, or when a checked node moved more than its `retrace_dT` since the last trace **and** the emissivity of one of its tabled faces changed, relative to its value at that trace, by more than `retrace_d_emissivity`. With both thresholds at 0 (the defaults) that is any change of an emissivity: a node moving along a flat stretch of its table, or outside a table that holds its end values, traces nothing, since the couplings would come out the same. The emissivities of a checked node are looked up as the next trace would, so a temperature outside a table is reported with the solve's out-of-range tables even when no trace follows. After each linear solve whose own test passed, it accepts convergence only when no table was edited and no checked node passes the same test with its threshold raised to `max(retrace_dT, tolerance)`, against the trace that solve used.

What the couplings at convergence are worth:

- Both thresholds at 0: a trace at the final temperatures.
- `retrace_d_emissivity = r`, `retrace_dT = 0`: every tabled emissivity within a fraction r of its value at the final temperatures. A face that sees only space has a coupling ε·A, off by the same fraction; a node that loses its heat mostly that way is off by about r/4 of its absolute temperature (r = 0.01 at 300 K: 0.75 K).
- `retrace_dT = d`, `retrace_d_emissivity = 0`: every checked node within d of its temperature at the trace, so an emissivity within slope × d.
- Both above 0: a retrace needs both, so the looser governs: an emissivity may be off by the larger of r·ε and slope × d. Set the one that should govern and leave the other at 0.

`retrace_d_emissivity = std::nullopt` gives the behaviour before the emissivity test existed: every node owning an active face is checked, tabled or not, on its temperature alone, and a model without a table traces again whenever a radiating node moves. It is there to compare with earlier runs; the results are the same up to the noise of the rays, with more traces.

Tracing has a cost comparable to a solver iteration: with 1000 rays per face, a retrace costs about one Crank–Nicolson iteration above a few hundred nodes, and more than that on smaller models. With both thresholds at 0 a transient step needs at least one trace per iteration while an emissivity changes, and tracing can take most of the run. A positive threshold traces less, at the price of couplings up to the threshold old. `retrace_d_emissivity` measures the age by what the couplings depend on, the emissivities, relative to their size: a coating that is steep in one range and flat in another traces where it is steep only, and a low emissivity is followed as closely, in relative terms, as a high one. (Between faces that reflect onto each other a coupling also moves with the emissivities of the faces it reflects on.) The table below varies `retrace_dT`. It was measured before the emissivity test existed, when every radiating node was checked on its temperature alone (`retrace_d_emissivity = std::nullopt` today); on this plate every node is tabled, so the default traces about as often. 32 × 32 plate (1024 nodes) with an emissivity going from 0.15 to 0.75 over 250-350 K, 300 steps of 10 s:

| `retrace_dT` | retraces | solve time | max difference from `retrace_dT = 0` |
|---|---|---|---|
| 0 | 600 | 37.9 s | — |
| 0.1 K | 88 | 17.5 s | 0.020 K |
| 0.5 K | 22 | 15.0 s | 0.072 K |
| 2 K | 6 | 14.8 s | 0.007 K |
| 5 K | 2 | 14.6 s | 1.36 K |

The error is not monotone in the threshold: it depends on when the retraces fall. Start from 0 for a reference and raise the threshold while the result stays within what the analysis needs. A per-node map limits the checks to fewer nodes, or gives some of them a threshold of their own.

The traced couplings carry the noise of single-precision sums, about 1e-6 relative. A steep emissivity amplifies it, so a solver `tolerance` far below 1e-4 K may never be met.

## Recomputing instead of tracing

With `RetraceMethod::GEBHART` the retracer traces once, in `initialize()`. It traces the paths the light takes when no face reflects diffusely: every face absorbs all it does not reflect specularly or transmit, `c = 1 - specular - transmissivity`. Those paths, specular reflections and transmissions included, do not depend on the emissivities. Each later update (the pattern states, then every retrace a trigger asks for) solves the radiosity equations for the current emissivities on the CPU:

    GR = diag(A eps) (I - E diag(c - eps))^-1 E diag(eps)

with `E` the share of a face's diffuse emission that reaches each face, directly or through specular paths, summed over the faces of each node. The system is solved in a symmetric positive definite form by Cholesky. The faces whose emissivity does not follow a temperature (no table, or no node) are eliminated once in `initialize()`; an update then factorizes only the system on the tabled faces. When a callback edits the table of a face without a node, whose emissivity is the table's at 273.15 K, the next update traces again and eliminates them with the new value. The result is exact for the traced paths: it does not depend on which faces were eliminated, and an update brings no new rays and no new noise.

```cpp
auto retracer = std::make_shared<rad::RadiativeRetracer>(
    device, *gmm, tmm, /*space_node=*/1000, trace, rad::AccumConfig{},
    std::set<rad::PatternState>{rad::PatternState::LOW,
                                rad::PatternState::MID,
                                rad::PatternState::HIGH},
    /*retrace_dT=*/0.0, /*write_back=*/true, /*retrace_d_emissivity=*/0.0,
    rad::RetraceMethod::GEBHART);
```

What differs from a trace:

- A face sends out what it reflects diffusely evenly over its area; the trace sends it from where each ray hit. On faces that are large compared with how fast their irradiation varies the two differ by more than the ray noise, as for `gebhart_node_factors()` (a closed cube with each wall one face: about 6 % on the opposite walls). Refining the faces brings the two together; the nodes can stay as they are.
- Where no face reflects diffusely (every emissivity at its face's `c`), the recompute is the trace, ray for ray.
- The triggers, thresholds, pattern, overflow and write-back are those of a trace. An update is cheap enough that the thresholds can stay at 0.
- The sparse threshold of `AccumConfig` also drops node couplings whose intensive value, `GR / min(sum of A eps of either node)`, is at or below it. Every pair of nodes that light can join through diffuse reflections has a coupling, however small; the coupling cut-off (`AccumConfig::cutoff`) keeps the pattern to the pairs that matter.
- An update does not depend on the number of rays, but its memory and time grow with the square and the cube of the number of tabled faces, where a trace grows about in proportion to the faces. The fewer the tabled faces, the more the recompute gains. More than 20 000 faces that reflect diffusely, or radiating nodes, are refused.

`RetracerStatistics` gives, for this method, `recomputes` (the updates since `initialize()`), `variable_faces` (the tabled faces each update solves for) and `eliminated_faces`; `traces` stays 1 unless the table of a face without a node is edited, and `last_trace_time` and `trace_time` time the recomputes. The solver report's `retraces` counts the recomputes.

With one trace it can take the rays of a final run: the noise of that trace is the only noise the couplings ever carry. A trace made again after an edit has the same rays.

Measured on a closed unit cube whose walls are split into equal faces, painted with an emissivity going from 0.2 to 0.9 over 200-400 K (the hidden test case `[.bench_gebhart]` of `test_retracer.cpp`). Accuracy, as the largest relative difference of the 15 wall-to-wall couplings (one node per wall) from a trace of 100 000 rays per face:

| faces per wall | trace, 2 000 rays | recompute, 2 000 rays | recompute, 20 000 rays | trace, 20 000 rays |
|---|---|---|---|---|
| 1 | 4.6 % | 6.7 % | 7.3 % | 1.3 % |
| 3 × 3 | 1.3 % | 1.6 % | 0.87 % | 0.42 % |
| 6 × 6 | 0.74 % | 0.75 % | 0.38 % | 0.26 % |
| 10 × 10 | 0.51 % | 0.55 % | 0.13 % | 0.13 % |

With whole walls as faces the even radiosity costs 7 %; from 6 × 6 faces per wall it is below the noise of 2 000 rays, and at 10 × 10 it no longer shows. A half-specular floor gives about the same figures; taking its specular share as diffuse instead puts the couplings 7.5 % off.

Time of one update, the fastest of five, with one node per face so that every pair of faces is a coupling (trace of 2 000 rays per face; desktop PC with an RTX 4070 and 24 threads; both include writing the couplings into the model):

| faces | trace | recompute, every wall tabled | recompute, one wall in six tabled |
|---|---|---|---|
| 384 | 6.8 ms | 1.7 ms | 0.8 ms |
| 864 | 23 ms | 11 ms | 5.4 ms |
| 1 536 | 61 ms | 36 ms | 18 ms |
| 2 400 | 158 ms | 92 ms | 48 ms |
| 3 456 | 331 ms | 242 ms | 102 ms |

A transient of 60 updates on the 384-face cube, every wall tabled, against the same run with traces of 50 000 rays per face:

| method | rays per face | time in updates | largest temperature difference |
|---|---|---|---|
| trace | 50 000 | 2.16 s | (reference) |
| trace | 2 000 | 0.42 s | 0.11 K |
| recompute | 2 000 | 0.10 s | 0.12 K |
| recompute | 50 000 | 0.11 s | 0.035 K |

## Steady-state convergence

With a temperature-dependent emissivity, each iteration uses couplings from the previous iteration's temperatures. On a node that loses its heat mostly by radiation, the temperature error is multiplied at each iteration by about

    λ = -(T / 4) · (dε/dT) / ε · (1 - T_sink⁴ / T⁴)

With |λ| ≥ 1 the plain iteration oscillates and never converges: for the coating above, λ ≈ -1.1 to -1.3 near 280-290 K. Raising `retrace_dT` or `retrace_d_emissivity` does not fix this: it freezes the couplings once the swing fits inside the threshold, and the answer is then off by about the threshold.

The solver settings `relaxation` and `relaxation_mode` damp the update to `T ← T + ω·ΔT`, which multiplies the error by `1 + ω(λ - 1)`:

- `RelaxationMode::ADAPTIVE` (default) starts at ω = `relaxation` and estimates ω from the last two changes (Aitken's method). A loop that converges without damping keeps ω = 1 and gives the same iterations and temperatures as before.
- `RelaxationMode::FIXED` uses `relaxation` at every iteration. A fixed ω < 1 also slows down models that did not need it.
- The iteration that meets the tolerance always takes the full step, and the convergence test always uses the full change.
- Both apply to the steady state and to the Crank–Nicolson inner iterations. In a transient the capacities damp the lag, but long time steps, thin parts and nodes without capacity can still oscillate.

On the 32 × 32 plate the plain steady state did not converge in 200 iterations (1.36 K off); with `ADAPTIVE` it converged in 7 iterations. The default `max_iterations` is 10: a model with steep emissivities may need more. The report gives `min_relaxation` and `last_relaxation` when ω went below 1, which shows how hard the model was to converge.

The same applies without a GPU to any coupling written as a formula of a temperature, such as `GR(1,1000) = eps_paint(T1)`.

## Report

`SolverReport` fields filled during a solve with a retracer:

| Field | Meaning |
|---|---|
| `retraces` | traces made during the solve (recomputes with `RetraceMethod::GEBHART`) |
| `overflow_couplings` | couplings of the last trace without a place in the model |
| `overflow_share` | their share of the sum of all couplings of the last trace |
| `min_relaxation`, `last_relaxation` | smallest and last relaxation factor (1 when no damping was needed) |

All appear in `to_string()` (the relaxation line only when ω went below 1) and `to_dict()`.

## Restrictions

- IR only: solar optical properties and solar loads are not recomputed.
- An edit of a table's values (`set_table_values`, `set_table_x`) in a callback during a solve triggers a retrace, and the next solve needs `initialize()` first, as after an edit between solves or a change of the model's structure.
- The geometry is read at construction.
- When the trace works in blocks of faces, each retrace is much slower than the first trace. `AccumLayout::Tiled` always does, and `Dense` does when its table (8 bytes per pair of faces) does not fit in one buffer of the device: above about 16 000 faces for a limit of 2 GiB and 23 000 for one of 4 GiB.
- A GPU with ray-tracing support is required (`radiative::is_available()`).
