# Temperature-dependent bulk properties

A `gmm::BulkMaterial` can give its conductivity and its specific heat as tables of the model's parameters, against temperature [K]. The conduction builder (`build_tmm_from_gmm`) then writes the conductances and capacities the material feeds as formulas of the node temperatures, which every solve applies at each iteration:

```cpp
tm.parameters().add_table("k_al", LookupTable1D(T_K, k));      // [K] -> [W/(m K)]
tm.parameters().add_table("cp_al", LookupTable1D(T_K, cp));    // [K] -> [J/(kg K)]

auto aluminium = std::make_shared<gmm::BulkMaterial>("al", 2700.0, 150.0, 900.0);
aluminium->set_conductivity_table("k_al");     // "" removes it
aluminium->set_specific_heat_table("cp_al");
```

- The material keeps its numbers; a reader that does not follow the temperature uses them. The density stays a number.
- The tables are looked up and checked by the build, before anything is written: they must exist, have no negative value, and hold their end values beyond their range (`Constant` extrapolation, the default) or throw there (`Throw`). `Linear` and `Periodic` extrapolation are refused. A table that cannot be followed throws `std::invalid_argument` and leaves the model untouched.
- Beyond its range a `Constant` table holds its end value, and every solve that queried it there says so once, at warning level, with the arguments it saw (see the formulas' out-of-range record).
- `TmmBuildOptions::bulk_tables = BulkTables::NUMBERS` ignores the tables and writes the numbers, as for a material without tables.

## What the build writes

| Quantity | Formula | Weight |
|---|---|---|
| In-plane conductance of one sheet, between nodes at T1 and T2 | `G0 * k((T1 + T2) / 2)` | G0, the conductance per unit conductivity (thickness × width / distance for a flat strip) |
| Conductance through the two sides of a face pair | `A / (t1 / k1(T1) + t2 / k2(T2))` | A, the face area; each side's whole thickness, its table at its own node's temperature, or its number |
| Capacity | `m * cp(T_node)` | m, the mass |

A conductance or capacity that gathers several materials, or a table and a number, is their sum: `G = G_const + G0 * k(T) + ...`, `C = C_const + m * cp(T) + ...`, also across items that share nodes. The formulas have the origin `conduction_builder` and replace every formula of that origin the model held; formulas of the same materials share one template, so a whole model takes a few formula shapes. The values written with the nodes and couplings are those at `initial_temperature`, with each table held at its ends. `min_conductance` judges a conductor that follows a table by its largest value, each table at its maximum, so a conductor that is small at the initial temperature is kept. `TmmBuildReport::conductance_formulas` and `capacity_formulas` count the formulas.

These are the rules of ESATAN-TMS for temperature-dependent bulk properties of automatic conductors and capacitances: the conductivity of an in-plane conductor at the arithmetic mean of its two node temperatures, the specific heat at the node's own temperature, the two sides of a shell in series with their whole thicknesses, each at its own node's temperature, and the end value held beyond a table.

## How accurate

- **In-plane.** With U(T) the integral of k, steady conduction through one material carries G0 · (U(T1) − U(T2)) exactly (the Kirchhoff transform); `G0 * k((T1 + T2) / 2)` is exact while T1 and T2 lie in one linear segment of the table, and off by at most |change of slope| · |T1 − T2| / 8 for each breakpoint between them (about k″ · (T1 − T2)² / 24 for a smooth k). The error goes to zero as the mesh is refined.
- **Through the sides.** Each side reads its own node's temperature, while it spans the temperatures between its node and the interface: its conductivity is off by about its slope times half the temperature drop across it, so the error is first order in T1 − T2, up to about |k′ / k| · |T1 − T2| / 2 when one side holds most of the resistance. Thin sheets have small temperature differences through their thickness.
- **Stepped tables** (`NearestLower`, `NearestUpper`, `Step`) make a conductance or a capacity jump where the temperature crosses a step, and the solver's iterations can then cycle between the two values. Prefer linear interpolation, or the integral mean below for the conductances.

## The integral mean

`TmmBuildOptions::conductivity_mean = ConductivityMean::INTEGRAL` writes the in-plane conductances as `G0 * k(T1, T2)`, the mean of the table between the two node temperatures (see [the mean of a table](formulas.md)). With U(T) the integral of k, steady conduction without sources in a material whose conductivity depends on temperature alone carries G0 · (U(T1) − U(T2)), so a network of such conductors gives the exact nodal temperatures of a steady problem through one material, whatever the mesh, where `ARITHMETIC` (the default, ESATAN's rule) approaches them as the mesh is refined. The mean is continuous across the steps of a stepped table. It costs about the same as a lookup while T1 and T2 lie in one segment, plus a step per breakpoint between them. The conductance through the two sides keeps each side at its own node's temperature.

## Solvers

- **Transients:** use `CapacityScheme::AVERAGE_CAPACITY`. It multiplies the temperature change of a step by the mean of the capacities at its two ends, which is the chord of the enthalpy, and so keeps the energy exactly, only while cp is linear over the step, that is while the node stays within one segment of a linearly interpolated table; a step across a breakpoint has an error of up to m · |change of slope| · ΔT² / 8, and a peak of cp narrower than a step is missed. `AVERAGE_RATE`, the default, averages the rates and stores too much energy as soon as C changes over a step: a transient warns, naming one capacity.
- `fixed_couplings = true` is refused: the couplings and capacities change during the solve.
- `JacobianPropagation` and `SteadyState::jacobian()` include how the couplings and capacities change with the temperatures, through the slopes of the tables (see [the formulas of the temperatures and the solvers](formulas.md)). A slope jumps at a breakpoint of a linear table and is zero on a stepped one, so a derivative there is that of the segment the temperature lies in.
- A capacity or conductance set by hand (`set_C`, a coupling value) on a node or pair that follows a table takes the place of the builder's formula there, so it no longer follows the table. To add a lumped mass or a contact conductance and keep the table, replace the builder's formula with a user formula that includes both: a generated formula never replaces a user one.
