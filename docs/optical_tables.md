# Temperature-dependent absorptances and absorbed loads

A coating's solar absorptivity and IR emissivity may change with its temperature. The IR emissivity changes the radiative couplings, which the [radiative retracer](retracer.md) keeps up to date. Both also change the loads a face absorbs from outside the model: the Sun (solar absorptivity), sunlight reflected by a planet (solar absorptivity) and a planet's own infrared emission (IR emissivity). This page is about those loads.

## Tables on the material

```cpp
tmm->parameters().add_table(
    "alpha_paint", pycanha::LookupTable1D(Eigen::Vector2d(250.0, 350.0),
                                          Eigen::Vector2d(0.25, 0.40)));

auto paint = std::make_shared<gmm::OpticalMaterial>("paint", 0.85, 0.30);
paint->set_absorptivity_solar_table("alpha_paint");   // "" removes it
paint->set_emissivity_ir_table("eps_paint");
```

- The table gives the property against the temperature [K] of the face's node. The specular reflectance and the transmissivity of each band stay numbers, so a change of absorptance is a change of the diffuse reflectance.
- A trace always reads the numbers (`absorptivity_solar()`, `emissivity_ir()`). `GeometryModel::material_table()` lists the table names per row in `MaterialTable::absorptivity_solar_tables` and `MaterialTable::emissivity_ir_tables`.
- `radiative::check_optical_tables(table, parameters)` checks every named table: present, `Constant` or `Throw` extrapolation, every breakpoint in [0, 1] and, with the band's specular reflectance and transmissivity, at most 1. The readers below call it.

## Properties at the temperatures

`radiative::materials_at_temperatures(table, face_temperatures, parameters)` returns a material table with one row per face, each face's tabled properties at its temperature (NaN keeps the number). All its results for one `table` share the face mapping, so a scene built from one takes any other through `RadiativeScene::update_materials()`. A trace with it is the exact answer at those temperatures, at the cost of a trace.

## Carrying a trace to other absorptances

`radiative::rescale_absorption(absorbed, traced, current, band)` multiplies the power each face absorbed in a trace (`traced` properties) by its absorptance ratio, current / traced, and returns a bound on what that misses:

```cpp
const SolarResult loads = accumulator.result();          // at the numbers
const MaterialTable now = materials_at_temperatures(table, face_T, parameters);
const RescaledAbsorption q = rescale_absorption(
    {loads.total.data(), static_cast<std::size_t>(loads.total.size())},
    traced, now, Band::Solar);
// q.absorbed: per-face power; q.bound: bound of sum |exact - q.absorbed|
```

What is exact and what is not:

- A face absorbs a fraction `a` of the light that arrives at it. Light that comes straight from the source, or through specular reflections and transmissions only, does not depend on any absorptance (specular reflectance and transmissivity are fixed), so for it the ratio is exact.
- What changes is the light other faces reflect diffusely. A face `g` whose absorptance moves by `Δa_g` reflects `-Δa_g` times the light arriving at it, `P_g / a_g` with `P_g` its traced absorbed power. Wherever that light goes, at most all of it is absorbed, so

  `Σ_f |exact_f - rescaled_f| ≤ Σ_g |Δa_g| · P_g / a_g = bound`

  for any geometry and any number of reflections (the identity behind it holds for the whole series of reflections, not only the first). A face that absorbed nothing (`a_g = 0`) cannot be rescaled: the bound is then infinite.
- With constant tables, or temperatures where a table gives the number, the ratio is exactly 1 and the result is bit-identical to the trace.

The bound is what a caller compares with its tolerance to decide when to trace again: rescaling costs a multiplication per face, a trace costs a trace. The bound assumes that every watt reflected differently lands on the model and in one direction: faces that see only space, or a convex body, make the true error zero whatever the bound says. Inside a cavity the error comes close to the bound when the change is common to the faces that light each other (a whole coating warming up), and much less when it has both signs. A good use is therefore to trace once at the numbers, solve, trace again at the mean temperatures reached when the bound is too large, and leave to the rescaling only the swing about them.

## At solve time

Loads written as formulas follow the temperatures during a solve. With `P_0` a node's whole traced load and `I = P / a_ref` the power arriving at its tabled faces, which absorbed `P` in the trace at `a_ref`:

```cpp
tmm->formulas().add_formula("QS12", "2.5 + 4.0 * (alpha_paint(T12) - 0.3)");
```

`P_0 = 2.5` W, of which `1.2` W was absorbed by faces painted with `alpha_paint` traced at 0.3, so `I = 4.0` W. The same form, with tables against time instead of numbers, carries the loads of an orbit. Write the factor as the difference `a(T) - a_ref`: it is exactly zero when the table gives `a_ref`, so the load stays bit-identical to the traced one. The ratio `a(T) / a_ref - 1` is not exactly zero for every `a_ref` (a compiled division may multiply by the reciprocal).

## Tracing again

`update_materials` keeps a scene's face mapping, so a scene that is to take the properties at other temperatures must be built from per-face rows: build it from `materials_at_temperatures(table, ...)` (NaN temperatures give the numbers) and update it with later results of the same function.
