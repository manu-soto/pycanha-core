# Formulas

A formula sets one target entity: a temperature `T<n>`, a capacity `C<n>`, a load `QS<n>`, `QA<n>`, `QE<n>`, `QI<n>`, `QR<n>`, or a coupling `GL(i,j)` / `GR(i,j)`. Each target has at most one formula. `tm.formulas()` holds them.

```cpp
tm.parameters().add_parameter("heater_power", 50.0);
tm.parameters().add_table("cp_al", LookupTable1D(T_K, cp));       // [K] -> [J/(kg K)]

tm.formulas().add_formula("QI1", 12.5);                           // constant
tm.formulas().add_formula("GL(1,2)", "contact_conductance");      // parameters
tm.formulas().add_formula("C1", "0.12 * (1 + 2e-3 * T1)");        // entities
tm.formulas().add_formula("C2", "0.5 * cp_al(T2)");               // table call
tm.formulas().add_callable_formula("QI2", [&] { return power(); }); // callable
```

Formulas are stored by target. `find(target)` and `contains(target)` look one up in constant time, and `formulas()` goes through all of them in insertion order. `find()` and `formulas()` build a `Formula` object for each formula they return; the collection keeps no such objects, so two calls give two objects with the same content.

## Evaluation order

Formulas run in insertion order, so a formula may read what an earlier one set. During a solve the model applies all formulas at every callback, after updating `time` and the tables evaluated at a parameter, and before the C and Python user callbacks. A steady-state solve also applies them once before its first linear solve, so it starts from the parameters as they are, and a transient applies them before its first step. A value written by hand on something a formula writes is therefore replaced when the next solve starts. A removed formula leaves the order of the others unchanged; a formula added again goes to the end.

Two switches turn parts of this off, independently and at any time:

- `formulas().active = false` stops applying the formulas: their targets keep their values. `time` and the tables evaluated at a parameter are still updated, and a solve still validates and compiles the formulas, so turning them back on during a solve works.
- `callbacks_active = false` on the model turns off the C and Python user callbacks only; `time` and the formulas are still updated.

The compiled program runs some formulas earlier than their position, with exactly the results of insertion order. A formula is *independent* when it reads no formula target and no earlier formula reads its target; independent formulas run first, in any order, then the others in insertion order. A callable formula counts as reading everything, so no formula after one is independent.

`move_formula(target, before)` moves a formula to just before another one, and `move_formula_to_end(target)` to the end. Both return `false` when a target has no formula. The new position counts as the formula's insertion position. A move goes through the whole list once; it is meant for occasional changes, not for building a model.

## Formula kinds

`Formula::kind()` follows from what the expression reads:

| Kind | Reads | Notes |
|---|---|---|
| `Constant` | nothing | evaluated once, when the formula is created |
| `Parameters` | parameters only, including `time`, the values of tables evaluated at a parameter, and table calls | evaluated again only when what it reads changed |
| `Entities` | at least one entity | |
| `Callable` | anything | a C++ callable, see below |

## Expressions

Expressions accept numbers, parameters, entities, table calls and these operations:

- `+`, `-`, `*`, `/` and powers, written `**` or `^`;
- `exp`, `log`, `sqrt`, `abs`, `sign`, `floor`, `ceiling`, `max`, `min` (any number of arguments), `atan2`;
- `sin`, `cos`, `tan`, `cot`, `sec`, `csc`, their inverses (`asin`, ..., `acsc`), the hyperbolic functions and their inverses;
- the constants `pi` and `E`.

A parameter goes before a constant of its name: with a parameter `e`, or `E`, a formula that says `E` reads the parameter, and `exp(1)` is still the number. The same holds for the other constants of the parser (`e`, `EulerGamma`, `Catalan`, `GoldenRatio`, `I`, `oo`, `inf`, `zoo`, `nan`, `True`, `False`). A name is looked up when the formula is added, so add the parameter first; a copy of the model reads it the same way.

Every other symbol must be a parameter or an entity of the model, and every other call must call a table (see below), `name(argument)` or `name(from, to)`. An unknown function, a table call with another number of arguments, or a table named without a call is refused when the formula is added.

Expressions are lowered to a short sequence of evaluator operations. Integer powers up to 64 are computed by multiplication and `x**1` costs nothing. Functions without an operation of their own (`gamma`, `erf`, `loggamma`, ...) are evaluated by SymEngine's double evaluator; a table call inside such a function is refused.

## Shapes

Before a formula is parsed, its numbers and node numbers are taken out of the text. What is left is its *shape*:

```
GL(12,13) = 0.0125 * k_al((T12 + T13) / 2)
  shape:  GL({0},{1}) = {#0} * k_al((T{0} + T{1}) / {#1})
  values: nodes 12, 13; numbers 0.0125, 2
```

Formulas of the same shape share one parse and one list of evaluator operations, and each formula stores only its own node numbers and numbers. A model read from a file with a million couplings written in two ways has two shapes, whatever order the formulas come in. Only the first formula of a shape pays for the parse.

- Names are read as the parser reads them: parameters, table names and functions stay in the shape; `T12`, `QI3`, `GL(12,13)` become node slots. A node number used twice (the target's nodes and the temperatures it reads) is one slot.
- A number written as an exponent stays in the shape, so `T1**2` keeps the integer power operation, and `T1**2` and `T1**3` are two shapes.
- Two formulas share a shape only when their text matches apart from numbers, node numbers and blanks: `g*k(T1)` and `k(T1)*g` are two shapes.
- Expressions are printed from the shape and the formula's numbers when asked for (`ExpressionFormula::expression()`). The printed text keeps the blanks of the first formula of the shape and writes numbers in their shortest exact form (`2.5e-3` prints as `0.0025`, a negative number in parentheses). It is meant for reading, not for parsing back.

## Templates

A generator that knows its shape passes it once, with named slots, and one array of values per slot:

```cpp
const std::vector<NodeNum> a{1, 2, 3}, b{2, 3, 4};
const std::vector<double> g{0.0125, 0.0130, 0.0125};
tm.formulas().add_generated_formulas(
    Origin::conduction_builder,
    FormulaTemplate{.target = "GL({a},{b})", .expression = "{g} * k_al((T{a} + T{b}) / 2)"},
    std::vector<NodeSlot>{{.name = "a", .values = a}, {.name = "b", .values = b}},
    std::vector<NumberSlot>{{.name = "g", .values = g}});
```

- `{a}` inside an entity (`T{a}`, `QI{a}`, `GL({a},{b})`) takes node numbers, `{g}` on its own takes numbers.
- The target must be one entity. The table and every other name are fixed by the template; numbers written in the template stay as written.
- A malformed call throws `std::invalid_argument` and adds nothing: a slot without values, values for a slot the template does not use or uses as the other kind, slots of different lengths, a target that is not one entity, an expression that does not parse.
- The collision rules of generated formulas apply to each formula (see below). A formula reading an entity that does not exist is reported in `failed`.
- `add_formulas(shape, nodes, numbers)` is the same call for user formulas. It checks every formula first and adds none when a target already has a formula, appears twice in the call or reads an entity that does not exist.

Each formula added by a template is an ordinary formula: it is found, printed, removed and moved one at a time.

## Tables

A table is a named 1D function of one argument, stored with the parameters:

```cpp
tm.parameters().add_table("k_al", LookupTable1D(T_K, k, InterpolationMethod::Linear,
                                                ExtrapolationMethod::Constant));
tm.formulas().add_formula("GL(1,2)", "2.5e-3 * k_al((T1 + T2) / 2)");
```

- The argument is any expression of entities and parameters.
- Interpolation: `Linear`, `NearestLower`, `NearestUpper` or `Step`. Extrapolation: `Constant` holds the end value, `Linear` extends the end segment, `Throw` throws `std::out_of_range`, `Periodic` repeats the table.
- `Periodic`: the period is `x_last - x_first`, and the argument is wrapped into `[x_first, x_last)`. The table needs at least two points and its first and last values must be exactly equal: writing values that break this, or selecting `Periodic` for such a table, throws `std::invalid_argument`. A table evaluated at `time` repeats a load over a transient this way.
- Table names share the parameters' name space, ignoring case: a table cannot take the name of a parameter, an entity token (`T`, `C`, `QS`, `QA`, `QE`, `QI`, `QR`, `GL`, `GR`), `time`, or a built-in function or constant.
- Adding, removing or replacing a table is a change of the parameters' structure, refused while a solve runs.
- `set_table_values(name, y)` and `set_table_x(name, x)` overwrite the values in place: the size stays and `x` must stay strictly increasing. They change no structure, so a callback may edit a table during a solve and the next lookup reads the new values.
- Removing a table that formulas call is allowed. The next validation names those formulas, as for a removed node.

**The mean between two arguments.** Called with two arguments, `name(from, to)` is the mean of the table between them: its integral from `from` to `to` divided by `to - from`, in either order, and `name(from)` when both are equal. The integral is exact, summed over the segments between the two arguments, for every interpolation and extrapolation: outside the range it integrates what the table gives there (`Constant` records the outer argument, `Throw` throws, `Periodic` counts whole periods).

A conductor of conductivity k(T) between two nodes carries, in steady one-dimensional flow, `G0 * k(T1, T2) * (T1 - T2)` exactly, where G0 is its conductance per unit conductivity (the Kirchhoff transform: the flow is G0 times the integral of k between the two temperatures). `G0 * k((T1 + T2) / 2)` is the usual approximation; with linear interpolation both agree while T1 and T2 lie in one segment of the table, and differ by at most |change of slope| · |T1 - T2| / 8 for each breakpoint between them. The mean searches the table once, as a value does, then adds one step per breakpoint between the two arguments.

```cpp
tm.formulas().add_formula("GL(1,2)", "2.5e-3 * k_al(T1, T2)");   // exact in steady 1-D flow
```

**Tables evaluated at a parameter.** `add_table(name, data, "time")` looks the table up at the parameter `time` once per callback and publishes the value as a parameter with the table's name. Formulas then read `name` as a parameter: one lookup per callback however many formulas read it, and those formulas keep their derivatives. The same table can still be called with another argument, e.g. `name(time - 60)`. Any parameter that stores a double can serve as the argument.

**Generated tables.** A generator writes its tables with `add_generated_table(origin, name, data)`. A `user` table with that name stays and the call logs a WARN (`kept_user`). A generated table of any origin has its data and origin replaced (`overwritten`), with a WARN when the origin differs. Tables are never removed by a regeneration.

### Out of range

A query outside a table's range is recorded per table: the time of the first one (from the `time` parameter), its argument, and the smallest and largest argument seen. After each solve, one WARN lists every table queried outside its range and the same line is added to the solver report's `warnings`. `Parameters::table_ranges()` returns the records until the next solve starts.

- `Linear` extrapolation never reports: extrapolating was asked for.
- `Periodic` tables have no outside: no finite argument is reported.
- `Throw` throws at the first such query.
- A NaN argument is reported and gives NaN, and so does an infinite one to a `Periodic` table.

Recording costs nothing in range: only the out-of-range branch of a lookup writes the record.

## Derivatives

Every expression formula has derivatives with respect to what it reads: its parameters (tables evaluated at a parameter included) and its entities. They are built once per shape, on first use, by parsing and differentiating the shape, and lowered to evaluator operations like the formula itself. `calculate_derivatives()` evaluates them at the current values and keeps them on the `Formula` object the call was made on: `get_derivative_values()` then holds one value per parameter of `parameter_dependencies()`, then one per entity of `entity_dependencies()`, in those orders. An input without a closed-form derivative (a function the evaluator cannot differentiate, such as `max` or `abs`) makes `calculate_derivatives()` throw `std::runtime_error`, naming the shape and the input. `Formulas::calculate_derivatives()` builds the derivatives of every `Parameters` shape, so such a shape is reported at once.

The sensitivity solvers (`SteadyState::jacobian()` and `linear_response()`, `JacobianPropagation`) take the parameters selected in `parameters_with_derivatives()` and compile what they need with `Formulas::compile_derivatives(parameters)`:

- A formula is kept when it reads a selected parameter, a node temperature, or the target of another kept formula. Its partial derivatives are formed with respect to each selected parameter, each node temperature and each target of a kept formula it reads. A formula that reads the value of a table evaluated at a selected parameter reads that parameter too, through the slope of the table there; so does one that reads a table evaluated at the value of such a table. Anything else it reads is a constant to the sensitivities: a parameter not selected, a coupling, load or capacity no kept formula sets, and the target of a callable formula (a callable has no derivatives).
- The kept formulas are ordered so that each comes after the kept formulas whose targets it reads, so the chain rule runs in one pass: `QI2 = 2 * QI1` with `QI1 = k * T1` gives `QI2` the derivatives `2 k` with respect to `T1` and `2 T1` with respect to `k`. Formulas that read each other's targets in a loop, or a formula its own target, have no order and are refused with `std::invalid_argument`, naming one of them.
- A selected parameter without a closed-form derivative in a formula that reads it is refused (`std::runtime_error`). A temperature or formula target without one is left out of the sensitivities (as zero), and the solver warns, with the count and the first case.
- The partial derivatives of formulas of one shape share one run of operations and are evaluated 256 formulas at a time, as the formulas are (see Evaluation). A solver evaluates them again at every state it needs, so the derivatives of formulas of `time` follow the time.

A selected parameter read by no formula is refused (`std::invalid_argument`), and so is a selection that is empty. Callable formulas list no dependencies, so a parameter only a callable reads counts as read by no formula.

## Formulas of the temperatures and the solvers

A formula that reads node temperatures makes its target follow the temperatures during a solve: a coupling, a capacity, a load or the temperature of a boundary node (one that reads only parameters, constants or other couplings does not). While the formulas are `active`:

- `fixed_couplings = true`, the promise that couplings and capacities stay as they are during the solve, is refused at `initialize()` and at the start of `solve()`, naming such a formula of a coupling or a capacity;
- the sensitivities include how those targets change with the temperatures. The energy balance f_i = Σ GL_ij (T_j − T_i) + σ Σ GR_ij (T_j⁴ − T_i⁴) + Σ GF(u → i) (T_u − T_i) + Q_i gains df/dT from every formula of a coupling, load or boundary temperature, and a transient step its capacity term dC/dT, so the derivatives are those of the solved model with temperature-dependent properties. The network's factors hold the tangent without these terms; GMRES on those factors adds them (no second factorization), and needs a few iterations per step when the properties change slowly with the temperatures. A retracer, which changes radiative couplings with the temperatures outside the formulas, is refused by `JacobianPropagation`;
- a transient with such a capacity and `capacity_scheme = AVERAGE_RATE` (the default) warns at `initialize()`, naming one: averaging the rates dT/dt = Q / C over a step does not keep the energy when C changes, and stores Q·dt·(1 + (C1 − C0)² / (4 C0 C1)) in a step of a lumped node. `AVERAGE_CAPACITY` keeps it exactly while C is linear in T over the step. With `iteration_method = ESATAN` there is no such warning: the capacity scheme does not apply to that iteration.

`JacobianPropagation` differentiates the steps of the capacity scheme the solve uses, so its derivatives match central differences of solves of the same steps to the solver's tolerance.

A table call is differentiated through the table's slope. For `Linear` interpolation that is the slope of the segment that holds the argument, and of the segment above it at a breakpoint, so a derivative jumps where the argument crosses a breakpoint. The stepped interpolations, inside the table's range, and `Constant` extrapolation have a slope of zero; `Linear` extrapolation has that of the end segment, whatever the interpolation. A `Periodic` table takes the slope at the wrapped argument, so its last point has the slope of the first segment.

The mean `name(from, to)` has the derivative `(name(from, to) - name(from)) / (to - from)` with respect to `from`, and the same with the arguments swapped with respect to `to`; when both are equal, half the slope at that point for each.

## Callable formulas

`add_callable_formula(target, function)` takes a `std::function<double()>`. The formula calls it on every apply, at its position in the insertion order, and writes the returned value to the target. The Python bindings use it for formulas written as Python functions.

What a callable reads cannot be known, so a callable formula counts as reading every entity:

- every formula added after it is treated as depending on its result, so no later formula is ever evaluated before it;
- it lists no parameter or entity dependencies;
- it has no derivatives (`get_derivative_values()` returns null);
- `get_value()` returns the last value written, without calling the function, and NaN before the first apply.

Add callable formulas after the expression formulas that do not need their result: an early callable makes everything after it depend on it.

## Origins and generated formulas

Every formula and table records who wrote it, `origin()`:

| Origin | Writer |
|---|---|
| `user` | `add_formula`, `add_callable_formula`, `add_table` |
| `conduction_builder` | the conduction builder |
| `etms_reader` | the `.erg` / `.etms` geometry reader |
| `esatan_tmm_reader` | the thermal model input (`.d`) reader |
| `steptas_gmm_reader` | the STEP-TAS geometry reader |
| `orbital_loads` | the writer of the loads of an orbit |

A formula added one at a time is always a `user` formula, also when it is a copy of a generated one. Generators add their formulas with `add_generated_formulas(origin, formulas)` (a list of targets and expressions) or with a template (see above); both return a `GenerationReport`. On a target that already has a formula:

- a `user` formula stays, and the generated one is dropped (`kept_user`);
- a generated formula, of any origin, is removed and the new one goes to the end of the list (`replaced`);
- an expression that is refused is skipped (`failed`, with the message), and a formula already on the target stays.

One WARN per call sums up the collisions and failures, with the first few targets; DEBUG lists each one. A generator that writes its formulas again first removes all of its own with `remove_formulas(origin)`, so formulas it no longer produces are gone. `add_formula` still throws on a target that has a formula: remove it first.

A removed formula of a template leaves a hole that costs one byte until more than half of the formulas stored with it are removed; the next compile then packs them. Adding a formula back on that target makes a new formula at the end of the list.

`dependencies()` groups the targets of the formulas by the parameters, entities and tables they read. A formula that reads a table evaluated at a parameter is under the name of the table, not under that parameter.

## Compilation and model changes

`compile_formulas()` builds one program for all formulas. Formulas of the same shape that run one after another share one run of operations, with their own value pointers and numbers; independent formulas are grouped by shape, so a template compiles to one run. `apply_formulas()` runs it, and compiles first when something the program points into changed since the last compile: a formula added or removed, a parameter or table added, removed or replaced, a node added or removed, or a coupling added. Values can change freely, table values edited in place included. On an unchanged model a solve does no formula work beyond comparing these counters, and `compile_formulas()` can be called ahead of a solve to pay the cost earlier.

Removing a node or a table is never refused, even when formulas use it. The next validation (`validate_for_execution()`, called by `compile_formulas()` and by a solve) checks every formula's target, inputs and tables, and throws `std::runtime_error` with the number of formulas that cannot run and the first few, so a solve never starts on a broken formula. Remove or fix them, then solve again.

## Evaluation

- **Blocks.** A run of 4 or more formulas of one shape, none of which reads another's target, is evaluated 256 formulas at a time: each operation is one loop over the 256 formulas instead of one step per formula. Shorter runs, and runs whose formulas read each other (a chain `QI2 = QI1 + 1`, `QI3 = QI2 + 1`, ...), are evaluated one formula at a time. Both give the same values.
- **Formulas that read only parameters** (the `Parameters` kind) are evaluated again only when a parameter or table they read changed since the last apply; otherwise the values stored then are written to their targets again. A change is a value written through `Parameters`: `set_parameter`, `set_internal_parameter`, `set_table_values`, `set_table_x`, and the tables evaluated at a parameter. Writing the same value again is no change.
- **Threads.** The blocks of the independent formulas may be shared among threads, and so may the blocks of one long run among the other formulas. Whether that pays depends on the formulas and on the machine: waking the other threads costs tens of microseconds per apply, more than a few thousand cheap formulas take on one thread. So the first apply after a compile runs on one thread, and the second runs on one thread and is timed, which gives the time of one block. From the third, each apply predicts its time on one thread from the number of blocks it has to evaluate, which changes from apply to apply as formulas that read only parameters replay their values, and uses the thread count expected to be fastest from that prediction and the pool's own wake-up cost (measured once per thread count), or stays on one thread unless that saves at least a fifth. The values do not depend on the thread count. The count available is the global `pycanha::solver_threads()` (see below), or a solver's `threads` setting during its callbacks. The threads wait without spinning between applies, so they take no time from the solver's own threads. A child process created by `fork()` (Python's `multiprocessing` on Linux by default up to Python 3.13) starts with new threads of its own: the parent's threads do not exist in it.

With formulas on several threads, a table's out-of-range record (see above) still holds the smallest and largest argument, but its "first" query is the first one recorded, not necessarily the first formula in insertion order. A `Throw` table stops the apply with its exception as before.

### Thread count

pycanha has two process-wide thread counts:

- `pycanha::solver_threads()`: the solvers (where `Settings::threads` is 0) and the formulas. By default MKL's own setting in builds with MKL (`MKL_NUM_THREADS`, else the physical cores), the physical cores otherwise.
- `pycanha::application_threads()`: the boolean cuts of the geometry, the conduction network and node areas built from it, and the assembly of the radiative matrices. By default every logical CPU, because the cuts run faster with two threads per core.

`pycanha::set_threads(n)` sets both for the whole process and `set_threads(0)` restores both defaults. `set_solver_threads(n)` and `set_application_threads(n)` set one of them, whatever `set_threads` did before. `physical_cores()` reports the cores with at least one logical CPU in the process's CPU affinity.

`debug_formulas = true` applies the formulas one at a time and logs each target and value at INFO. It is slower and meant for tracing.
