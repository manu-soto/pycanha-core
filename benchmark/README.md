# Benchmarks

Synthetic problems that time the parts of pycanha-core a thermal analysis spends
its time in, so that a change that slows them down is seen before it is merged.
Everything is generated from fixed sequences: the same size gives the same
problem on every machine, and no model data is needed.

## The cases

| Case | What is timed | Size |
|---|---|---|
| `network.build` | adding the nodes and couplings one call at a time, as a reader or a script does | nodes |
| `network.build_bulk` | the same network through the bulk calls | nodes |
| `network.steady` | steady state with radiation, default solver settings | nodes |
| `network.transient` | Crank-Nicolson transient, default solver settings | nodes |
| `scene.build` | meshing the spacecraft and building the radiative scene | faces |
| `scene.vf` | view factors of every face | faces |
| `scene.exchange_ir` | infrared exchange factors, every bounce | faces |
| `scene.solar` | absorbed sunlight, direct and reflected | faces |
| `orbit.loads` | per orbit position: move the planet, trace the Sun (with eclipse), the planet's infrared and its albedo | positions |

- **Network.** side³ nodes on a cubic lattice and one boundary node for deep
  space. Conduction between neighbours; radiation inside the block to the nodes
  two cells away and to the face diagonals; the outer nodes radiate to space.
  One node in ten has no capacity, one in five dissipates. The temperatures stay
  near 250 K at any size.
- **Scene.** A unit box open at the top (white paint) with parallel fins inside
  (aluminised, mostly specular), every plate meshed d × d with both sides
  active: 2 d² (5 + fins) faces. Rays escape through the top, the fins shadow and
  reflect each other.
- **Orbit.** The same box on a circular orbit around a meshed planet (radius 50 m
  at 55 m: small so the single-precision geometry stays exact) with the Sun 20°
  above the orbit plane. The planet is its own part and moves between positions;
  the scene is not rebuilt.

Each case reports its time and one number of its result (the sum of the view
factors, the absorbed power, the mean temperature...). Two builds are only
compared on the same work: a changed result is shown next to the times.

## Building and running

```
conan create . --build=missing ... -o "&:PYCANHA_OPTION_BENCHMARKS=True"
```

or, in a configured build tree, `-DPYCANHA_OPTION_BENCHMARKS=ON` and the target
`benchmarks`. The CI profile (`options-ci`) builds it, and ctest runs
`benchmarks --smoke` (every case once at a tiny size, with its consistency checks:
view-factor closure, steady-state energy balance, sunlight and eclipse in the
orbit) and the checks of `compare.py`.

```
benchmarks [--size smoke|small|medium|large] [--nodes N] [--faces N]
           [--case TEXT]... [--repeat R] [--json FILE] [--label TEXT] [--list]
```

| Size | Nodes | Faces | Steps | Rays per face | Orbit positions |
|---|---|---|---|---|---|
| smoke | 64 | 48 | 5 | 200 | 2 |
| small | 1 000 | 1 024 | 50 | 500 | 4 |
| medium (default) | 8 000 | 10 000 | 100 | 1 000 | 12 |
| large | 64 000 | 50 176 | 100 | 1 000 | 24 |

`--nodes` and `--faces` set the network and the scene to about that size on top of
a preset. The radiative cases need a ray-tracing device and are skipped without
one. `--repeat` (3 by default) runs each case again from scratch; the report keeps
every time. A case whose timed work is short (building a network or a scene, one
batch of sunlight) repeats it until `--min-seconds` (0.2 s) have passed and reports
the mean of one execution, with the count in `iterations`.

## Comparing two builds

```
benchmarks --json base.json      # with the reference build
benchmarks --json head.json      # with the build under test
python benchmark/compare.py base.json head.json
```

`compare.py` judges each case on the shortest time of each side and exits with
1 when one is more than 25 % slower (`--threshold`) or failed. Several reports per
side (`--base a1.json a2.json --head b1.json b2.json`), made in alternation on one
machine, damp the drift of a shared computer. Times only compare on one machine.

The workflow `benchmarks.yml` does this for every pull request: the pull request
and its base built on the same runner, three interleaved runs each at
`--size small --nodes 8000`, the radiative cases on lavapipe, threshold 30 %.
