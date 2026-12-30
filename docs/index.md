# Index

The documentation currently has two goals:

- describe the implemented library surface and the intended usage pattern;
- document the build, tooling, and release workflows around the repository.

For a concise technical overview of the library itself, start with the introduction page. The remaining pages document operational details.

1. [Introduction](introduction.md): current implementation status, subsystem layout, and a minimal end-to-end solver example.

2. [Formulas](formulas.md): formula kinds, evaluation order, derivatives, and callable formulas.

3. [Temperature-dependent IR emissivity](retracer.md): emissivity tables, the radiative retracer, retrace thresholds, and steady-state relaxation. [Temperature-dependent absorptances and absorbed loads](optical_tables.md): solar absorptivity tables, properties at the temperatures, and rescaled loads with their error bound.

4. [Temperature-dependent bulk properties](bulk_tables.md): conductivity and specific-heat tables, the formulas the conduction builder writes, and the temperature of a conductor.

5. [Logging and profiling](logging.md): logger usage, runtime level control, and profiling configuration.

6. [Intel MKL configuration](mkl-configuration.md): current MKL integration, runtime requirements, and fallback behavior.

7. [Tools](tools.md): formatting, static analysis, testing, packaging, and documentation tooling.

8. [Development workflow](workflow.md): branch, pull request, release, and documentation publishing expectations.

9. [CI/CD](cicd.md): current GitHub workflow coverage for build, test, documentation, and deployment.

10. [FAQ](faq.md)

Check also the **Classes** and **Files** sections for API-level browsing.

