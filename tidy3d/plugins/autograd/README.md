# Automatic Differentiation in Tidy3D

As of version 2.7.0, Tidy3D provides native support for automatic differentiation (AD), empowering you to perform gradient-based optimization and sensitivity analysis of photonic devices directly within your simulation workflow.

The gradient calculation is performed efficiently using the **adjoint method**, which keeps the cost nearly independent of the number of design parameters. In most objectives, only one adjoint simulation is needed because adjoint sources can be grouped by frequency or spatial port. If an objective uses multiple frequencies and multiple spatial ports, the standard adjoint path groups by whichever dimension is smaller, so the number of adjoint simulations is usually the smaller of the unique frequency count and the spatial-port count, and never more than the unique frequency count.

This implementation is powered by the `autograd` library and replaces the previous `jax`-based `adjoint` plugin, offering several key benefits:

*   **Simplicity**: Use standard Tidy3D components like `td.Structure` and `td.Simulation` directly in your differentiable functions.
*   **Ease of Use**: The regular `web.run` entry point is directly differentiable.
*   **Painless Installation**: The core AD framework, `autograd`, is a direct dependency of Tidy3D, removing the installation challenges associated with `jax`.

## Legacy Adjoint Plugin Reminder

The former `tidy3d.plugins.adjoint` (JAX) plugin was deprecated in 2.7 and is fully removed in 2.10. If you are updating older notebooks:

1. Replace `tidy3d.plugins.adjoint` imports (`tda.JaxSimulation`, `tda.JaxStructure`, etc.) with the standard `tidy3d` classes.
2. Switch `jax.grad` / `jax.numpy` to `autograd.grad` / `autograd.numpy`.
3. If you need PyTorch-centric tensors, use the lightweight wrapper in `tidy3d.plugins.pytorch` so you can keep your optimizer stack without touching `jax`.

For new projects, start directly with the native workflow described below.

## How It Works: `autograd` and the Adjoint Method

Tidy3D's AD capability combines two core technologies:

1.  **The `autograd` Framework**: This library automatically tracks all numerical operations in your Python objective function, building a computational graph to calculate derivatives using the chain rule.
2.  **The Adjoint Method**: Tidy3D provides the derivative of the FDTD simulation step (`web.run`) using adjoint simulations and the stored forward fields required for the backward pass.

When you request a gradient, Tidy3D and `autograd` work together behind the scenes:
1.  **Forward Pass**: Your code executes, running a standard FDTD simulation and calculating your scalar objective value. Tidy3D automatically stores the fields required for the subsequent gradient calculation.
2.  **Backward Pass**: `autograd` propagates gradients backward. When it reaches the simulation step, Tidy3D sets up the required adjoint simulations and uses both forward and adjoint fields to efficiently compute the gradients with respect to the traced simulation parameters.

Although `autograd` is used internally, Tidy3D includes a lightweight PyTorch wrapper for users who want to keep PyTorch-centric tensors and optimizer code. See the PyTorch wrapper [here](https://docs.flexcompute.com/projects/tidy3d/en/latest/api/plugins/pytorch.html).

### Forward/Adjoint Flow

The forward and backward passes follow this data flow:

* Forward: design parameters -> build `td.Simulation` -> `td.web.run()` -> `SimulationData` plus traced fields -> scalar objective.
* Backward: `autograd.value_and_grad()` propagates the objective gradient, Tidy3D launches the required adjoint simulations, and the result is returned as gradients for the design parameters.

## Basic Workflow

An inverse design optimization loop in Tidy3D generally follows these steps:

1.  **Define a function** that creates your `td.Simulation` based on a set of design parameters.
2.  **Define an objective function** that:
    *   Takes the design parameters as input.
    *   Calls the simulation-creation function.
    *   Runs the simulation via `web.run()`.
    *   Post-processes the results from the `SimulationData` object to return a single, real scalar value (the figure of merit).
3.  **Get the gradient function** using `autograd.value_and_grad()`.
4.  **Run an optimization loop** that iteratively calls the value-and-gradient function and updates the parameters using the computed gradient.

## Key Features at a Glance

* **Geometry + Material coverage**: Optimize most geometries (including `PolySlab` sidewall angles or `TriangleMesh` vertices) and dispersive media without custom wrappers.
* **Topology-friendly workflows**: `CustomMedium` plus filters/projections in `tidy3d.plugins.autograd` let you impose fabrication constraints while staying differentiable.
* **Broadband + adjoint throttling**: Adjoint jobs are auto-grouped by frequency or spatial port, can optionally compress compatible `FieldData` sources with PCA, and are limited by `max_num_adjoint_per_fwd`.
* **S-matrix gradients**: Differentiate objective functions involving supported scattering-matrix modelers when the underlying simulations are autograd-ready.
* **Far-field aware**: Near-field monitors can feed local `FieldProjector` steps, so you can optimize flux or far-field metrics. Objective functions cannot currently differentiate through server-side projection monitor data directly.

## Adjoint Job Count and Parallel Adjoint

The number of adjoint simulations depends on which simulation outputs the objective uses, not on the number of design parameters. The standard adjoint path first builds adjoint sources from the objective's vector-Jacobian product (VJP), then groups them by frequency or spatial port, whichever yields fewer simulations:

* If several objective terms use the same spatial port at multiple frequencies, they can usually be combined into one broadband adjoint simulation.
* A broadband diffraction port with a fixed in-plane wave vector can split into several adjoint simulations when one grouped source cannot launch all its frequencies accurately, for example near an order's grazing angle or in a strongly dispersive medium.
* If several objective terms use the same frequency at multiple spatial ports, they can usually be combined into one single-frequency adjoint simulation.
* If an objective uses multiple frequencies and multiple spatial ports, the standard path uses whichever of frequency grouping and port grouping needs fewer simulations.

Unused frequencies in monitors increase forward-run field and permittivity data size, but they do not by themselves create adjoint simulations. Only frequencies that participate in the objective contribute adjoint sources.

### Experimental FieldData Source Compression

Objectives built from `FieldMonitor` data, such as custom flux or field-overlap figures of merit, can generate one `CustomCurrentSource` adjoint source for each frequency. When those source profiles are nearly linearly dependent, Tidy3D can optionally replace the original frequency-indexed source set with a smaller set of broadband principal-component sources, reconstructing the per-frequency adjoint contribution through the usual post-run normalization coefficients.

Three modes share that spatial decomposition and differ only in how the retained modes are injected:

| Mode | Adjoint simulations | Falls back to standard grouping when |
| --- | --- | --- |
| `"pca"` | one per retained spatial mode | the sources cannot be batched (see [Eligibility and fallback rules](#eligibility-and-fallback-rules)), the profile matrix exceeds `field_source_pca_max_matrix_entries`, or the plan would not use fewer simulations than standard grouping |
| `"temporal"` | one holding every batched mode, injected through synthesized multi-tone waveforms, plus standard groups for any sources the synthesis could not take | the sources cannot be batched (same rules as `"pca"`), the waveforms miss their accuracy or amplitude gates at every attempted duration, more than `field_source_temporal_max_sources` source objects would be needed, or the forward run's duration cannot be verified from its field-decay record |
| `"auto"` | the PCA path while its plan needs at most `field_source_reduction_max_separate_sims` simulations, otherwise the temporal path | neither path applies — a larger plan first attempts temporal synthesis and, if that is not feasible, runs the PCA plan instead, which itself reverts to standard grouping when it would not reduce the count |

Every mode is therefore a best-effort optimization: whenever a reduction is not feasible, is not accurate enough, or would not actually save simulations, the sources revert to standard port-versus-frequency grouping, so enabling a mode never costs more adjoint simulations than leaving it off.

Those counts are simulations, not total time stepping. Every adjoint simulation inherits the forward `run_time` and is ended by the solver's own shutoff, except the combined temporal one: its synthesized pulse can outlast the forward run, so it is given an explicit run time bounded by `field_source_temporal_max_run_time_ratio` times the duration the forward simulation actually ran (default `2.0`). `"temporal"` therefore trades count for length — many simulations become one that may run up to twice as long, which is a saving when the count drops by more than that factor and a wash when it does not.

Enable this experimental path by choosing a mode:

```python
td.config.adjoint.field_source_reduction_mode = "pca"  # or "temporal", "auto"
```

Every option below is set the same way, as an attribute on `td.config.adjoint`:

| Option | Default | Used by | Purpose |
| --- | --- | --- | --- |
| `field_source_reduction_mode` | `None` | — | selects the path: `None` (no reduction), `"pca"`, `"temporal"`, or `"auto"` |
| `field_source_pca_min_energy_coverage` | `0.999` | all three modes | fraction of weighted source-profile energy retained per current type by the shared spatial decomposition; `1.0` keeps the full numerical rank. Between `0` and `1` |
| `field_source_pca_max_matrix_entries` | `20000000` | all three modes | cap on dense complex entries in one profile matrix; oversized batches skip the decomposition. Positive integer |
| `field_source_reduction_max_separate_sims` | `2` | `"auto"` | largest planned simulation count that still takes the PCA path; `0` always attempts the temporal combination first. Non-negative integer |
| `field_source_temporal_pulse_scale` | `1.0` | `"temporal"`, `"auto"` | scales where the duration search *starts*, as a multiple of the measured forward duration. Positive |
| `field_source_temporal_max_run_time_ratio` | `2.0` | `"temporal"`, `"auto"` | bounds the whole combined adjoint simulation, as a multiple of the measured forward duration; `2.0` means an adjoint no longer than twice the forward run. Greater than `1.0` |
| `field_source_temporal_max_sources` | `64` | `"temporal"`, `"auto"` | most source objects allowed in the combined simulation, counting one per retained mode per support; larger plans abandon the synthesis with a warning naming this setting. Positive integer |
| `field_source_temporal_max_waveform_entries` | `20000000` | `"temporal"`, `"auto"` | cap on the dense complex values a plan allocates and retains while it is built; the count grows with time samples x frequencies, with the square of the frequency count, and with the number of synthesized waveforms. Each value is a complex128, so the default is about 320 MB — an estimate of peak usage, not an exact bound. Planning cost grows with the cube of the frequency count, faster than the budget itself. Positive integer |
| `field_source_temporal_spectrum_rtol` | `1e-3` | `"temporal"`, `"auto"` | accuracy gate on each waveform's spectrum against its complex targets; constrains the injected sources, not the gradient directly. Greater than `0`, at most `0.1` |

Note that the two `field_source_pca_*` options are not specific to `"pca"`. They govern the
spatial decomposition, which every mode shares, so they apply in `"temporal"` and `"auto"`
as well; only the `field_source_temporal_*` options and the separate-simulation budget are
mode-specific. The `"auto"` path uses all of them, since it may run either branch.

In `"temporal"` mode each retained spatial mode gets one `CustomSourceTime` waveform synthesized to hit its complex target at every adjoint frequency, zero at other monitors' frequencies, and zero complex DC — a nonzero time integral deposits static charge that blocks shutoff. The spectral match is accurate to `field_source_temporal_spectrum_rtol`, measured against the largest target in that waveform, so a much weaker frequency sharing the same waveform is held to that absolute level rather than to its own magnitude.

Everything about the combined run is measured against the duration the forward simulation *actually* ran, which shutoff often ends well before the nominal `run_time`. The adjoint decays in the same structure, so it gets that same duration as a ring-down margin after its pulse ends, making its total run time `pulse + measured`. `field_source_temporal_max_run_time_ratio` bounds that total: at the default `2.0` the pulse may be at most one measured duration long and the adjoint simulation at most twice it. Pulses start at `field_source_temporal_pulse_scale` times the measured duration and escalate only when the accuracy or amplitude gates fail, never past the bound — a plan that cannot fit falls back instead of overrunning it.

Only the combined simulation gets an explicit run time. Separate simulations -- the PCA modes, anything the synthesis could not take, and every fallback -- inject and decay like standard-grouping runs, so they inherit the forward `run_time` and the solver's own shutoff ends them once their fields decay, billed for what they used.

`"auto"` prefers the separate PCA simulations for small plans, since short independent runs parallelize well and skip synthesis risk, and reaches for the temporal combination only once the plan grows past the budget. Setting `field_source_reduction_max_separate_sims` to `0` always attempts the combined simulation first.

The coverage controls the retained weighted source-profile energy per current type. Use `1.0` to retain the full numerical rank of each compatible source matrix. Electric and magnetic current blocks are truncated independently, each in its own physical units, and the retained modes share one coefficient basis formed from the union of the two blocks' frequency subspaces. Within a support, samples carry grid-measure weights so the truncation is not biased by nonuniform meshing. No material properties are sampled, so the compression is valid in dispersive, lossy, and anisotropic backgrounds.

The coverage is enforced on the summed energy of everything decomposed together, not monitor by monitor or frequency by frequency. A monitor holding a small share of that energy can therefore be represented coarsely, or dropped, while the requested coverage is still met, and that weak monitor's own gradient may then be inaccurate. Note that the retained fraction describes the injected source profiles, not the gradient: the discarded component still contributes through the simulated field response, which can amplify it, so coverage constrains gradient error indirectly rather than bounding it. Coverage is also an energy measure, so a target of `0.999` can discard up to roughly 3% of the source amplitude. Use `1.0` when a weak monitor's gradient matters in its own right, since the full numerical rank represents every source and frequency exactly.

#### Eligibility and fallback rules

This compression is intentionally conservative:

* It only applies to `FieldData`-derived point, line, and planar `CustomCurrentSource` objects.
* Sources are batched only when they share the exact same support dimension (point, line, or plane), frequency tuple, and field-component tuple.
* Sources that split field components across monitors on one support are merged first, so the plan does not depend on whether components were recorded by one monitor or several.
* Different monitor supports may be compressed together in one batch, but each support must have a consistent spatial/component layout across its frequencies.
* Volumetric sources, duplicate frequencies on the same support, unsupported layouts, and profile matrices exceeding `field_source_pca_max_matrix_entries` fall back to standard grouping.
* The PCA result is used only when the final number of adjoint source groups is strictly smaller than the standard frequency-versus-port grouping result.
* Temporal synthesis additionally requires a readable field-decay record showing the forward run decayed below its shutoff threshold, because it sizes the synthesized pulses from the measured forward duration and its frequency-domain equivalence assumes the forward fields decayed. Without that record, or when the forward ended at its `run_time` cap, the synthesis is skipped with a warning and a fallback pipeline handles the sources. This means the forward simulation must keep a positive `shutoff`: with the criterion disabled there is no decay threshold to reach, and the warning says so rather than suggesting a longer run.

For the configuration fields and defaults, see the [configuration reference](https://docs.flexcompute.com/projects/tidy3d/en/latest/configuration/reference.html).

`max_num_adjoint_per_fwd` caps the number of adjoint solves spawned by each forward simulation. Increase it intentionally for objectives that touch many frequencies, components, or spatial ports.

For local gradients, Tidy3D can also launch eligible canonical adjoint simulations in parallel with the forward solve:

* Enable it with `config.adjoint.parallel_run = True`.
* It is only effective when `local_gradient=True`; remote gradients ignore this flag.
* The initial supported outputs are mode monitor amplitudes, diffraction monitor amplitudes, and single-point field sampling.
* Unsupported monitor outputs fall back to the standard sequential adjoint path.
* Canonical parallel adjoint bases are grouped by spatial port, so this mode can trade extra simulations and credit usage for lower wall-clock time.

For mode monitors, `config.adjoint.parallel_adjoint_mode_direction_policy` controls whether Tidy3D assumes the outgoing direction or launches both `+` and `-` directions.

**Example: A Simple Optimization**
```python
import autograd
import autograd.numpy as anp
import tidy3d as td
from tidy3d import web

# 1. Function to create the simulation from parameters
def make_simulation(width):
    # ... (define sources, monitors, etc.)
    geometry = td.Box(size=(width, 0.5, 0.22))
    structure = td.Structure(geometry=geometry, medium=td.Medium(permittivity=12.0))
    sim = td.Simulation(
        # ... (simulation parameters)
        structures=[structure],
        # ...
    )
    return sim

# 2. Objective function returning a scalar
def objective_fn(width):
    sim = make_simulation(width)
    sim_data = web.run(sim, task_name="optimization_step")
    # Objective: maximize power in the fundamental mode
    mode_amps = sim_data["monitor_name"].amps.sel(direction="+", mode_index=0)
    return anp.sum(anp.abs(mode_amps.data)**2)

# 3. Get the value and gradient function
value_and_grad_fn = autograd.value_and_grad(objective_fn)

# 4. Optimization loop (naive gradient ascent)
width = 2.0  # Initial width
learning_rate = 0.05

for i in range(20):
    value, gradient = value_and_grad_fn(width)
    width = width + learning_rate * gradient  # move uphill to maximize
    print(f"Step {i+1}: Value = {value:.4f}, Width = {width:.3f}")
```

> **Frequency-domain monitor required**: Any simulation that carries traced structures or media must include at least one frequency-domain monitor (`FieldMonitor`, `ModeMonitor`, `DiffractionMonitor`, etc.). If a traced simulation has no frequency-domain monitor, `web.run` raises an `AdjointError` instead of falling back to a non-differentiable run. Keep at least one spectral sample active on every monitor that participates in the objective.

### Common Pitfalls

* Use `autograd.numpy` for every array operation in your objective; mixing standard NumPy silently drops gradients.
* Keep monitor frequencies focused on the objective to avoid unnecessary forward data size.
* Keep an eye on the traced-structure budget (default 500). Group repeated tiles or motifs into a `GeometryGroup` before differentiating large layouts.

## Capabilities and Supported Components

Tidy3D's AD framework supports a wide range of design scenarios.

### Differentiable Parameters (Simulation Inputs)

#### Geometry

| Component       | Traceable Attributes                                       | Example Use Case                  |
|:----------------|:-----------------------------------------------------------|:----------------------------------|
| `Box`           | `.center`, `.size`                                         | Shape Optimization                |
| `Sphere`        | `.center`, `.radius`                                       | Shape Optimization                |
| `Cylinder`      | `.center`, `.radius`, `.length`, `.sidewall_angle`         | Shape Optimization                |
| `PolySlab`      | `.vertices`, `.slab_bounds`, `.sidewall_angle`, `.bulges` (arcs: vertical, undilated) | Shape Optimization & taper tuning |
| `GeometryGroup` | `.geometries`                                              | Grouping for performance          |
| `GeometryArray` | `.geometry.<attribute>`, `.offsets[index]`, `.transforms[index]` | Repeated geometry with differentiable placement |
| `Transformed`   | `.geometry.<attribute>`, `.transform`                      | Differentiable affine transform of a geometry |
| `ClipOperation` | traced parameters in underlying geometries                 | Boolean shape optimization        |
| `TriangleMesh`  | `.mesh_dataset.surface_mesh`                               | 3D Shape Optimization             |

Direct differentiation of `PolySlab.volume()` and `PolySlab.surface_area()` with
respect to `bulges`, or `vertices` when nonzero bulges are present, is unsupported.
Use `geometry.to_static()` for geometry queries that do not need derivatives.

`GeometryArray` differentiates the shared base geometry once and accumulates the
contribution from every placed instance. Its per-instance `offsets` are also
differentiable; an offset gradient is the world-space translation VJP for that
instance. Its linear `transforms` are differentiable as whole matrices at
`transforms[index]`; translation entries and the homogeneous bottom row remain
fixed by the `GeometryArray` linear-transform contract. A `Transformed` geometry
also accepts a traced `.transform` matrix.

| Transformation | Traceable route | Notes |
|:---------------|:----------------|:------|
| Translation | `GeometryArray.offsets[index]` | An array's translation is intentionally kept separate from its linear transform. |
| Scaling | `GeometryArray.transforms[index]`, `Transformed.transform` | Trace the matrix returned by `Transformed.scaling(...)`. |
| Rotation | `GeometryArray.transforms[index]`, `Transformed.transform` | Trace the matrix returned by `Transformed.rotation(...)`. |
| Reflection | `GeometryArray.transforms[index]`, `Transformed.transform` | Trace the matrix returned by `Transformed.reflection(normal)` with a differentiable, nonzero normal. |
| Shear | `GeometryArray.transforms[index]`, `Transformed.transform` | Supply an invertible homogeneous linear matrix. |

`GeometryArray.transforms` deliberately excludes a translation column: combine
one of these linear transforms with `offsets` when an instance needs both a
linear transform and a translation. `Transformed.transform` accepts the full
invertible affine matrix, including translation.

Geometry gradients require an invertible affine transform with bottom row
`[0, 0, 0, 1]`. This restriction is checked during derivative preparation;
ordinary construction and loading retain their existing invertibility validation.
In 2D simulations, the axis along which the simulation has zero size must stay
separate from the simulation plane. Rotations about that axis, in-plane reflections,
scales and shears, independent scaling perpendicular to the plane, and translations
are supported. Other axis-mixing transforms require a 3D simulation.
The wrapped geometry must support the requested adjoint parameter. Arc-containing
PolySlabs support their shape parameters through wrappers, but gradients of their
placement and transform parameters remain unsupported.

Surface sampling accounts for affine stretch and shear when choosing its resolution
and clips samples to the simulation domain. In 2D, transform scaling uses the
cross-section measure rather than the 3D surface area. Center gradients include
rigid displacement, including a sphere's cross-section moving through a fixed 2D plane.
Flat PEC boxes in 3D retain line-length weights for their edges and surface-area
weights for their faces, including under scaling perpendicular to the flat box.
Their transformed zero-thickness direction must remain perpendicular to their
transformed plane: rotations, reflections, scaling, and in-plane shear are supported,
but shear coupling that direction to the plane is not.

For example, this traces the shared `size_y` parameter and accumulates the
gradient from both copies:

```python
def make_array(size_y):
    base = td.Box(size=(1.0, size_y, 0.5))
    return td.GeometryArray(
        geometry=base,
        offsets=((0.0, -0.8, 0.0), (0.0, 0.8, 0.0)),
    )
```

An individual offset can be traced with a path such as `offsets[1][1]`; the
corresponding gradient moves only the second instance in the world-space y direction.

#### Base Materials

| Component                 | Traceable Attributes | Example Use Case                           |
|:--------------------------| :--- |:-------------------------------------------|
| `Medium`                  | `.permittivity`, `.conductivity` | Material Optimization                      |
| `CustomMedium`            | Permittivity data array | Topology Optimization                      |
| `AnisotropicMedium`       | nested `xx`, `yy`, `zz` component medium fields | Anisotropic material optimization |
| `CustomAnisotropicMedium` | nested custom `xx`, `yy`, `zz` component fields | Anisotropic topology optimization |

#### Dispersive Models

| Component | Traceable Attributes | Example Use Case |
| :--- | :--- | :--- |
| `PoleResidue` | `.eps_inf`, `.poles` | General dispersive fit |
| `CustomPoleResidue` | `.eps_inf`, `.poles` (spatial data) | Spatially varying dispersive fit |
| `Sellmeier` / `CustomSellmeier` | `coeffs[i][0]` (B) and `coeffs[i][1]` (C) | Refractive-index dispersion control |
| `Lorentz` / `CustomLorentz` | `eps_inf`, `(Δε_i, f_i, δ_i)` | Resonant material modeling |
| `Drude` / `CustomDrude` | `eps_inf`, `(f_{p,i}, δ_i)` | Free-carrier / plasmonic tuning |
| `Debye` / `CustomDebye` | `eps_inf`, `(Δε_i, τ_i)` | Relaxation media / polymers |

#### Sources

| Component | Traceable Attributes |
| :--- | :--- |
| `CustomCurrentSource` | `.center`, `.current_dataset` |
| `CustomFieldSource` | `.center`, `.field_dataset` |
| `GaussianBeam` | `.center`, `.angle_theta`, `.angle_phi`, `.pol_angle`, `.waist_radius`, `.waist_distance` |
| `AstigmaticGaussianBeam` | `.center`, `.angle_theta`, `.angle_phi`, `.pol_angle`, `.waist_sizes`, `.waist_distances` |
| `ThinLensBeam` | Tangential `.center`, `.angle_theta`, `.angle_phi`, `.pol_angle`, `.waist_distance`, `.numerical_aperture`, `.lens_offset`, and, with `fill_lens=False`, `.lens_diameter` and `.beam_diameter` |

Thin-lens source-parameter adjoints require a fixed, homogeneous, isotropic, linear, time-independent,
lossless medium with positive refractive index on the source injection plane. Thin-lens overlap-amplitude
adjoints require the same contract on the monitor plane. Unsupported overlap monitors warn during setup
and raise an error only if their amplitudes contribute to the adjoint objective.
Source traces require `use_colocated_integration=True`; overlap amplitudes require that setting plus `colocate=True` and `conjugated_dot_product=True`. Thin-lens
monitor definitions remain fixed during differentiation. A fixed thin-lens source used while optimizing
a separate structure only requires an untraced effective injection-plane medium; it may use lossy or
native-grid injection. Geometry and medium traces of structures owning either component plane are
unsupported; fully occluded structures and structures away from the plane remain traceable.

### Differentiable Results (Simulation Outputs)

| Source monitor → data object | Traceable attributes & methods | Notes |
| :--- | :--- | :--- |
| `ModeMonitor` → `ModeData` | `.amps` | Differentiate modal amplitudes and powers directly. |
| `GaussianOverlapMonitor` / `AstigmaticGaussianOverlapMonitor` → `FieldOverlapData` | `.amps` | Differentiate overlap amplitudes used by Gaussian ports. |
| `ThinLensOverlapMonitor` → `FieldOverlapData` | `.amps` | Supports real scalar objectives of amplitudes measured by a fixed monitor, subject to the plane-medium requirements above. |
| `DiffractionMonitor` → `DiffractionData` | `.amps` | Capture gradients of diffraction efficiencies / orders. |
| `FieldMonitor` / `PermittivityMonitor` → `FieldData`, `PermittivityData` | field components, permittivity components, `FieldData.flux` | Use these to build custom objectives (power, overlap, material penalties). |
| `FluxMonitor` → `FluxData` | `.flux` when `enable_adjoint=True` | Opt in only for flux monitors used by the objective; this stores hidden surface field data for all requested frequencies during autograd forward runs. Keep the frequency list minimal because these frequencies also enter the forward adjoint-monitor frequency set, so structure-adjoint field and permittivity monitors may track them too. |
| `SimulationData` helpers | `get_intensity(field_monitor_name)`, `get_poynting_vector(field_monitor_name)` | Convenience wrappers remain differentiable because they operate on traced monitor data. |

#### Requires Local Post-processing

| Data target | Status |
| :--- | :--- |
| Field projection monitors (`FieldProjectionAngleData`, `FieldProjectionCartesianData`, `FieldProjectionKSpaceData`) | Not supported for adjoint. Store the near fields and run `FieldProjector.from_near_field_monitors` locally to form far-field gradients. |

## Runtime Controls and Gradient Flow

*   **`local_gradient`**: Pass `local_gradient=True` to `web.run` (or set `config.adjoint.local_gradient`) to download the forward and adjoint field data. This is required if you rely on local-only `config.adjoint.*` overrides such as grid spacing, gradient precision, or frequency chunking, because remote/server-side gradients ignore those settings.
    When enabled, Tidy3D attaches the adjoint monitors up front (via `_with_adjoint_monitors`) so the forward run exports all fields needed for the backward pass, increasing monitor count, runtime, and download size. Ensure the directory pointed to by `config.adjoint.local_adjoint_dir` has sufficient space.
*   **Adjoint batch safety (`max_num_adjoint_per_fwd`)**: Each forward simulation can spawn at most `max_num_adjoint_per_fwd` adjoint solves (defaults to `config.adjoint.max_adjoint_per_fwd = 10`). Increase the argument if your objective touches many monitors or broadband field data; otherwise the run will raise an error before launching excessive jobs.
*   **Tracer budget (`max_traced_structures`)**: Autograd accepts up to `config.adjoint.max_traced_structures` traced geometries (default 500). Use `GeometryGroup` to consolidate repeated materials or prune unused tracers before submission.
*   **Adjoint data location**: When `local_gradient=True`, intermediate data are stored under `config.adjoint.local_adjoint_dir` (defaults to `adjoint_data/`). Make sure the directory has enough space if you are differentiating large field monitors.
*   **Parallel local adjoint (`parallel_run`)**: When `config.adjoint.parallel_run=True`, eligible canonical adjoint simulations can be submitted with the forward solve for local-gradient workflows.

For every other switch (e.g., `gradient_precision`, `solver_freq_chunk_size`, custom monitor spacing), refer to the [configuration reference](https://docs.flexcompute.com/projects/tidy3d/en/latest/configuration/reference.html) under the `autograd` section.

## The Autograd Plugin: Advanced Design Functions

Beyond the core differentiation of components, Tidy3D includes a powerful set of tools in the `tidy3d.plugins.autograd` module designed to facilitate advanced optimization tasks. This toolkit provides differentiable building blocks for common inverse design techniques like topology optimization, shape parameterization, and enforcing fabrication constraints.
All of the utilities described here live directly under `tidy3d.plugins.autograd` (see the `invdes`, `functions`, `primitives`, `optimizers`, and `utilities` submodules for the actual call signatures).

### Topology Optimization and Fabrication-Aware Design

Many of the tools are geared towards topology optimization, where the goal is to find the optimal distribution of materials in a design region.

*   **Filtering**: Functions like `make_circular_filter`, `make_conic_filter`, `make_gaussian_filter`, and `make_filter` apply a convolution to the raw design parameters. This is a standard technique to enforce a minimum length scale and create smooth, manufacturable features.
*   **Projection**: To ensure the final design consists of distinct materials (e.g., silicon or air), projection functions like `tanh_projection`, `ramp_projection`, and `smoothed_projection` are used. They smoothly binarize the continuous design parameters to values like 0 and 1.
*   **Penalties**: To further guide the optimization, you can add penalty terms to your objective function. The toolkit includes `make_curvature_penalty` to control the curvature of boundaries and `make_erosion_dilation_penalty` to enforce minimum feature sizes.
*   **Length-scale constraints** (experimental): `make_length_scale_constraint` returns the solid and void minimum length-scale constraints of Zhou et al. Pass it the result of `FilterAndProject.evaluate(params, beta, eta)`, whose `design` is the density to simulate, so the constraint measures that same pass with a conic filter at `eta = 0.5`. Switch them on in the final `beta = inf` stage, as constraints or as penalty terms.

These operations can be easily connected using the `chain` utility to create a standard data processing pipeline for your parameters.

```python
from tidy3d.plugins.autograd import (
    chain,
    make_conic_filter,
    tanh_projection,
)
from functools import partial

# Define a filter to enforce a 20 nm minimum feature size on a 5 nm grid.
conic_filter = make_conic_filter(radius=0.02, dl=0.005)

# Define a projection function to binarize the design
project = partial(tanh_projection, beta=8.0, eta=0.5)

# Chain them together to create a single processing function
process_params = chain(conic_filter, project)

# In the objective function, apply this to the raw parameters
def objective_fn(raw_params):
    processed_params = process_params(raw_params)
    # ... create CustomMedium and Simulation from processed_params ...
    # ... run simulation and compute objective ...
    return objective_value
```

### Differentiable Primitives and Utilities

The plugin also offers several general-purpose differentiable functions:

*   `interpolate_spline`: A powerful tool for parameterizing device geometries. You can define a shape using a small number of control points and use this function to generate a smooth, differentiable spline. Optimizing the control points allows for flexible shape optimization.
*   **Morphological Operations**: Differentiable versions of standard image processing functions like `grey_dilation`, `grey_erosion`, `grey_opening`, `grey_closing`, and `convolve` are available for parameter processing.
*   `least_squares`: A differentiable least-squares optimizer for fitting models to data within your objective function.
*   `smooth_max` / `smooth_min`: Differentiable approximations of `max()` and `min()`, useful for creating objectives that depend on the maximum or minimum value in a set of results.
*   `scalar_objective`: A helper for enforcing scalar objective returns compatible with `grad` and `value_and_grad`.
*   `Adam`, `adam`, `apply_updates`, and `optimize`: Lightweight optimization helpers for plugin-native optimization loops.

### Constraint-Compatible Optimizer Updates

Some useful design constraints are black-box or non-differentiable and therefore cannot be included
directly in a gradient-based objective. Examples include geometric validity checks, external
simulation criteria, fabrication rules, and design rule checking (DRC). `optimize` accepts a general
`SafeUpdate` strategy that can replace each proposed optimizer step with a constraint-compatible
one.

`BacktrackingSafeUpdate` is one such strategy. It requires the current parameters to be valid, then
checks the full proposed step and up to eight successively smaller global steps by default. It always
checks those global candidates from largest to smallest before checking the remaining parameter
updates in the configured order. Per-parameter recovery can use deterministic parameter order or a
reproducible random order; deterministic is the default. If no candidate is valid, it keeps the current
parameters and returns a rejected update:

1. The current parameters are checked first; an invalid starting design raises an error.
2. The full proposal and global backtracks are checked from largest to smallest scale. The first
   valid global candidate becomes the accepted design.
3. Unless the full proposal was valid, the configured recovery policy improves the accepted design
   (or the current design when no global candidate passed).

`BacktrackingSafeUpdate` uses `SpeculativePrefixRecovery` by default. At the start of recovery and
after a full coordinate update, it checks exponentially spaced cumulative full-update prefixes
(1, 2, 4, ...). The longest valid prefix in a batch is retained; prefix validity need not be
monotonic. `max_prefix_checks=10` limits each speculative batch to ten candidate checks.

`CoordinateRecovery` is an opt-in policy that considers each remaining parameter in order, first
at its full proposed change and then at successively smaller changes. Set `recovery=None` to retain
only the global search.

With a batched checker, each global, prefix, and per-parameter candidate set is evaluated in one
checker invocation. `SafeUpdateResult.metrics` reports `global_scale`, `retained_fraction`,
`checks`, and the counts of full, partial, and unchanged parameter updates. `global_scale` applies
one multiplier to the entire proposal; `retained_fraction` is the norm of the final accepted update
divided by the norm of the proposal.

The search can be configured with `max_backtracks` (eight by default) and `shrink_factor` (0.5 by
default). `candidate_order` controls the recovery order (`"deterministic"` or `"random"`); use
`random_seed` to reproduce a random order, or set it to `None` for a different order on each run.

```python
from tidy3d.plugins.autograd import BacktrackingSafeUpdate, adam, optimize

def is_valid(params):
    # Any user-defined, potentially non-differentiable constraint.
    return bool(check_design(params))

safe_update = BacktrackingSafeUpdate(
    is_valid,
    max_backtracks=8,
    candidate_order="deterministic",  # Per-parameter order; or "random".
    random_seed=0,
)
params, state, history = optimize(
    objective_fn,
    params0,
    adam(learning_rate=0.01),
    num_steps=100,
    safe_update=safe_update,
)
```

A `ConstraintChecker` controls how candidates are evaluated. Bare functions are treated as scalar
checks. Wrap a batch function with `BatchedConstraintChecker` to evaluate each candidate set in one
invocation:

```python
from tidy3d.plugins.autograd import BatchedConstraintChecker, SpeculativePrefixRecovery

batch_checker = BatchedConstraintChecker(check_designs)
safe_update = BacktrackingSafeUpdate(
    batch_checker,
    recovery=SpeculativePrefixRecovery(max_prefix_checks=10),
)
```

KLayout DRC is one example of a batched external constraint. `BatchedDRCChecker` implements the
same `ConstraintChecker` interface and checks the line-search candidates in one KLayout invocation:

```python
from tidy3d.plugins.autograd import BacktrackingSafeUpdate
from tidy3d.plugins.klayout import BatchedDRCChecker

drc_checker = BatchedDRCChecker(
    export_design,  # Writes one parameterized design to the supplied GDS path.
    "foundry_rules.drc",
)
safe_update = BacktrackingSafeUpdate(drc_checker)
```

For DRC rules that cannot safely check spatially separated designs together, use a scalar checker
that runs KLayout separately for each candidate. See the
[KLayout DRC documentation](../klayout/drc/README.md#faster-drc-checks-for-multiple-designs) for the
complete export workflow and batching limitations.

## Best Practices and Limitations

To ensure robust and efficient optimizations, please consider the following guidelines. For more details, refer to the official [autograd tutorial](https://github.com/HIPS/autograd/blob/master/docs/tutorial.md).

### Do's

*   **Use `autograd.numpy`**: Always import `autograd.numpy as anp` and use it for all numerical operations within your objective function.
*   **Return a scalar numeric objective**: For a selected single-value `DataArray`, use `.item()`; for a single-element array, returning `objective_value.data` is also acceptable.
    ```python
    objective_value = mode_power.sel(mode_index=0, f=freq0)
    return objective_value.item()  # alternatively, for single-element arrays: objective_value.data
    ```
*   **Extract data before complex post-processing**: For more complex objective functions, extract the `.data` attribute from the `DataArray` before performing any `autograd.numpy` operations.
*   **Use `GeometryGroup`**: To optimize more than 500 structures, group them into a single `GeometryGroup` if they share the same medium.
*   **Set `background_medium` when needed**: When optimizing a shape embedded in a material that differs from the simulation background, set `Structure.background_medium` to describe the material outside the traced structure.
*   **Manage Monitor Frequencies**: During optimization, monitor frequencies that do not enter the objective still increase forward data size. Keep monitor frequency lists focused on what you need.

### Don'ts

*   **Don't Use In-place Operations**: Avoid in-place assignment (`x[i] = val`) or operators (`x += 1`) on arrays tracked by `autograd`.
*   **Don't expect default `FluxMonitor` tracing**: `FluxMonitor.enable_adjoint` defaults to `False` to avoid hidden field storage for observational monitors. Set `enable_adjoint=True` on any `FluxMonitor` whose `.flux` enters the objective, and keep its frequency list minimal. Each requested frequency stores hidden forward surface-field data for the flux helper and also enters the forward adjoint-monitor frequency set, so structure-adjoint field and permittivity monitors may track it too.
*   **Don't Differentiate Server-Side Projections**: Far-field gradients must be computed locally using `FieldProjector` on downloaded `FieldMonitor` data.

### Current Limitations

*   **Traced Structures Limit**: A maximum of 500 structures containing tracers can be added to a `Simulation`. Use `GeometryGroup` to bypass this.
*   **Adjoint solve budget**: Objectives that use many field-monitor frequencies, components, or spatial ports can require multiple adjoint simulations.
*   **Forward data size**: The forward simulation records fields and permittivities within the bounding box of any traced object at each unique frequency in the simulation. This can increase data usage when monitors include frequencies that are not relevant to the objective.

## Migrating from the `adjoint` Plugin

Updating your code from the old `adjoint` plugin is straightforward:

1.  **Replace `Jax` Components**: Replace `tidy3d.plugins.adjoint` (`tda`) imports with standard `tidy3d` (`td`) imports. For example, `tda.JaxStructure` becomes `td.Structure`, and `tda.JaxMedium` becomes `td.Medium`.
2.  **Use Standard `td.Simulation`**: The `JaxSimulation` class is no longer needed. You can now use a standard `td.Simulation`. Tidy3D automatically detects which components are being traced for differentiation.
3.  **Use Standard `web.run`**: Use the standard `web.run` function. No special wrappers are required.

If you have feature requests or questions, please feel free to file an issue or start a discussion on the [Tidy3D GitHub repository](https://github.com/flexcompute/tidy3d).

Happy autogradding!
