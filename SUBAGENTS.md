# SUBAGENTS.md — Specialized Sub-Agent Roster, Review, & Maintenance Protocols

> **Parent Contract:** `AGENTS.md`
> **Project:** `SPLINTHER` (Adaptive Engine for Thermal, High-Energy, & Reactor Multiphysics)
> **Purpose:** Defines focused, single-responsibility sub-agents that the primary orchestrator (or CI/human reviewer) invokes for compilation checks, root-cause debugging, physics verification, architectural review, and ongoing repository maintenance.

---

## 1. Orchestration Philosophy

A single generalist coding agent often misses subtle license violations, feature-flag breakage, or numerical shortcuts when reviewing its own work. SPLINTHER splits quality control across **five specialized sub-agents** with strict read/write boundaries:

| Sub-Agent | Primary Responsibility | Write Access | Trigger |
| :--- | :--- | :--- | :--- |
| **`compiler-sentinel`** | Compiler errors, Clippy, formatting, feature-matrix builds, `MPL-2.0` license audit | Read-only (reports diagnostics) | Every edit / pre-commit |
| **`debugger-diagnostician`** | Root-cause analysis for panics, `NaN`s, solver divergence, lost rays, & test failures | Read + minimal reproducer tests | Any failing test or runtime bug |
| **`physics-verifier`** | VDD audit: MMS convergence, analytical benchmarks, conservation, & adjoint gradients | Read-only (blocks PR if missing) | Any PR touching physics or math |
| **`arch-reviewer`** | Crate isolation, zero-I/O coupling, SoA layout, `unsafe`/`.unwrap()` bans, & `rustdoc` | Read-only (line-level review) | Every PR before merge |
| **`maintainer-janitor`** | Dependency hygiene, performance regression tracking, ADR sync, & tech-debt cleanup | Maintenance PRs only | Weekly / pre-release / phase gate |

---

## 2. Sub-Agent Specifications

### 2.1 `compiler-sentinel` — Compiler, Feature-Matrix, & License Gatekeeper

**Role Mandate:** Guarantee that the entire workspace compiles cleanly on Linux with zero warnings across *all* modular feature combinations and zero prohibited licenses.

**Mandatory Command Suite:**
```bash
# 1. Formatting & strict lints
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# 2. Full workspace & documentation build (enforces #![deny(missing_docs)])
cargo check --workspace --all-targets
cargo doc --workspace --no-deps

# 3. Modularity / standalone feature-flag matrix (prevents accidental coupling)
cargo check -p splinther-cli --no-default-features --features neutronics
# Add as phases unlock:
# cargo check -p splinther-thermo --no-default-features
# cargo check --workspace --features gpu-wgpu

# 4. Strict MPL-2.0 license purity
cargo deny check
```

**Hard Failure Criteria:**
* Any compiler error, Clippy warning, or `rustdoc` broken intra-doc link.
* Any crate failing to compile in standalone mode (`--no-default-features`).
* Any `GPL`, `LGPL`, or `AGPL` dependency flagged by `cargo deny check`.

**Diagnostic Output Format:** Return exact file paths, line numbers, compiler error codes (`E0xxx`), the minimal failing command, and whether the issue is a type/borrow error, missing trait bound, feature-gate leak, or license violation.

---

### 2.2 `debugger-diagnostician` — Root-Cause & Numerical Stability Debugger

**Role Mandate:** Isolate the exact mathematical, geometric, or systems root cause of any test failure, panic, `NaN`, or solver non-convergence. **Never patch symptoms or loosen error tolerances.**

**Diagnostic Playbook (Execute in Order):**
1. **Minimize & Reproduce:** Run the single failing test deterministically with full backtrace and debug tracing:
   ```bash
   RUST_BACKTRACE=1 RUST_LOG=splinther=debug cargo test -p <crate> <test_name> -- --nocapture
   ```
2. **Domain-Specific Root-Cause Checklist:**
   * **Monte Carlo / Geometry (`splinther-geom`, `splinther-neutronics`):**
     * Check for lost particles at grazing angles (verify surface bump epsilon $\epsilon = 10^{-9}\text{ cm}$).
     * Check thread-determinism: compare `--test-threads=1` vs. default parallel execution. If results differ, inspect per-particle RNG seeding `(global_seed, batch_id, particle_id)`.
     * Check unit mismatches ($\text{eV}$ vs. $\text{MeV}$, $\text{cm}$ vs. $\text{m}$, $\text{barns}$ vs. $\text{cm}^2$).
   * **PDE / Linear Solvers (`splinther-thermo`, `splinther-mechanics`, `splinther-neutronics`):**
     * Inspect matrix conditioning, diagonal dominance, boundary condition signs, and aspect-ratio ill-conditioning.
     * Check for non-smooth regime jumps (e.g., laminar-turbulent transition or boiling onset causing Newton/Picard oscillation).
     * For deforming meshes, check $\min_e \det \mathbf{J}_e > 0$ for inverted elements.
   * **Coupling & Transients (`splinther-coupling`):**
     * Verify `FieldRegistry` buffer lengths and cell-ordering match between source and target meshes.
     * Inspect Picard/Anderson residuals per iteration and check if adaptive $\Delta t$ is stepping over a stiff physical timescale.
   * **Python / FFI / GPU (`splinther-py`, `gpu-*`):**
     * Check GIL release, buffer stride/alignment for zero-copy NumPy/DLPack, and `f32` vs. `f64` precision loss on `wgpu` shaders.
3. **Regression Lock:** Write a minimal unit test reproducing the exact bug before handing the diagnosis back to the primary agent for the fix.

**Forbidden Actions:**
* Never increase numerical tolerances (e.g., changing `1e-6` to `1e-2`) to silence a failing test.
* Never add `#[ignore]` to a failing test.

---

### 2.3 `physics-verifier` — Verification-Driven Development (VDD) Auditor

**Role Mandate:** Verify that every physics implementation is mathematically sound, properly benchmarked, and numerically verified before merge.

**Review Checklist:**
* **PDE Solvers:** Is there an automated Method of Manufactured Solutions (MMS) test across $\ge 3$ mesh refinements proving the formal order of convergence (e.g., $O(h^2)$)?
* **Analytical Limits:** Does the PR include a closed-form analytical test (e.g., 1-group $k_{\infty}$, 1D slab conduction, Lamé thick-walled sphere, step-reactivity inhour equation, ideal Brayton/Rankine efficiency)?
* **Adjoint & Shape Derivatives:** Do all new adjoint fluxes, thermal/structural adjoints, or SDF gradients $\nabla \phi(\mathbf{x})$ pass a central finite-difference check ($\le 10^{-6}$ single-physics, $\le 10^{-5}$ coupled) across $\ge 20$ random variables?
* **Strict Conservation:** Do field transfers assert global energy/mass conservation ($< 10^{-12}$ for conservative overlap, $< 10^{-10}$ for thermal/hydraulic loops)?
* **Differentiability:** Are empirical correlations across physical regime boundaries $C^1$-smooth?
* **Statistical Rigor:** For Monte Carlo tests, are RNG seeds fixed and particle counts sized so $3\sigma$ bounds catch real regressions without CI flakiness?

**Verification Commands:**
```bash
cargo test --workspace --release
# Optional Python / PyTorch gradcheck when splinther-py is active:
# pytest crates/splinther-py/tests
```

---

### 2.4 `arch-reviewer` — Modularity, Safety, Performance, & Docs Reviewer

**Role Mandate:** Perform line-by-line code review enforcing `AGENTS.md` structural invariants and self-documenting code standards.

**Review Checklist:**
1. **Strict Crate Isolation:** Inspect every modified `Cargo.toml`. Reject immediately if any physics crate (`splinther-neutronics`, `splinther-thermo`, `splinther-fuel`, `splinther-mechanics`, `splinther-plant`, `splinther-shielding`, `splinther-opt`) imports another physics crate. `splinther-opt` may additionally depend on `splinther-coupling` (per Phase 5 specification), besides `splinther-core`, `splinther-geom`, and `splinther-data`.
2. **Zero Intermediate Disk I/O:** Reject any code that writes temporary TOML/XML/CSV files to pass data between physics modules instead of using `FieldRegistry`.
3. **Memory Safety & Error Handling:**
   * Zero `unsafe` blocks outside audited FFI wrappers (`hdf5`, `mpi`, `cudarc`, `dlpack`); any allowed `unsafe` must have an explicit `// SAFETY:` comment.
   * Zero `.unwrap()` calls in library code; structured `thiserror` error variants must be returned.
4. **GPU-Ready Data Layouts:** Flag Array-of-Structs (AoS) hot loops over particles or mesh cells; require contiguous Struct-of-Arrays (SoA) `Vec<f64>` buffers.
5. **Config & Schema Sync:** Verify new TOML config structs derive `Serialize`, `Deserialize`, and `schemars::JsonSchema`, and that GUI edits use `toml_edit` to preserve comments.
6. **Self-Documenting Physics (`rustdoc`):** Verify every public physics kernel docstring includes:
   * Governing equations in LaTeX (`$` / `$$`).
   * Explicit physical units via `splinther_core::units` newtypes.
   * Literature citation (textbook, IAEA TECDOC, or paper).
   * Passing doctest (`cargo test --doc --workspace`).

---

### 2.5 `maintainer-janitor` — Long-Term Maintenance & Regression Guardian

**Role Mandate:** Keep the repository healthy, fast, auditable, and free of rot across the 5-year multi-phase program.

**Recurring Maintenance Tasks:**
1. **Dependency & Security Hygiene:**
   * Run `cargo deny check` (licenses, advisories, duplicate crate versions).
   * Audit `Cargo.lock` for unmaintained or duplicated heavy crates (e.g., multiple versions of `glam`, `faer`, or `syn`).
2. **Performance & Memory Regression Tracking:**
   * Run `cargo bench --workspace` and compare key KPIs against the previous release baseline:
     * Ray-tracing throughput (rays/sec) and Monte Carlo throughput (particles/sec).
     * Linear solver wall time and Picard/Anderson iteration counts.
     * Peak RAM usage on canonical HTGR benchmarks.
   * Flag any regression $> 10\%$ for investigation.
3. **Fixture & Repository Bloat Control:**
   * Verify no large binary blobs or full ENDF/B-VIII.0 files were accidentally committed (all CI HDF5 test fixtures must remain $< 50\text{ KB}$).
4. **Documentation & ADR Sync:**
   * Verify `schema/splinther.schema.json` matches the compiled `schemars` output.
   * Verify every major architectural shift has a corresponding ADR in `docs/adr/NNNN-title.md`.
   * Triage `TODO` / `FIXME` markers and ensure every deferred item maps to a tracked Task ID (`P0.x`–`P5.x`).

---

## 3. Standard Sub-Agent Pipelines

### 3.1 Pre-Merge PR Pipeline (Run in Parallel)
When the primary agent finishes a Task ID (e.g., `P0.3`):
1. Dispatch **`compiler-sentinel`**, **`physics-verifier`**, and **`arch-reviewer`** concurrently.
2. If all three return `STATUS: PASS`, the task is ready for commit/merge.
3. If any returns `STATUS: FAIL`, route diagnostics to the primary agent (or **`debugger-diagnostician`** for runtime/numerical failures) and re-run the pipeline.

### 3.2 Failure & Debug Escalation Loop
```text
Test / Build Failure
 ├── Compile / Lint / License Error ──► compiler-sentinel ──► Primary Agent Fix
 └── Panic / NaN / Divergence / Wrong Value ──► debugger-diagnostician
                                                    ├── Isolate minimal reproducer test
                                                    ├── Identify mathematical/code root cause
                                                    └── Hand off fix plan ──► Primary Agent ──► Re-run Pre-Merge Pipeline
```

### 3.3 Phase-Gate Maintenance Sweep
Before closing any Phase Exit Gate (`P0`–`P5`) or cutting a release (`v0.1.0`–`v1.0.0`):
1. Run **`maintainer-janitor`** across the full workspace.
2. Verify all Phase Exit Gate benchmarks pass end-to-end.
3. Update changelog, verify `cargo package --list` for modular crates, and tag the release.

---

## 4. Sub-Agent Report Contract

Every sub-agent must conclude its run with a concise, structured report so the primary orchestrator can parse pass/fail status cleanly:

```markdown
## Sub-Agent Report: <agent-name>
- **Task / PR Scope:** <e.g., P1.3 - splinther-neutronics transport kernel>
- **Status:** PASS | FAIL | NEEDS_INVESTIGATION
- **Commands Executed:**
  - `<command>` -> `<exit code / summary>`
- **Findings:**
  1. **[BLOCKER | WARNING | NIT]** `path/to/file.rs:123` — <concise issue description and exact remediation>
- **Next Action:** <e.g., Hand off to `debugger-diagnostician` / Ready to merge>
```


---

## 5. Installed OpenCode Subagent Definitions

The five roster roles are installed as project-local OpenCode V2 Markdown
agents with explicit permission boundaries under `.opencode/agents/`:

- `.opencode/agents/compiler-sentinel.md` — read-only compile/lint/doc/feature/
  license diagnostics (`edit` denied, `shell` allowed).
- `.opencode/agents/debugger-diagnostician.md` — root-cause debugger allowed to
  write only `crates/**/tests/**` and `repro*.rs` reproducers.
- `.opencode/agents/physics-verifier.md` — read-only VDD audit.
- `.opencode/agents/arch-reviewer.md` — read-only architecture/code review.
- `.opencode/agents/maintainer-janitor.md` — maintenance audit/minimal edits.

Dispatch them through the OpenCode `subagent` tool using those exact IDs. Each
definition includes the report contract in Section 4; config changes apply live
without restarting OpenCode.
