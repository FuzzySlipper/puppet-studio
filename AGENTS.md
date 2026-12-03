# Puppet Studio

Puppet Studio is a character asset pipeline and review workbench shared across
**VDTM** (Bone-Local View-Dependent Texture Mapping) and **3DGS Splat**
characters.

## Architecture and boundaries

Puppet Studio keeps a strict 3-layer split so orchestration never sprawls:

1. **`puppet` CLI & Studio server (Go — `cmd/puppet/`, `internal/{pipeline,runner,server}`):**
   - Sole authority over the unified per-character `pipeline.json` manifest
     (`concept → reference → orbit-guide → orbit-bank → proxy-mesh → rig`
     branching into `vdtm-pack → vdtm-export` and/or
     `splat-prep → splat-bake → splat-export`).
   - Owns input hashing & staleness tracking, promoted stage registration,
     explicit CLI argument passing, run logging (`runs/*.log`), and the
     Studio HTTP/JSON API serving `studio/web/` (Pipeline Lineage, VDTM 3D
     Orbit, Splats Pipeline).
   - The Splats page (`studio/web/splats.js`, `internal/server/splat_routes.go`)
     runs the bound splat route exactly as `puppet splat` does, through
     `internal/splat` (catalog, `InspectStatus`, `PlanRun`/`PlanTool`), on the
     dagger-characters folders the rusty-dagger CMS opens it on. The Python
     `puppet_studio splat` fast route (adopt/prep/bake/export) is legacy: shown
     read-only, its bake never on the GPU lab.
   - Build with `go build -o bin/puppet ./cmd/puppet`. `bin/puppet-studio`
     dispatches structured commands (`serve`, `adopt`, `list`, `status`,
     `stages`, `run`) directly to `bin/puppet`.

2. **Native GPU & binary container core (Rust — `crates/rvdtm`, `crates/puppet-studio-cli`):**
   - Owns the portable binary `.rvdtm` container format (variable bone count
     up to 32), real-time WGSL/`wgpu` VDTM renderer, and `puppet-studio-core`
     (`vdtm-inspect`, `vdtm-render`, `vdtm-bake`, `vdtm-bench`, `vdtm-batch`).
   - Legacy Catchlight crates/web scaffolding have been removed from this repo.

3. **Stateless compute workers (`studio/puppet_studio/`):**
   - Python/Blender/PyTorch/SciPy kernels invoked by `puppet run` with explicit
     arguments and input/output paths.
   - Ad-hoc exploration belongs in `experiments/`; once a step is figured out,
     promote it as a typed stage in `internal/runner/runner.go` with explicit
     inputs, outputs, and metrics so it appears in `puppet stages` and the
     Studio Pipeline Lineage page.

## Verification

Run the checks covering your change:

```bash
go test ./...
go build -o bin/puppet ./cmd/puppet
cargo test --workspace
PYTHONPATH=studio python3 -m unittest tests/test_orbit_cloth.py tests/test_orbit_vdtm_report.py tests/test_orbit_vdtm_rig.py tests/test_splat_pipeline.py
```

## Commits

- Stay on the current branch unless asked otherwise. Commit completed,
  validated work before ending, unless the user requests uncommitted changes.
- Before staging, run `git diff --cached --name-only`. If it contains work you
  did not stage, leave it alone and recheck; never commit another committer's
  index.
- Stage and commit only your changes. Never amend or force-push.
- Subject: `<scope>: <imperative summary>`, lowercase, no trailing period,
  fewer than 72 characters.
