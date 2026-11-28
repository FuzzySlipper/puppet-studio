# Provenance and Third-Party Notices

`puppet-studio` is a standalone 2D/2.5D character rigging, auditing, baking, and
human+agent hybrid review studio licensed under **MIT OR Apache-2.0** (see
`LICENSE-MIT` and `LICENSE-APACHE`).

## Upstream Provenance

### 1. Catchlight (`hyperlogue/catchlight`)
- **Repository:** https://github.com/hyperlogue/catchlight
- **Upstream Commit:** `87028011dff5b60ce543e48bb93df3e1bed01cb3` (v0.4.0)
- **License:** Dual-licensed under MIT OR Apache-2.0
- **What is derived from Catchlight:**
  The `crates/catchlight*` workspace crates (`catchlight-core`, `catchlight-wgpu`,
  `catchlight-cli`, `catchlight-editor-*`, `catchlight-extension-*`, etc.) provide
  the canonical `.clm` model format, `MeshGroup`/`Weld`/`Spine`/`Addon` deformer
  kernel, animation clip playback, and wgpu renderer. See `THIRD-PARTY-NOTICES.md`
  for Catchlight's own upstream dependency attributions.

### 2. rig-c (`rig-c/core`)
- **Repository:** https://github.com/rig-c/core
- **Version Referenced:** `@rig-c/core` v3.4.1
- **License:** MIT License (Copyright (c) firejune)
- **What concepts/patterns are adapted from rig-c:**
  - Single-shot declarative JSON rig/motion compilation gated by structural
    assertions before emitting artifacts
  - Mesh triangle-fold detection (rest vs posed signed-area orientation flip)
  - Viewport-clip bounds detection (`pinned.outside`)
  - Native transparent RGBA sprite-sheet baking with TexturePacker JSON-Hash
    tables, world `(0, 0)` pivot `anchor`, and 2 px clamped-edge gutter extrusion
  - Static headless `inspect` diagnostic overlays (bones/pivots/mesh edges)

All new `puppet-studio` code (`crates/puppet-studio-cli`, `studio/`, `bin/`,
`tests/`) is original work written for this repository and released under the
same **MIT OR Apache-2.0** dual license.
