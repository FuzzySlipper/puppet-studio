# Parametric Humanoid Proxy — Reference Bundle

Canonical reference meshes, skeleton, camera calibration, and Pass-1 orbit cutouts for standalone parametric humanoid proxy R&D.

See [`../../parametric-proxy-spec.md`](../../parametric-proxy-spec.md) for the complete requirements, JSON integration schemas, and acceptance scorecard.

## Contents

- `adventurer_base_aligned.glb` — Cloth adventurer reference mesh in canonical `mannequin.json` world space (`16,001` verts, `31,998` tris, `0` inverted faces, `0.94` multi-view IoU).
- `armor_plate_m_aligned.glb` — Heavy plate armor reference mesh in canonical world space (`16,002` verts, `32,000` tris, `0` inverted faces).
- `mannequin.json` — Canonical 16-joint humanoid skeleton (`height_m: 1.72`, A-pose, relaxed palm-inward hands).
- `cameras_8view.json` — 8 calibrated orthographic turntable cameras (`0°..315°`, `pitch_deg: 25°`).
- `cutouts_pass1/adventurer_base/` — 8 calibrated `512×512` RGBA Pass-1 cutouts (untainted by Hunyuan3D).
- `cutouts_pass1/armor_plate_m/` — 8 calibrated `512×512` RGBA Pass-1 cutouts for plate armor.
