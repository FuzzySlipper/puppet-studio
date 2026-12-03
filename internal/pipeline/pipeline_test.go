package pipeline

import (
	"os"
	"path/filepath"
	"testing"
)

func TestAdoptVDTMAndStalenessDetection(t *testing.T) {
	dir := t.TempDir()
	// Seed a synthetic VDTM character directory with generation, orbit, proxy, cloth, and rvdtm.
	mustWrite := func(rel, content string) {
		t.Helper()
		full := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	mustWrite("generation.json", `{"name":"Test Wizard","prompt":"robed wizard holding staff","seed":42,"style":{"id":"retro-dark-fantasy","unet":"krea2.safetensors"},"template":{"id":"humanoid-armsclear"}}`)
	mustWrite("source.png", "fake-png-source")
	mustWrite("orbit/guide/guide.json", `{"rig":"humanoid","frames":73,"pitch_deg":25}`)
	mustWrite("orbit/bank/manifest.json", `{"frames":[{"frame":0},{"frame":1}]}`)
	mustWrite("orbit/vdtm/proxy.json", `{"voxel_div":160,"thicken":1,"rig":"humanoid","mesh_seconds":12.5}`)
	mustWrite("orbit/vdtm/aligned_mesh.json", `{"mean_iou":0.79}`)
	mustWrite("orbit/refine.json", `{"pass":2,"fit_before":0.71,"fit_after":0.79}`)
	mustWrite("orbit/vdtm/proxy.glb", "glb-bytes-v1")
	mustWrite("orbit/vdtm/cloth.json", `{"pieces":["robe_skirt","cape"]}`)
	mustWrite("build/vdtm.rvdtm", "rvdtm-bytes")

	m, err := Adopt(dir)
	if err != nil {
		t.Fatalf("Adopt failed: %v", err)
	}
	if m.Kind != "vdtm-character" {
		t.Fatalf("expected vdtm-character, got %s", m.Kind)
	}
	if m.Concept.Prompt != "robed wizard holding staff" {
		t.Fatalf("unexpected prompt: %q", m.Concept.Prompt)
	}
	if len(m.Concept.Cloth) != 2 || m.Concept.Cloth[0] != "robe_skirt" {
		t.Fatalf("unexpected cloth: %v", m.Concept.Cloth)
	}
	if m.Stages["proxy-mesh"].Gate != "pass" {
		t.Fatalf("expected proxy-mesh gate pass, got %q", m.Stages["proxy-mesh"].Gate)
	}
	if before, _ := m.Stages["proxy-mesh"].Metrics["fit_before_refine"].(float64); before != 0.71 || m.Stages["proxy-mesh"].Metrics["refined"] != true {
		t.Fatalf("expected proxy-mesh to record the second pass, got %v", m.Stages["proxy-mesh"].Metrics)
	}
	if th, _ := m.Stages["proxy-mesh"].Metrics["thicken"].(float64); th != 1 {
		t.Fatalf("expected proxy-mesh thicken metric 1, got %v", m.Stages["proxy-mesh"].Metrics["thicken"])
	}
	if m.Stages["vdtm-pack"].Status != StatusDone {
		t.Fatalf("expected vdtm-pack done, got %s", m.Stages["vdtm-pack"].Status)
	}
	if err := Save(dir, m); err != nil {
		t.Fatalf("Save failed: %v", err)
	}

	// Modify proxy.glb so proxy-mesh hash changes -> downstream rig & vdtm-pack become stale!
	loaded, err := Load(dir)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	mustWrite("orbit/vdtm/proxy.glb", "glb-bytes-v2-modified-remesh")
	// Force fresh output hash recomputation on proxy-mesh
	for i := range loaded.Stages["proxy-mesh"].Outputs {
		loaded.Stages["proxy-mesh"].Outputs[i].SHA256 = ""
	}
	RefreshStaleness(dir, loaded)
	if !loaded.Stages["rig"].Stale {
		t.Fatalf("expected rig to be marked stale after proxy.glb changed")
	}
	if !loaded.Stages["vdtm-pack"].Stale {
		t.Fatalf("expected vdtm-pack to be marked stale transitively")
	}
}

func TestAdoptSplatAndHybridDownstream(t *testing.T) {
	dir := t.TempDir()
	splatJSON := `{
		"schema_version": 1,
		"kind": "splat-character",
		"id": "knight_splat",
		"recipe": {"gpu_host": "gpu-lab", "bake_mode": "fast"},
		"stages": {
			"source": {"status": "done", "artifacts": {"source_mesh": "mesh.glb"}},
			"rig": {"status": "done", "metrics": {"vertices": 8000, "gate_passed": true}, "artifacts": {"rig_gate": "rig_gate.png"}},
			"prep": {"status": "done", "metrics": {"alignment_iou": 0.81}},
			"bake": {"status": "pending"},
			"export": {"status": "pending"}
		}
	}`
	_ = os.WriteFile(filepath.Join(dir, "splat_pipeline.json"), []byte(splatJSON), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "mesh.glb"), []byte("glb"), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "rig_gate.png"), []byte("png"), 0o644)

	m, err := Adopt(dir)
	if err != nil {
		t.Fatalf("Adopt splat failed: %v", err)
	}
	if m.Kind != "splat-character" {
		t.Fatalf("expected splat-character, got %s", m.Kind)
	}
	if m.Stages["splat-prep"].Status != StatusDone {
		t.Fatalf("expected splat-prep done, got %s", m.Stages["splat-prep"].Status)
	}
	ds := DownstreamStages("rig", m.Tracks)
	want := []string{"rig", "splat-prep", "splat-bake", "splat-export"}
	if len(ds) != len(want) {
		t.Fatalf("downstream mismatch: got %v want %v", ds, want)
	}
}

func TestAdoptMannequinStageAndOrbitGuideStaleness(t *testing.T) {
	dir := t.TempDir()
	mustWrite := func(rel, content string) {
		t.Helper()
		full := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	mustWrite("generation.json", `{"name":"Antlered Sprite","prompt":"forest sprite"}`)
	mustWrite("source.png", "fake-png")
	mustWrite("orbit/guide/mannequin.json", `{"spec":"puppet-mannequin/1","archetype":"humanoid","source":"preset:humanoid-neutral","hands":"open","framing":{"pitch_deg":25,"fill_frac":0.87},"primitives":[{"id":"antler_r","kind":"capsule"}]}`)
	mustWrite("orbit/guide/mannequin_gate.json", `{"gate":"pass","clipped_pixels":0,"pitch_deg":25,"extra_primitives":1}`)
	mustWrite("orbit/guide/mannequin_check.png", "fake-check-png")
	mustWrite("orbit/guide/guide.json", `{"frames":73,"pitch_deg":25}`)
	mustWrite("orbit/guide/ref_front.png", "fake-ref-front-written-by-orbit-guide")
	mustWrite("orbit/guide/guide_check.png", "fake-guide-check")

	m, err := Adopt(dir)
	if err != nil {
		t.Fatalf("Adopt failed: %v", err)
	}
	manSt := m.Stages["mannequin"]
	if manSt == nil || manSt.Status != StatusDone || manSt.Gate != "pass" {
		t.Fatalf("expected mannequin done/pass, got %+v", manSt)
	}
	if manSt.Stale {
		t.Fatalf("expected mannequin NOT stale when orbit-guide writes ref_front.png, got stale_why=%q", manSt.StaleWhy)
	}
	if err := Save(dir, m); err != nil {
		t.Fatal(err)
	}

	// Mutating mannequin.json should invalidate orbit-guide via upstream hash change!
	loaded, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	mustWrite("orbit/guide/mannequin.json", `{"spec":"puppet-mannequin/1","archetype":"winged_biped","source":"preset:winged-biped","hands":"open","framing":{"pitch_deg":30,"fill_frac":0.85},"primitives":[]}`)
	for i := range loaded.Stages["mannequin"].Outputs {
		loaded.Stages["mannequin"].Outputs[i].SHA256 = ""
	}
	RefreshStaleness(dir, loaded)
	if !loaded.Stages["orbit-guide"].Stale {
		t.Fatalf("expected orbit-guide to be marked stale when mannequin.json changes")
	}
}
