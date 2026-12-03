package splat

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestCatalogSeparatesNormalFromFixAndChecks(t *testing.T) {
	normal := FilterByKind(KindNormal)
	optional := FilterByKind(KindOptional)
	checks := FilterByKind(KindCheck)
	fixes := FilterByKind(KindFix)

	if len(normal) < 12 {
		t.Fatalf("expected >=12 normal pipeline steps, got %d", len(normal))
	}
	if len(optional) < 4 {
		t.Fatalf("expected >=4 optional refinements, got %d", len(optional))
	}
	if len(checks) < 4 {
		t.Fatalf("expected >=4 diagnostic checks, got %d", len(checks))
	}
	if len(fixes) < 12 {
		t.Fatalf("expected >=12 fix/special-handling tools, got %d", len(fixes))
	}

	// Ensure a fix tool cannot accidentally be invoked via PlanRun (normal pipeline)
	dir := t.TempDir()
	if _, err := PlanRun(t.TempDir(), dir, "rigid-weapon", RunOptions{}); err == nil {
		t.Fatalf("expected PlanRun to reject fix tool 'rigid-weapon'")
	}
}

func TestInspectStatusAndStudioMannequinGuidePlan(t *testing.T) {
	dir := t.TempDir()
	charDir := filepath.Join(dir, "npc-999")
	mustWrite := func(rel, body string) {
		t.Helper()
		full := filepath.Join(charDir, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	mustWrite("00-brief/npc.json", `{"name":"Test Guard","walker":true,"size":1920,"backdrop":"255,0,255"}`)
	mustWrite("01-concept/approved/front.png", "png")
	mustWrite("01-concept/wip/keys-1920/front.png", "png")
	mustWrite("02-guide/wip/clay/front.png", "png")
	mustWrite("02-guide/wip/mesh-clay/model.glb", "glb")
	mustWrite("02-guide/scaffold/scaffold.glb", "glb")

	rep, err := InspectStatus(charDir)
	if err != nil {
		t.Fatalf("InspectStatus failed: %v", err)
	}
	if rep.RunID != "999" || rep.Class != "walker" {
		t.Fatalf("unexpected runID/class: %+v", rep)
	}
	if rep.NextNormalStep != "mannequin" {
		t.Fatalf("expected next normal step to be 'mannequin', got %q", rep.NextNormalStep)
	}

	// PlanRun for `guide` should default to Studio mannequin render-guide with --dagger-guide & backdrop
	psRoot := t.TempDir()
	plan, err := PlanRun(psRoot, charDir, "guide", RunOptions{Python: "python3"})
	if err != nil {
		t.Fatalf("PlanRun guide failed: %v", err)
	}
	joined := strings.Join(plan.Command, " ")
	if !plan.UsingStudioMannequin || !strings.Contains(joined, "puppet_studio.mannequin render-guide") || !strings.Contains(joined, "--dagger-guide") || !strings.Contains(joined, "255,0,255") {
		t.Fatalf("expected Studio mannequin dagger guide plan, got: %s", joined)
	}

	// PlanTool for `mannequin-gate` check should target puppet_studio.mannequin gate
	chkPlan, err := PlanTool(psRoot, charDir, "mannequin-gate", KindCheck, RunOptions{Python: "python3"})
	if err != nil {
		t.Fatalf("PlanTool mannequin-gate failed: %v", err)
	}
	if got := strings.Join(chkPlan.Command, " "); !strings.Contains(got, "puppet_studio.mannequin gate") {
		t.Fatalf("unexpected mannequin-gate command: %s", got)
	}
}

func TestCreatureRouteShippedAndHybrid(t *testing.T) {
	dir := t.TempDir()
	charDir := filepath.Join(dir, "creature-901")
	mustWrite := func(rel, body string) {
		t.Helper()
		full := filepath.Join(charDir, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite("00-brief/npc.json", `{"creature":"spider","cpu_host":"den-nimo"}`)
	mustWrite("01-concept/approved/front.png", "png")
	mustWrite("work/c901/A/bake/r1-data/views.json", "{}")

	// A humanoid step is refused on a non-humanoid creature, and a multi-tool step needs its tool named.
	if _, err := PlanRun(t.TempDir(), charDir, "rig", RunOptions{Python: "python3"}); err == nil {
		t.Fatalf("expected PlanRun to refuse the humanoid 'rig' step on a creature")
	}
	if _, err := PlanRun(t.TempDir(), charDir, "creature-motion", RunOptions{Python: "python3"}); err == nil {
		t.Fatalf("expected creature-motion without a tool name to fail")
	}
	rep, err := InspectStatus(charDir)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Class != "creature" || rep.NextNormalStep != "r1" {
		t.Fatalf("expected creature route with next step r1, got class %q next %q", rep.Class, rep.NextNormalStep)
	}

	// Shipped: no next step; a hybrid older than the final is stale.
	hyb := t.TempDir()
	t.Setenv("SPLAT_HYBRID_OUT", hyb)
	if err := os.WriteFile(filepath.Join(hyb, "creature-901-hyb.glb"), []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-time.Hour)
	_ = os.Chtimes(filepath.Join(hyb, "creature-901-hyb.glb"), old, old)
	mustWrite("09-game/bound/final/creature-901.glb", "glb")
	rep, err = InspectStatus(charDir)
	if err != nil {
		t.Fatal(err)
	}
	if !rep.Shipped || rep.NextNormalStep != "" {
		t.Fatalf("expected shipped with no next step, got shipped=%v next=%q", rep.Shipped, rep.NextNormalStep)
	}
	for _, st := range rep.Steps {
		if st.ID == "hybrid" {
			t.Fatalf("the hybrid is for humanoid-route characters (it needs Meshy's rigged remesh), not %s", rep.ID)
		}
	}
	if _, err := PlanRun(t.TempDir(), charDir, "hybrid", RunOptions{Python: "python3"}); err == nil {
		t.Fatalf("expected PlanRun to refuse hybrid on a creature")
	}
}

func TestHybridStaleOnShippedWalker(t *testing.T) {
	charDir := filepath.Join(t.TempDir(), "npc-902")
	for rel, body := range map[string]string{"00-brief/npc.json": `{"walker":true,"cpu_host":"den-nimo"}`, "09-game/bound/final/npc-902.glb": "glb"} {
		full := filepath.Join(charDir, rel)
		_ = os.MkdirAll(filepath.Dir(full), 0o755)
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	hyb := t.TempDir()
	t.Setenv("SPLAT_HYBRID_OUT", hyb)
	t.Setenv("ASSET_PIPELINE", t.TempDir())
	old := time.Now().Add(-time.Hour)
	_ = os.WriteFile(filepath.Join(hyb, "npc-902-hyb.glb"), []byte("old"), 0o644)
	_ = os.Chtimes(filepath.Join(hyb, "npc-902-hyb.glb"), old, old)
	rep, err := InspectStatus(charDir)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, st := range rep.Steps {
		if st.ID == "hybrid" {
			found = true
			if st.Done || !strings.Contains(st.Note, "stale") {
				t.Fatalf("expected a stale hybrid, got %+v", st)
			}
		}
	}
	if !found || !rep.Shipped || rep.NextNormalStep != "" {
		t.Fatalf("expected shipped walker with a hybrid row, got %+v", rep)
	}
	plan, err := PlanRun(t.TempDir(), charDir, "hybrid", RunOptions{Python: "python3"})
	if err != nil || plan.Env["HOST"] != "den-nimo" || !strings.HasSuffix(plan.Command[1], "build_hybrid.sh") {
		t.Fatalf("unexpected hybrid plan: %+v %v", plan, err)
	}
}
