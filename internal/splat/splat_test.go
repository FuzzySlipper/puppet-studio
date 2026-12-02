package splat

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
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
