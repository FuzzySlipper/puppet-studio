package runner

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRegistryAndDryRunCommand(t *testing.T) {
	reg := Registry()
	if len(reg) < 10 {
		t.Fatalf("expected >=10 promoted stages, got %d", len(reg))
	}

	dir := t.TempDir()
	_ = os.MkdirAll(filepath.Join(dir, "orbit", "vdtm"), 0o755)
	_ = os.WriteFile(filepath.Join(dir, "orbit", "vdtm", "cloth.json"), []byte(`{"pieces":["robe_skirt","cape"]}`), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "orbit", "vdtm", "proxy.glb"), []byte("glb"), 0o644)

	r := New(t.TempDir())
	rec, err := r.RunStage(context.Background(), dir, "vdtm-pack", nil, true)
	if err != nil {
		t.Fatalf("dry-run vdtm-pack failed: %v", err)
	}
	joined := strings.Join(rec.Command, " ")
	if !strings.Contains(joined, "vdtm-export") || !strings.Contains(joined, "robe_skirt,cape") {
		t.Fatalf("unexpected vdtm-pack command: %s", joined)
	}

	// Verify mannequin stage command and orbit-guide dispatch when mannequin.json exists
	recM, err := r.RunStage(context.Background(), dir, "mannequin", []string{"--preset", "winged-biped"}, true)
	if err != nil {
		t.Fatalf("dry-run mannequin failed: %v", err)
	}
	if got := strings.Join(recM.Command, " "); !strings.Contains(got, "puppet_studio.mannequin build") {
		t.Fatalf("unexpected mannequin command: %s", got)
	}

	_ = os.MkdirAll(filepath.Join(dir, "orbit", "guide"), 0o755)
	_ = os.WriteFile(filepath.Join(dir, "orbit", "guide", "mannequin.json"), []byte(`{"spec":"puppet-mannequin/1"}`), 0o644)
	recG, err := r.RunStage(context.Background(), dir, "orbit-guide", nil, true)
	if err != nil {
		t.Fatalf("dry-run orbit-guide failed: %v", err)
	}
	if got := strings.Join(recG.Command, " "); !strings.Contains(got, "puppet_studio.mannequin render-guide") {
		t.Fatalf("expected orbit-guide to dispatch to mannequin render-guide when mannequin.json exists, got: %s", got)
	}
}
