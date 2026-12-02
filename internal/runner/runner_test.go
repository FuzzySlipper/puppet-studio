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
}
