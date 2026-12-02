package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestServerPipelineAndVdtmRoutes(t *testing.T) {
	ws := t.TempDir()
	charDir := filepath.Join(ws, "wizard_demo")
	_ = os.MkdirAll(filepath.Join(charDir, "build"), 0o755)
	_ = os.MkdirAll(filepath.Join(charDir, "orbit", "vdtm"), 0o755)
	_ = os.WriteFile(filepath.Join(charDir, "generation.json"), []byte(`{"name":"Wizard Demo","prompt":"elder wizard"}`), 0o644)
	_ = os.WriteFile(filepath.Join(charDir, "source.png"), []byte("png-data"), 0o644)
	_ = os.WriteFile(filepath.Join(charDir, "orbit", "vdtm", "proxy.glb"), []byte("glb-data"), 0o644)
	_ = os.WriteFile(filepath.Join(charDir, "build", "vdtm.rvdtm"), []byte("RVDTM0"), 0o644)

	repoRoot := t.TempDir()
	_ = os.MkdirAll(filepath.Join(repoRoot, "studio", "web"), 0o755)
	_ = os.WriteFile(filepath.Join(repoRoot, "studio", "web", "index.html"), []byte("<h1>Puppet Studio</h1>"), 0o644)

	srv := New(ws, repoRoot)

	// 1. /api/pipeline/assets discovers wizard_demo
	req := httptest.NewRequest(http.MethodGet, "/api/pipeline/assets", nil)
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	var listResp struct {
		Assets []struct {
			ID string `json:"id"`
		} `json:"assets"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &listResp); err != nil {
		t.Fatal(err)
	}
	if len(listResp.Assets) != 1 || listResp.Assets[0].ID != "wizard_demo" {
		t.Fatalf("unexpected assets: %+v", listResp.Assets)
	}

	// 2. /api/pipeline/wizard_demo returns enriched stages & prompt
	req = httptest.NewRequest(http.MethodGet, "/api/pipeline/wizard_demo", nil)
	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	var detail struct {
		Concept struct {
			Prompt string `json:"prompt"`
		} `json:"concept"`
		Stages map[string]struct {
			Status string `json:"status"`
		} `json:"stages"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &detail); err != nil {
		t.Fatal(err)
	}
	if detail.Concept.Prompt != "elder wizard" {
		t.Fatalf("unexpected prompt: %q", detail.Concept.Prompt)
	}
	if detail.Stages["vdtm-pack"].Status != "done" {
		t.Fatalf("expected vdtm-pack done, got %q", detail.Stages["vdtm-pack"].Status)
	}

	// 3. /api/vdtm/list finds build/vdtm.rvdtm
	req = httptest.NewRequest(http.MethodGet, "/api/vdtm/list", nil)
	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 for vdtm list, got %d", rec.Code)
	}
	var vdtmResp struct {
		Assets []struct {
			File string `json:"file"`
		} `json:"assets"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &vdtmResp)
	if len(vdtmResp.Assets) != 1 || vdtmResp.Assets[0].File != "wizard_demo/build/vdtm.rvdtm" {
		t.Fatalf("unexpected vdtm list: %+v", vdtmResp.Assets)
	}

	// 4. /media/ URL-encoded path traversal is blocked by safeChild
	req = httptest.NewRequest(http.MethodGet, "/media/%2e%2e/%2e%2e/etc/passwd", nil)
	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("expected 404 for traversal, got %d", rec.Code)
	}
}
