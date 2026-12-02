package server

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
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

func TestServerMannequinBuildAndEditRoutes(t *testing.T) {
	// Locate real repo root (two levels up from internal/server) so python mannequin worker runs
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(repoRoot, "studio", "puppet_studio", "mannequin.py")); err != nil {
		t.Skip("mannequin.py not found relative to test dir")
	}

	ws := t.TempDir()
	charDir := filepath.Join(ws, "mannequin_demo")
	_ = os.MkdirAll(filepath.Join(charDir, "orbit", "guide"), 0o755)
	_ = os.WriteFile(filepath.Join(charDir, "generation.json"), []byte(`{"name":"Mannequin Demo","prompt":"winged ranger"}`), 0o644)
	_ = os.WriteFile(filepath.Join(charDir, "orbit", "guide", "guide.json"), []byte(`{"frames":73,"pitch_deg":25}`), 0o644)

	srv := New(ws, repoRoot)

	// 1. GET /api/mannequin/presets returns presets
	req := httptest.NewRequest(http.MethodGet, "/api/mannequin/presets", nil)
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("presets expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	// 2. POST build preset creates mannequin.json + mannequin_check.png + gate
	body := []byte(`{"action":"build","preset":"winged-biped","pitch":22}`)
	req = httptest.NewRequest(http.MethodPost, "/api/pipeline/mannequin_demo/mannequin", bytes.NewReader(body))
	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("build expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	var resp struct {
		OK        bool           `json:"ok"`
		Exists    bool           `json:"exists"`
		Mannequin map[string]any `json:"mannequin"`
		Gate      map[string]any `json:"gate"`
		CheckURL  string         `json:"check_url"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if !resp.OK || !resp.Exists || resp.Gate["gate"] != "pass" || resp.CheckURL == "" {
		t.Fatalf("unexpected build response: %+v", resp)
	}

	// 3. POST edited mannequin saves & re-gates cleanly
	resp.Mannequin["hands"] = "open"
	saveBody, _ := json.Marshal(map[string]any{"mannequin": resp.Mannequin})
	req = httptest.NewRequest(http.MethodPost, "/api/pipeline/mannequin_demo/mannequin", bytes.NewReader(saveBody))
	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("save expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	var saved map[string]any
	_ = json.Unmarshal(rec.Body.Bytes(), &saved)
	if saved["mannequin"].(map[string]any)["hands"] != "open" {
		t.Fatalf("expected updated hands=open, got %+v", saved["mannequin"])
	}
}

func TestServerRigBonesRoute(t *testing.T) {
	ws := t.TempDir()
	charDir := filepath.Join(ws, "bone_demo")
	_ = os.MkdirAll(filepath.Join(charDir, "build"), 0o755)
	_ = os.WriteFile(filepath.Join(charDir, "generation.json"), []byte(`{"name":"Bone Demo"}`), 0o644)

	// Synthesize minimal valid .rvdtm v1 with 3 bones (spine2, head, upperarm_l) and 100 verts:
	// 80 on spine2, 19 on head, 1 on upperarm_l -> upperarm_l triggers low vertex share warning!
	nVerts := 100
	vBlob := make([]byte, nVerts*32)
	for i := 0; i < nVerts; i++ {
		off := i * 32
		bi := byte(0)
		vy := float32(1.2)
		if i >= 80 && i < 99 {
			bi = 1
			vy = 1.6
		} else if i == 99 {
			bi = 2
			vy = 1.15
		}
		binary.LittleEndian.PutUint32(vBlob[off+4:off+8], math.Float32bits(vy))
		vBlob[off+24] = bi
		vBlob[off+28] = 255
	}
	hdrBytes, _ := json.Marshal(map[string]any{
		"vertex_count":     nVerts,
		"bone_names":       []string{"spine2", "head", "upperarm_l"},
		"bone_parents":     []int{-1, 0, 0},
		"bone_rest_pivots": [][]float64{{0, 1.2, 0}, {0, 1.5, 0}, {0.2, 1.3, 0}},
		"sockets":          []map[string]any{{"name": "weapon_l", "bone_index": 2, "rest_pos": []float64{0.35, 0.8, 0}}},
		"vertices_chunk":   map[string]int{"offset": 0, "length": len(vBlob)},
	})
	var buf bytes.Buffer
	buf.Write([]byte{'R', 'V', 'D', 'T', 'M', 0, 1, 0})
	_ = binary.Write(&buf, binary.LittleEndian, uint32(len(hdrBytes)))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(len(vBlob)))
	buf.Write(hdrBytes)
	buf.Write(vBlob)
	_ = os.WriteFile(filepath.Join(charDir, "build", "vdtm.rvdtm"), buf.Bytes(), 0o644)

	srv := New(ws, t.TempDir())
	req := httptest.NewRequest(http.MethodGet, "/api/pipeline/bone_demo/bones", nil)
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	var resp struct {
		HasRvdtm bool `json:"has_rvdtm"`
		Bones    []struct {
			Name         string `json:"name"`
			PrimaryVerts int    `json:"primary_verts"`
			Warning      string `json:"warning"`
		} `json:"bones"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if !resp.HasRvdtm || len(resp.Bones) != 3 {
		t.Fatalf("unexpected bones response: %+v", resp)
	}
	if resp.Bones[0].PrimaryVerts != 80 || resp.Bones[1].PrimaryVerts != 19 || resp.Bones[2].PrimaryVerts != 1 {
		t.Fatalf("unexpected vertex counts: %+v", resp.Bones)
	}
	if resp.Bones[2].Warning == "" {
		t.Fatalf("expected low vertex share warning on upperarm_l, got %+v", resp.Bones[2])
	}
}
