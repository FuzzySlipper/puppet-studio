package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func splatGet(t *testing.T, srv *Server, path string, out any) int {
	t.Helper()
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
	if out != nil && rec.Code == http.StatusOK {
		if err := json.Unmarshal(rec.Body.Bytes(), out); err != nil {
			t.Fatalf("%s: %v: %s", path, err, rec.Body.String())
		}
	}
	return rec.Code
}

func splatPost(t *testing.T, srv *Server, path, body string, out any) int {
	t.Helper()
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, path, bytes.NewBufferString(body)))
	if out != nil {
		_ = json.Unmarshal(rec.Body.Bytes(), out)
	}
	return rec.Code
}

// The Splats page sees dagger-route characters with their route, progress and the tools that apply, and plans runs as the CLI
// does (gated by route; --gpu passed to static-npc).
func TestSplatRoutesDaggerCharacters(t *testing.T) {
	rd := t.TempDir() // a stand-in rusty-dagger checkout
	snpc := filepath.Join(rd, "authoring", "tools", "people", "splat", "static-npc", "static-npc")
	_ = os.MkdirAll(filepath.Dir(snpc), 0o755)
	_ = os.WriteFile(snpc, []byte("#!/usr/bin/env python3\n"), 0o755)
	t.Setenv("RUSTY_DAGGER", rd)
	t.Setenv("SPLAT_HYBRID_OUT", t.TempDir())

	ws := t.TempDir()
	mk := func(id, npc string) string {
		d := filepath.Join(ws, id)
		_ = os.MkdirAll(filepath.Join(d, "00-brief"), 0o755)
		_ = os.WriteFile(filepath.Join(d, "00-brief", "npc.json"), []byte(npc), 0o644)
		return d
	}
	walker := mk("npc-900", `{"name": "Test Walker", "walker": true, "gpu_host": "gpu-lab"}`)
	_ = os.MkdirAll(filepath.Join(walker, "01-concept", "approved"), 0o755)
	_ = os.WriteFile(filepath.Join(walker, "01-concept", "approved", "front.png"), []byte("png"), 0o644)
	mk("creature-900", `{"name": "Test Beast", "creature": "quadruped"}`)
	old := filepath.Join(ws, "old-fast")
	_ = os.MkdirAll(old, 0o755)
	_ = os.WriteFile(filepath.Join(old, "splat_pipeline.json"), []byte(`{"id":"old-fast","recipe":{"bake_mode":"fast"}}`), 0o644)

	srv := New(ws, t.TempDir())

	var list struct {
		Characters []map[string]any `json:"characters"`
	}
	if code := splatGet(t, srv, "/api/splat/characters", &list); code != 200 {
		t.Fatalf("characters: %d", code)
	}
	byID := map[string]map[string]any{}
	for _, c := range list.Characters {
		byID[c["id"].(string)] = c
	}
	if byID["npc-900"]["class"] != "walker" || byID["npc-900"]["next"] != "keys" {
		t.Fatalf("walker summary: %+v", byID["npc-900"])
	}
	if byID["creature-900"]["class"] != "creature" || byID["old-fast"]["legacy"] != true {
		t.Fatalf("creature/legacy: %+v %+v", byID["creature-900"], byID["old-fast"])
	}

	var status struct {
		Status struct {
			Class string `json:"class"`
		} `json:"status"`
		Checks []struct{ ID string } `json:"checks"`
		Fixes  []struct{ ID string } `json:"fixes"`
		Runs   []any                 `json:"runs"`
	}
	if code := splatGet(t, srv, "/api/splat/creature-900/status", &status); code != 200 {
		t.Fatalf("status: %d", code)
	}
	for _, c := range status.Checks {
		if c.ID == "mannequin-gate" || c.ID == "bind-drift" {
			t.Fatalf("creature offered a humanoid check: %s", c.ID)
		}
	}
	if status.Runs == nil {
		t.Fatal("runs should be an empty list, not null")
	}

	var plan struct {
		Plan struct {
			Command []string `json:"command"`
		} `json:"plan"`
		Error string `json:"error"`
	}
	if code := splatPost(t, srv, "/api/splat/npc-900/run", `{"kind":"run","tool":"bound","gpu":"den-m5","dry_run":true}`, &plan); code != 200 {
		t.Fatalf("dry run: %d %s", code, plan.Error)
	}
	cmd := strings.Join(plan.Plan.Command, " ")
	if !strings.Contains(cmd, "static-npc bound npc-900 --gpu den-m5") {
		t.Fatalf("bound plan: %s", cmd)
	}
	plan.Error = ""
	if code := splatPost(t, srv, "/api/splat/npc-900/run", `{"kind":"run","tool":"creature-rig","dry_run":true}`, &plan); code != 400 || !strings.Contains(plan.Error, "creature step") {
		t.Fatalf("a walker must not plan a creature step: %d %s", code, plan.Error)
	}
	if code := splatGet(t, srv, "/api/splat/npc-900/log?path=../00-brief/npc.json", nil); code != 400 {
		t.Fatalf("log path outside runs/: %d", code)
	}

	// A new character: static-npc init for a CMS id that has no folder yet; bad ids and existing ones refused.
	if code := splatPost(t, srv, "/api/splat/new", `{"id":"npc-901","walker":true,"name":"New One","dry_run":true}`, &plan); code != 200 ||
		!strings.Contains(strings.Join(plan.Plan.Command, " "), "static-npc init npc-901 --walker --name New One") {
		t.Fatalf("new dry run: %d %v %s", code, plan.Plan.Command, plan.Error)
	}
	for body, want := range map[string]int{`{"id":"npc-900"}`: 409, `{"id":"bob"}`: 400, `{"id":"npc-902","creature":"spider"}`: 400} {
		plan.Error = ""
		if code := splatPost(t, srv, "/api/splat/new", body, &plan); code != want {
			t.Fatalf("new %s: %d (want %d) %s", body, code, want, plan.Error)
		}
	}

	// The brief: files listed with their template state; a save writes one, invalid JSON and other names refused.
	tmpl := filepath.Join(rd, "authoring", "tools", "people", "splat", "static-npc", "templates")
	_ = os.MkdirAll(tmpl, 0o755)
	_ = os.WriteFile(filepath.Join(tmpl, "orbit.txt"), []byte("021's orbit"), 0o644)
	_ = os.WriteFile(filepath.Join(walker, "00-brief", "orbit.txt"), []byte("021's orbit"), 0o644)
	var brief struct {
		Files []struct {
			Name     string `json:"name"`
			Text     string `json:"text"`
			Template bool   `json:"template"`
		} `json:"files"`
	}
	if code := splatGet(t, srv, "/api/splat/npc-900/brief", &brief); code != 200 || len(brief.Files) != 2 ||
		brief.Files[0].Name != "npc.json" || !brief.Files[1].Template {
		t.Fatalf("brief: %d %+v", code, brief.Files)
	}
	put := func(body string) int {
		rec := httptest.NewRecorder()
		srv.ServeHTTP(rec, httptest.NewRequest(http.MethodPut, "/api/splat/npc-900/brief", bytes.NewBufferString(body)))
		_ = json.Unmarshal(rec.Body.Bytes(), &brief)
		return rec.Code
	}
	if code := put(`{"name":"orbit.txt","text":"his own orbit"}`); code != 200 || brief.Files[1].Template || brief.Files[1].Text != "his own orbit" {
		t.Fatalf("brief save: %d %+v", code, brief.Files)
	}
	if put(`{"name":"npc.json","text":"{bad"}`) != 400 || put(`{"name":"../x.txt","text":"x"}`) != 400 {
		t.Fatal("brief must refuse invalid JSON and names outside 00-brief")
	}
}
