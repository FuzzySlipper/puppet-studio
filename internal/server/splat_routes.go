package server

// The Splats page's API: the bound splat route as `puppet splat` runs it (rusty-dagger static-npc and the asset-pipeline tools,
// through internal/splat's catalog), for the dagger-characters folders the CMS opens this studio on.
//
//	GET  /api/splat/catalog                  every step, check and fix tool (?kind=normal|optional|check|fix)
//	GET  /api/splat/characters               the workspace's characters with their route, progress and next step
//	GET  /api/splat/ID/status                splat.InspectStatus, the checks and fixes that apply, viewers, runs, the job
//	GET  /api/splat/ID/log?path=runs/X.log   the tail of a run log
//	POST /api/splat/ID/run                   {kind: run|check|fix, tool, args, gpu, dry_run, legacy_blender}
//	POST /api/splat/ID/stop                  stop the running job (the local command; a remote GPU job may go on)
//	GET  /api/splat/ID/pipeline              a folder from the old fast-route adopt (splat_pipeline.json), read-only

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/FuzzySlipper/puppet-studio/internal/splat"
)

type splatJob struct {
	CharID   string     `json:"char_id"`
	Kind     string     `json:"kind"`
	Tool     string     `json:"tool"`
	Command  []string   `json:"command"`
	LogRel   string     `json:"log_path"`
	Started  time.Time  `json:"started"`
	Finished *time.Time `json:"finished,omitempty"`
	Running  bool       `json:"running"`
	OK       bool       `json:"ok"`
	Error    string     `json:"error,omitempty"`
	cancel   context.CancelFunc
}

// splatCharDirs lists the workspace's dagger-route characters (00-brief/npc.json) and old fast-route folders
// (splat_pipeline.json); the workspace itself counts when it is one.
func (s *Server) splatCharDirs() (dagger, legacy []string) {
	look := func(dir string) {
		if fileExists(filepath.Join(dir, "00-brief", "npc.json")) {
			dagger = append(dagger, dir)
		} else if fileExists(filepath.Join(dir, "splat_pipeline.json")) {
			legacy = append(legacy, dir)
		}
	}
	look(s.WorkspaceDir)
	if len(dagger)+len(legacy) > 0 {
		return
	}
	entries, _ := os.ReadDir(s.WorkspaceDir)
	for _, e := range entries {
		if e.IsDir() && !strings.HasPrefix(e.Name(), ".") {
			look(filepath.Join(s.WorkspaceDir, e.Name()))
		}
	}
	sort.Strings(dagger)
	sort.Strings(legacy)
	return
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// splatKey is the id a character is addressed by in /api/splat/ID and /media/ID: its folder under the workspace ("." when
// the workspace is the character).
func (s *Server) splatKey(dir string) string {
	if dir == s.WorkspaceDir {
		return "."
	}
	return filepath.Base(dir)
}

func (s *Server) splatDir(key string) (string, bool) {
	if key == "." || key == filepath.Base(s.WorkspaceDir) && fileExists(filepath.Join(s.WorkspaceDir, "00-brief", "npc.json")) {
		return s.WorkspaceDir, true
	}
	return s.resolveCharDir(key)
}

func (s *Server) splatThumb(key, dir string) string {
	for _, n := range []string{"01-concept.jpg", "02-guide.jpg"} {
		if fileExists(filepath.Join(dir, "thumbnails", n)) {
			return "media/" + url.PathEscape(key) + "/thumbnails/" + n
		}
	}
	return ""
}

func (s *Server) handleSplatCatalog(w http.ResponseWriter, r *http.Request) {
	kind := splat.ToolKind(r.URL.Query().Get("kind"))
	writeJSON(w, http.StatusOK, map[string]any{
		"tools": splat.FilterByKind(kind),
	})
}

func (s *Server) handleSplatCharacters(w http.ResponseWriter, _ *http.Request) {
	dagger, legacy := s.splatCharDirs()
	chars := make([]map[string]any, 0, len(dagger)+len(legacy))
	for _, dir := range dagger {
		rep, err := splat.InspectStatus(dir)
		if err != nil {
			continue
		}
		key := s.splatKey(dir)
		steps := []map[string]any{}
		for _, st := range rep.Steps {
			if st.Kind == splat.KindNormal {
				steps = append(steps, map[string]any{"id": st.ID, "done": st.Done})
			}
		}
		chars = append(chars, map[string]any{
			"id": rep.ID, "key": key, "name": rep.Config.Name, "class": rep.Class, "shipped": rep.Shipped,
			"next": rep.NextNormalStep, "steps": steps, "thumb": s.splatThumb(key, dir), "running": s.splatRunning(rep.ID),
		})
	}
	for _, dir := range legacy {
		chars = append(chars, map[string]any{"id": filepath.Base(dir), "key": s.splatKey(dir), "class": "legacy", "legacy": true})
	}
	writeJSON(w, http.StatusOK, map[string]any{"characters": chars, "workspace": s.WorkspaceDir})
}

func (s *Server) splatRunning(charID string) bool {
	s.splatMu.Lock()
	defer s.splatMu.Unlock()
	j := s.splatJobs[charID]
	return j != nil && j.Running
}

func (s *Server) splatJob(charID string) *splatJob {
	s.splatMu.Lock()
	defer s.splatMu.Unlock()
	if j := s.splatJobs[charID]; j != nil {
		c := *j
		return &c
	}
	return nil
}

func (s *Server) handleSplatChar(w http.ResponseWriter, r *http.Request) {
	tail := strings.TrimPrefix(r.URL.Path, "/api/splat/")
	parts := strings.Split(strings.Trim(tail, "/"), "/")
	if len(parts) < 2 {
		writeErr(w, http.StatusNotFound, "invalid splat route")
		return
	}
	key, _ := url.PathUnescape(parts[0])
	charDir, ok := s.splatDir(key)
	if !ok {
		writeErr(w, http.StatusNotFound, "splat character not found: "+key)
		return
	}
	switch sub := parts[1]; {
	case sub == "status" && r.Method == http.MethodGet:
		s.splatStatus(w, key, charDir)
	case sub == "log" && r.Method == http.MethodGet:
		s.splatLog(w, r, charDir)
	case sub == "run" && r.Method == http.MethodPost:
		s.splatRun(w, r, charDir)
	case sub == "stop" && r.Method == http.MethodPost:
		id := filepath.Base(charDir)
		s.splatMu.Lock()
		j := s.splatJobs[id]
		if j != nil && j.Running && j.cancel != nil {
			j.cancel()
		}
		s.splatMu.Unlock()
		if j == nil || !j.Running {
			writeErr(w, http.StatusConflict, "nothing running for "+id)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"stopping": j.Tool})
	case sub == "pipeline" && r.Method == http.MethodGet:
		raw, err := os.ReadFile(filepath.Join(charDir, "splat_pipeline.json"))
		if err != nil {
			writeErr(w, http.StatusNotFound, "no splat_pipeline.json")
			return
		}
		var doc map[string]any
		_ = json.Unmarshal(raw, &doc)
		writeJSON(w, http.StatusOK, map[string]any{"pipeline": doc, "viewers": s.splatViewers(key, charDir, nil)})
	default:
		writeErr(w, http.StatusNotFound, "unknown splat route: "+sub)
	}
}

// splatViewers offers the shipped final and the Workbench playable, and on the creature route the rig's own playable.
func (s *Server) splatViewers(key, dir string, rep *splat.StatusReport) []map[string]string {
	cands := [][2]string{{"final", "09-game/bound/final/character.json"}, {"playable", "09-game/bound/playable/character.json"}, {"playable", "playable/character.json"}}
	if rep != nil {
		for _, st := range rep.Steps {
			if st.ID == "creature-playable" && st.Done {
				cands = append(cands, [2]string{"creature playable", st.Output})
			}
		}
	}
	out := []map[string]string{}
	seen := map[string]bool{}
	for _, c := range cands {
		if seen[c[0]] || !fileExists(filepath.Join(dir, filepath.FromSlash(c[1]))) {
			continue
		}
		seen[c[0]] = true
		manifest := "../media/" + url.PathEscape(key) + "/" + c[1]
		out = append(out, map[string]string{
			"label": c[0], "manifest": c[1],
			"url": "splat-viewer/embed.html?manifest=" + url.QueryEscape(manifest) + "&char=" + url.QueryEscape(key),
		})
	}
	return out
}

func (s *Server) splatStatus(w http.ResponseWriter, key, charDir string) {
	rep, err := splat.InspectStatus(charDir)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	checks, fixes := []splat.ToolSpec{}, []splat.ToolSpec{}
	for _, t := range splat.Catalog() {
		if !splat.AppliesTo(t, rep.Config) || t.ID == "status" {
			continue
		}
		switch t.Kind {
		case splat.KindCheck:
			checks = append(checks, t)
		case splat.KindFix:
			fixes = append(fixes, t)
		}
	}
	steps := map[string]splat.ToolSpec{}
	for _, st := range rep.Steps {
		if t, ok := splat.ByID(st.ID); ok {
			steps[st.ID] = t
		}
	}
	type runLog struct {
		Path     string    `json:"path"`
		Modified time.Time `json:"modified"`
		Bytes    int64     `json:"bytes"`
	}
	runs := []runLog{}
	logs, _ := filepath.Glob(filepath.Join(charDir, "runs", "splat-*.log"))
	for _, l := range logs {
		if fi, err := os.Stat(l); err == nil {
			runs = append(runs, runLog{"runs/" + filepath.Base(l), fi.ModTime(), fi.Size()})
		}
	}
	sort.Slice(runs, func(i, j int) bool { return runs[i].Modified.After(runs[j].Modified) })
	if len(runs) > 15 {
		runs = runs[:15]
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"key": key, "status": rep, "step_specs": steps, "checks": checks, "fixes": fixes,
		"viewers": s.splatViewers(key, charDir, rep), "runs": runs, "job": s.splatJob(rep.ID),
		"hybrid_out": splat.HybridOutRoot(),
	})
}

func (s *Server) splatLog(w http.ResponseWriter, r *http.Request, charDir string) {
	rel := r.URL.Query().Get("path")
	if !strings.HasPrefix(rel, "runs/splat-") || !strings.HasSuffix(rel, ".log") || strings.Contains(rel, "..") {
		writeErr(w, http.StatusBadRequest, "path must be runs/splat-*.log")
		return
	}
	f, err := os.Open(filepath.Join(charDir, filepath.FromSlash(rel)))
	if err != nil {
		writeErr(w, http.StatusNotFound, "no log "+rel)
		return
	}
	defer f.Close()
	const max = 96 << 10
	fi, _ := f.Stat()
	off := int64(0)
	if fi != nil && fi.Size() > max {
		off = fi.Size() - max
	}
	_, _ = f.Seek(off, io.SeekStart)
	b, _ := io.ReadAll(f)
	text := string(b)
	if off > 0 {
		if i := strings.IndexByte(text, '\n'); i >= 0 {
			text = text[i+1:]
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"path": rel, "tail": text, "truncated": off > 0})
}

func (s *Server) splatRun(w http.ResponseWriter, r *http.Request, charDir string) {
	var body struct {
		Kind          string   `json:"kind"`
		Tool          string   `json:"tool"`
		Args          []string `json:"args"`
		GPU           string   `json:"gpu"`
		DryRun        bool     `json:"dry_run"`
		LegacyBlender bool     `json:"legacy_blender"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&body); err != nil {
		writeErr(w, http.StatusBadRequest, "bad JSON: "+err.Error())
		return
	}
	opts := splat.RunOptions{LegacyBlender: body.LegacyBlender, ExtraArgs: body.Args}
	if body.GPU != "" {
		opts.ExtraArgs = append(opts.ExtraArgs, "--gpu", body.GPU)
	}
	var plan *splat.Plan
	var err error
	switch body.Kind {
	case "run", "":
		plan, err = splat.PlanRun(s.RepoRoot, charDir, body.Tool, opts)
	case "check":
		plan, err = splat.PlanTool(s.RepoRoot, charDir, body.Tool, splat.KindCheck, opts)
	case "fix":
		plan, err = splat.PlanTool(s.RepoRoot, charDir, body.Tool, splat.KindFix, opts)
	default:
		err = fmt.Errorf("kind must be run, check or fix")
	}
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	if body.DryRun {
		writeJSON(w, http.StatusOK, map[string]any{"dry_run": true, "plan": plan})
		return
	}
	plan.LogRel = splat.NewLogRel(plan.Tool.ID)
	plan.OwnGroup = true
	ctx, cancel := context.WithCancel(context.Background())
	job := &splatJob{CharID: plan.CharID, Kind: string(plan.Tool.Kind), Tool: plan.Tool.ID, Command: plan.Command,
		LogRel: plan.LogRel, Started: time.Now(), Running: true, cancel: cancel}
	s.splatMu.Lock()
	if s.splatJobs == nil {
		s.splatJobs = map[string]*splatJob{}
	}
	if cur := s.splatJobs[plan.CharID]; cur != nil && cur.Running {
		s.splatMu.Unlock()
		cancel()
		writeErr(w, http.StatusConflict, fmt.Sprintf("%s is already running %s", plan.CharID, cur.Tool))
		return
	}
	s.splatJobs[plan.CharID] = job
	s.splatMu.Unlock()
	go func() {
		_, _, runErr := splat.Execute(ctx, plan)
		cancel()
		now := time.Now()
		s.splatMu.Lock()
		job.Running, job.Finished, job.OK = false, &now, runErr == nil
		if runErr != nil {
			job.Error = runErr.Error()
		}
		s.splatMu.Unlock()
	}()
	writeJSON(w, http.StatusAccepted, s.splatJob(plan.CharID))
}
