package server

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"mime"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/FuzzySlipper/puppet-studio/internal/pipeline"
	"github.com/FuzzySlipper/puppet-studio/internal/runner"
	"github.com/FuzzySlipper/puppet-studio/internal/splat"
)

// Server is the Go HTTP server for Puppet Studio (Asset Lineage, VDTM 3D Orbit, Splats Pipeline).
type Server struct {
	WorkspaceDir      string
	WebDir            string
	RepoRoot          string
	RustyHumanDistDir string
	Runner            *runner.Runner
	mux               *http.ServeMux

	presetsMu    sync.Mutex
	presetsCache map[string]any

	splatMu   sync.Mutex
	splatJobs map[string]*splatJob // character id -> its latest web-started splat run
}

func resolveRustyHumanDist(repoRoot string) string {
	cands := []string{}
	if env := strings.TrimSpace(os.Getenv("RUSTY_HUMAN_DIST")); env != "" {
		cands = append(cands, env)
	}
	cands = append(cands,
		filepath.Join(repoRoot, "..", "experiments", "rusty-human", "dist"),
		"/home/agent/dev/experiments/rusty-human/dist",
	)
	for _, c := range cands {
		abs, err := filepath.Abs(c)
		if err != nil {
			continue
		}
		if info, err := os.Stat(filepath.Join(abs, "index.html")); err == nil && !info.IsDir() {
			return abs
		}
	}
	if len(cands) > 0 {
		abs, _ := filepath.Abs(cands[0])
		return abs
	}
	return ""
}

// New creates a configured Puppet Studio HTTP server.
func New(workspaceDir, repoRoot string) *Server {
	absWS, _ := filepath.Abs(workspaceDir)
	absRepo, _ := filepath.Abs(repoRoot)
	s := &Server{
		WorkspaceDir:      absWS,
		WebDir:            filepath.Join(absRepo, "studio", "web"),
		RepoRoot:          absRepo,
		RustyHumanDistDir: resolveRustyHumanDist(absRepo),
		Runner:            runner.New(absRepo),
		mux:               http.NewServeMux(),
	}
	s.registerRoutes()
	return s
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	s.mux.ServeHTTP(w, r)
}

func (s *Server) registerRoutes() {
	s.mux.HandleFunc("/api/health", s.handleHealth)
	s.mux.HandleFunc("/api/workspace", s.handleWorkspace)
	s.mux.HandleFunc("/api/drafts", s.handleDrafts)
	s.mux.HandleFunc("/api/pipeline/stages", s.handlePipelineStages)
	s.mux.HandleFunc("/api/pipeline/assets", s.handlePipelineAssets)
	s.mux.HandleFunc("/api/pipeline/", s.handlePipelineChar)
	s.mux.HandleFunc("/api/mannequin/presets", s.handleMannequinPresets)
	s.mux.HandleFunc("/api/vdtm/list", s.handleVdtmList)
	s.mux.HandleFunc("/api/vdtm/file/", s.handleVdtmFile)
	s.mux.HandleFunc("/api/splat/catalog", s.handleSplatCatalog)
	s.mux.HandleFunc("/api/splat/characters", s.handleSplatCharacters)
	s.mux.HandleFunc("/api/splat/new", s.handleSplatNew)
	s.mux.HandleFunc("/api/splat/", s.handleSplatChar)
	s.mux.HandleFunc("/vendor/", s.handleVendor)
	s.mux.HandleFunc("/rusty-human/", s.handleRustyHumanStatic)
	s.mux.HandleFunc("/media/", s.handleMedia)
	s.mux.HandleFunc("/", s.handleStatic)
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(code)
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}

func writeErr(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]any{"error": msg})
}

func safeChild(base, rel string) (string, bool) {
	clean := filepath.Clean(filepath.FromSlash(strings.TrimPrefix(rel, "/")))
	if clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return "", false
	}
	full := filepath.Join(base, clean)
	absBase, err1 := filepath.Abs(base)
	absFull, err2 := filepath.Abs(full)
	if err1 != nil || err2 != nil {
		return "", false
	}
	if absFull != absBase && !strings.HasPrefix(absFull, absBase+string(filepath.Separator)) {
		return "", false
	}
	return absFull, true
}

func serveFileWithHeaders(w http.ResponseWriter, r *http.Request, path string) {
	info, err := os.Stat(path)
	if err != nil || info.IsDir() {
		http.NotFound(w, r)
		return
	}
	ext := strings.ToLower(filepath.Ext(path))
	switch ext {
	case ".js", ".mjs":
		w.Header().Set("Content-Type", "application/javascript; charset=utf-8")
	case ".css":
		w.Header().Set("Content-Type", "text/css; charset=utf-8")
	case ".html":
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
	case ".json":
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
	case ".rvdtm", ".spz", ".glb", ".npz":
		w.Header().Set("Content-Type", "application/octet-stream")
	default:
		if mt := mime.TypeByExtension(ext); mt != "" {
			w.Header().Set("Content-Type", mt)
		}
	}
	w.Header().Set("Cache-Control", "no-store")
	http.ServeFile(w, r, path)
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":    "ok",
		"engine":    "puppet-go",
		"workspace": s.WorkspaceDir,
	})
}

func (s *Server) handleWorkspace(w http.ResponseWriter, _ *http.Request) {
	assets, err := pipeline.DiscoverWorkspace(s.WorkspaceDir)
	if err != nil {
		assets = nil
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"workspace":  s.WorkspaceDir,
		"characters": []any{},
		"assets":     assets,
	})
}

func (s *Server) handleDrafts(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"workspace": s.WorkspaceDir,
		"drafts":    []any{},
	})
}

func (s *Server) handlePipelineStages(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"stages": runner.Registry(),
	})
}

func (s *Server) handlePipelineAssets(w http.ResponseWriter, _ *http.Request) {
	assets, err := pipeline.DiscoverWorkspace(s.WorkspaceDir)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"workspace": s.WorkspaceDir,
		"assets":    assets,
	})
}

func (s *Server) resolveCharDir(charID string) (string, bool) {
	if filepath.Base(s.WorkspaceDir) == charID && pipeline.IsCharacterDir(s.WorkspaceDir) {
		return s.WorkspaceDir, true
	}
	cand, ok := safeChild(s.WorkspaceDir, charID)
	if !ok {
		return "", false
	}
	if info, err := os.Stat(cand); err == nil && info.IsDir() {
		return cand, true
	}
	return "", false
}

// MediaArtifact wraps pipeline.Artifact with a ready-to-fetch Studio relative URL.
type MediaArtifact struct {
	pipeline.Artifact
	URL      string `json:"url,omitempty"`
	VdtmFile string `json:"vdtm_file,omitempty"`
}

func (s *Server) enrichArtifacts(charDir string, arts []pipeline.Artifact) []MediaArtifact {
	out := make([]MediaArtifact, 0, len(arts))
	for _, a := range arts {
		ma := MediaArtifact{Artifact: a}
		abs := pipeline.ResolveArtifactPath(charDir, a.Path)
		if rel, err := filepath.Rel(s.WorkspaceDir, abs); err == nil && !strings.HasPrefix(rel, "..") {
			slash := filepath.ToSlash(rel)
			ma.URL = "media/" + encodePathSegments(slash)
			if a.Kind == pipeline.ArtifactRvdtm {
				ma.VdtmFile = slash
			}
		}
		out = append(out, ma)
	}
	return out
}

func encodePathSegments(slashPath string) string {
	parts := strings.Split(slashPath, "/")
	for i, p := range parts {
		parts[i] = url.PathEscape(p)
	}
	return strings.Join(parts, "/")
}

func (s *Server) handlePipelineChar(w http.ResponseWriter, r *http.Request) {
	tail := strings.TrimPrefix(r.URL.Path, "/api/pipeline/")
	parts := strings.Split(strings.Trim(tail, "/"), "/")
	if len(parts) == 0 || parts[0] == "" {
		writeErr(w, http.StatusBadRequest, "missing character id")
		return
	}
	charID, _ := url.PathUnescape(parts[0])
	charDir, ok := s.resolveCharDir(charID)
	if !ok {
		writeErr(w, http.StatusNotFound, "character not found: "+charID)
		return
	}
	sub := ""
	if len(parts) > 1 {
		sub = parts[1]
	}

	switch {
	case sub == "" && r.Method == http.MethodGet:
		m, err := pipeline.Load(charDir)
		hasManifest := err == nil
		if err != nil {
			m, err = pipeline.Adopt(charDir)
			if err != nil {
				writeErr(w, http.StatusInternalServerError, err.Error())
				return
			}
		} else {
			pipeline.RefreshStaleness(charDir, m)
		}
		// Build enriched stage views with preview URLs
		enrichedStages := map[string]any{}
		for _, def := range pipeline.StagesForTracks(m.Tracks) {
			st := m.Stages[def.ID]
			if st == nil {
				st = &pipeline.StageState{Status: pipeline.StatusPending}
			}
			enrichedStages[def.ID] = map[string]any{
				"def":         def,
				"status":      st.Status,
				"stale":       st.Stale,
				"stale_why":   st.StaleWhy,
				"host":        st.Host,
				"started_at":  st.StartedAt,
				"finished_at": st.FinishedAt,
				"duration_s":  st.DurationS,
				"command":     st.Command,
				"args":        st.Args,
				"input_hash":  st.InputHash,
				"inputs":      s.enrichArtifacts(charDir, st.Inputs),
				"outputs":     s.enrichArtifacts(charDir, st.Outputs),
				"metrics":     st.Metrics,
				"gate":        st.Gate,
				"log_path":    st.LogPath,
				"error":       st.Error,
				"notes":       st.Notes,
				"history":     st.History,
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id":           m.ID,
			"name":         m.Name,
			"kind":         m.Kind,
			"tracks":       m.Tracks,
			"has_manifest": hasManifest,
			"created_at":   m.CreatedAt,
			"updated_at":   m.UpdatedAt,
			"concept":      m.Concept,
			"recipe":       m.Recipe,
			"rusty_human":  s.rustyHumanResponse(charID, charDir),
			"stage_order":  pipeline.StagesForTracks(m.Tracks),
			"stages":       enrichedStages,
			"active_job":   s.Runner.ActiveJob(charID),
		})

	case sub == "adopt" && r.Method == http.MethodPost:
		m, err := pipeline.Adopt(charDir)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		if err := pipeline.Save(charDir, m); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"status":   "ok",
			"id":       m.ID,
			"manifest": filepath.Join(charDir, pipeline.ManifestFile),
		})

	case sub == "run" && r.Method == http.MethodPost:
		var body struct {
			Stage      string   `json:"stage"`
			Downstream bool     `json:"downstream"`
			Args       []string `json:"args"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&body); err != nil {
			writeErr(w, http.StatusBadRequest, "invalid JSON payload")
			return
		}
		if body.Stage == "" {
			writeErr(w, http.StatusBadRequest, "missing 'stage'")
			return
		}
		job, err := s.Runner.StartAsync(charDir, charID, body.Stage, body.Downstream, body.Args)
		if err != nil {
			writeErr(w, http.StatusConflict, err.Error())
			return
		}
		writeJSON(w, http.StatusAccepted, job)

	case sub == "log" && r.Method == http.MethodGet:
		stage := r.URL.Query().Get("stage")
		logPath := r.URL.Query().Get("path")
		var abs string
		if logPath != "" {
			p, ok := safeChild(charDir, logPath)
			if !ok {
				writeErr(w, http.StatusBadRequest, "invalid log path")
				return
			}
			abs = p
		} else if stage != "" {
			if m, err := pipeline.Load(charDir); err == nil {
				if st := m.Stages[stage]; st != nil && st.LogPath != "" {
					abs = pipeline.ResolveArtifactPath(charDir, st.LogPath)
				}
			}
		}
		text := ""
		if abs != "" {
			if raw, err := os.ReadFile(abs); err == nil {
				if len(raw) > 256*1024 {
					raw = raw[len(raw)-256*1024:]
				}
				text = string(raw)
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"stage": stage,
			"log":   text,
		})

	case sub == "mannequin" && r.Method == http.MethodGet:
		s.handleGetMannequin(w, r, charID, charDir)

	case sub == "mannequin" && r.Method == http.MethodPost:
		s.handleSaveMannequin(w, r, charID, charDir)

	case sub == "rusty-human" && r.Method == http.MethodGet:
		s.handleGetRustyHuman(w, r, charID, charDir)

	case sub == "rusty-human" && r.Method == http.MethodPost:
		s.handleSaveRustyHuman(w, r, charID, charDir)

	case sub == "bones" && r.Method == http.MethodGet:
		s.handleGetRigBones(w, r, charID, charDir)

	case sub == "splat-status" && r.Method == http.MethodGet:
		rep, err := splat.InspectStatus(charDir)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, rep)

	default:
		writeErr(w, http.StatusNotFound, "unknown pipeline endpoint")
	}
}

func (s *Server) handleGetRigBones(w http.ResponseWriter, r *http.Request, charID, charDir string) {
	resp := map[string]any{
		"char_id":   charID,
		"has_rvdtm": false,
		"bones":     []map[string]any{},
		"sockets":   []any{},
		"cloth":     []any{},
	}

	// Read optional cloth.json
	if raw, err := os.ReadFile(filepath.Join(charDir, "orbit", "vdtm", "cloth.json")); err == nil {
		var cdoc map[string]any
		if json.Unmarshal(raw, &cdoc) == nil {
			if pcs, ok := cdoc["pieces"].([]any); ok {
				resp["cloth"] = pcs
			}
		}
	}

	// Locate .rvdtm if packed
	var rvdtmRel string
	for _, cand := range []string{"build/vdtm.rvdtm", "orbit/vdtm/vdtm.rvdtm", "vdtm.rvdtm"} {
		if st, err := os.Stat(filepath.Join(charDir, cand)); err == nil && !st.IsDir() {
			rvdtmRel = cand
			break
		}
	}

	if rvdtmRel != "" {
		raw, err := os.ReadFile(filepath.Join(charDir, rvdtmRel))
		if err == nil && len(raw) >= 16 && string(raw[:5]) == "RVDTM" {
			headerLen := int(binary.LittleEndian.Uint32(raw[8:12]))
			blobLen := int(binary.LittleEndian.Uint32(raw[12:16]))
			if 16+headerLen <= len(raw) {
				var hdr struct {
					VertexCount    int         `json:"vertex_count"`
					BoneNames      []string    `json:"bone_names"`
					BoneParents    []int       `json:"bone_parents"`
					BoneRestPivots [][]float64 `json:"bone_rest_pivots"`
					Sockets        []any       `json:"sockets"`
					VerticesChunk  struct {
						Offset int `json:"offset"`
						Length int `json:"length"`
					} `json:"vertices_chunk"`
				}
				if json.Unmarshal(raw[16:16+headerLen], &hdr) == nil {
					resp["has_rvdtm"] = true
					resp["rvdtm_rel"] = filepath.ToSlash(filepath.Join(charID, rvdtmRel))
					resp["vertex_count"] = hdr.VertexCount
					if hdr.Sockets != nil {
						resp["sockets"] = hdr.Sockets
					}

					nBones := len(hdr.BoneNames)
					counts := make([]int, nBones)
					yMin := make([]float64, nBones)
					yMax := make([]float64, nBones)
					for i := range nBones {
						yMin[i] = math.Inf(1)
						yMax[i] = math.Inf(-1)
					}

					blobStart := 16 + headerLen
					vStart := blobStart + hdr.VerticesChunk.Offset
					vEnd := vStart + hdr.VerticesChunk.Length
					if blobStart+blobLen <= len(raw) && vEnd <= len(raw) && nBones > 0 {
						nVerts := hdr.VerticesChunk.Length / 32
						for vi := 0; vi < nVerts; vi++ {
							off := vStart + vi*32
							// Vertex layout: pos_rest (3xf32 @0), norm_rest (3xf32 @12), bone_ids (4xu8 @24), bone_w (4xu8 @28)
							bi := int(raw[off+24])
							if bi >= 0 && bi < nBones {
								counts[bi]++
								vy := float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[off+4 : off+8])))
								if vy < yMin[bi] {
									yMin[bi] = vy
								}
								if vy > yMax[bi] {
									yMax[bi] = vy
								}
							}
						}
					}

					bonesOut := make([]map[string]any, 0, nBones)
					totalV := hdr.VertexCount
					if totalV <= 0 {
						totalV = 1
					}
					for i, name := range hdr.BoneNames {
						par := -1
						if i < len(hdr.BoneParents) {
							par = hdr.BoneParents[i]
						}
						parName := ""
						if par >= 0 && par < nBones {
							parName = hdr.BoneNames[par]
						}
						var piv []float64
						if i < len(hdr.BoneRestPivots) {
							piv = hdr.BoneRestPivots[i]
						}
						pct := math.Round(float64(counts[i])*1000.0/float64(totalV)) / 10.0
						warn := ""
						lname := strings.ToLower(name)
						if counts[i] == 0 {
							warn = "0 vertices bound"
						} else if (strings.Contains(lname, "upperarm") || strings.Contains(lname, "thigh") || strings.Contains(lname, "head")) && pct < 1.8 {
							warn = fmt.Sprintf("low vertex share (%.1f%%) — check capsule/skinning", pct)
						}
						row := map[string]any{
							"index":         i,
							"name":          name,
							"parent":        par,
							"parent_name":   parName,
							"pivot":         piv,
							"primary_verts": counts[i],
							"pct":           pct,
						}
						if counts[i] > 0 && !math.IsInf(yMin[i], 0) {
							row["y_range"] = []float64{math.Round(yMin[i]*1000) / 1000, math.Round(yMax[i]*1000) / 1000}
						}
						if warn != "" {
							row["warning"] = warn
						}
						bonesOut = append(bonesOut, row)
					}
					resp["bones"] = bonesOut
					writeJSON(w, http.StatusOK, resp)
					return
				}
			}
		}
	}

	// Fallback before vdtm-pack: list rest joints from cameras.json or mannequin.json
	for _, rel := range []string{"orbit/guide/cameras.json", "orbit/guide/mannequin.json"} {
		if raw, err := os.ReadFile(filepath.Join(charDir, rel)); err == nil {
			var doc map[string]any
			if json.Unmarshal(raw, &doc) == nil {
				jm, _ := doc["joints_m"].(map[string]any)
				if jm == nil {
					jm, _ = doc["joints"].(map[string]any)
				}
				if jm != nil {
					keys := make([]string, 0, len(jm))
					for k := range jm {
						keys = append(keys, k)
					}
					sort.Strings(keys)
					bonesOut := make([]map[string]any, 0, len(keys))
					for i, k := range keys {
						bonesOut = append(bonesOut, map[string]any{
							"index": i,
							"name":  k,
							"pivot": jm[k],
						})
					}
					resp["bones"] = bonesOut
					break
				}
			}
		}
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) runMannequinWorker(ctx context.Context, args ...string) ([]byte, error) {
	cmdArgs := append([]string{"-m", "puppet_studio.mannequin"}, args...)
	cmd := exec.CommandContext(ctx, s.Runner.Python, cmdArgs...)
	cmd.Dir = s.RepoRoot
	cmd.Env = append(os.Environ(), "PYTHONPATH="+filepath.Join(s.RepoRoot, "studio"))
	out, err := cmd.CombinedOutput()
	if err != nil {
		return out, fmt.Errorf("mannequin worker failed: %w: %s", err, strings.TrimSpace(string(out)))
	}
	return out, nil
}

func (s *Server) getMannequinPresets(ctx context.Context) map[string]any {
	s.presetsMu.Lock()
	defer s.presetsMu.Unlock()
	if s.presetsCache != nil {
		return s.presetsCache
	}
	fallback := map[string]any{
		"presets":   []any{},
		"templates": []any{},
	}
	cctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	out, err := s.runMannequinWorker(cctx, "presets")
	if err != nil {
		return fallback
	}
	var parsed map[string]any
	if err := json.Unmarshal(out, &parsed); err != nil {
		return fallback
	}
	s.presetsCache = parsed
	return parsed
}

func (s *Server) handleMannequinPresets(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, s.getMannequinPresets(r.Context()))
}

func (s *Server) mannequinResponse(ctx context.Context, charID, charDir string) map[string]any {
	mPath := filepath.Join(charDir, "orbit", "guide", "mannequin.json")
	gatePath := filepath.Join(charDir, "orbit", "guide", "mannequin_gate.json")
	checkPath := filepath.Join(charDir, "orbit", "guide", "mannequin_check.png")

	var doc any
	exists := false
	if raw, err := os.ReadFile(mPath); err == nil {
		var parsed map[string]any
		if json.Unmarshal(raw, &parsed) == nil {
			doc = parsed
			exists = true
		}
	}
	var gate any
	if raw, err := os.ReadFile(gatePath); err == nil {
		var parsed map[string]any
		if json.Unmarshal(raw, &parsed) == nil {
			gate = parsed
		}
	}
	checkURL := ""
	if info, err := os.Stat(checkPath); err == nil && !info.IsDir() {
		if rel, err := filepath.Rel(s.WorkspaceDir, checkPath); err == nil && !strings.HasPrefix(rel, "..") {
			checkURL = fmt.Sprintf("media/%s?v=%d", encodePathSegments(filepath.ToSlash(rel)), info.ModTime().UnixNano())
		}
	}
	hasScaffold := false
	for _, cand := range []string{"rig/scaffold.glb", "02-guide/scaffold/scaffold.glb", "orbit/vdtm/proxy.glb"} {
		if _, err := os.Stat(filepath.Join(charDir, filepath.FromSlash(cand))); err == nil {
			hasScaffold = true
			break
		}
	}
	presets := s.getMannequinPresets(ctx)
	return map[string]any{
		"char_id":      charID,
		"exists":       exists,
		"has_scaffold": hasScaffold,
		"mannequin":    doc,
		"gate":         gate,
		"check_url":    checkURL,
		"presets":      presets["presets"],
		"templates":    presets["templates"],
	}
}

func (s *Server) handleGetMannequin(w http.ResponseWriter, r *http.Request, charID, charDir string) {
	writeJSON(w, http.StatusOK, s.mannequinResponse(r.Context(), charID, charDir))
}

func (s *Server) handleSaveMannequin(w http.ResponseWriter, r *http.Request, charID, charDir string) {
	var body struct {
		Action       string         `json:"action"`
		Preset       string         `json:"preset"`
		Template     string         `json:"template"`
		FromScaffold bool           `json:"from_scaffold"`
		Pitch        *float64       `json:"pitch"`
		Hands        string         `json:"hands"`
		SpreadArms   *float64       `json:"spread_arms"`
		Mannequin    map[string]any `json:"mannequin"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<20)).Decode(&body); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON payload")
		return
	}

	cctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()

	if body.Mannequin != nil && body.Action != "build" {
		mPath := filepath.Join(charDir, "orbit", "guide", "mannequin.json")
		if err := os.MkdirAll(filepath.Dir(mPath), 0o755); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		raw, err := json.MarshalIndent(body.Mannequin, "", "  ")
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		raw = append(raw, '\n')
		if err := os.WriteFile(mPath, raw, 0o644); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		if _, err := s.runMannequinWorker(cctx, "gate", charDir); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
	} else {
		args := []string{"build", charDir}
		if body.FromScaffold {
			args = append(args, "--from-scaffold")
		} else if body.Template != "" {
			args = append(args, "--template", body.Template)
		} else if body.Preset != "" {
			args = append(args, "--preset", body.Preset)
		}
		if body.Pitch != nil {
			args = append(args, "--pitch", strconv.FormatFloat(*body.Pitch, 'f', 2, 64))
		}
		if body.Hands != "" {
			args = append(args, "--hands", body.Hands)
		}
		if body.SpreadArms != nil {
			args = append(args, "--spread-arms", strconv.FormatFloat(*body.SpreadArms, 'f', 2, 64))
		}
		if _, err := s.runMannequinWorker(cctx, args...); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
	}

	// Refresh unified pipeline.json so mannequin outputs + downstream staleness update immediately.
	var staleStages []string
	if m, err := pipeline.Adopt(charDir); err == nil {
		if st := m.Stages["mannequin"]; st != nil {
			st.FinishedAt = pipeline.NowISO()
		}
		pipeline.RefreshStaleness(charDir, m)
		for _, def := range pipeline.StagesForTracks(m.Tracks) {
			if st := m.Stages[def.ID]; st != nil && st.Stale {
				staleStages = append(staleStages, def.ID)
			}
		}
		_ = pipeline.Save(charDir, m)
	}

	resp := s.mannequinResponse(r.Context(), charID, charDir)
	resp["ok"] = true
	resp["stale_stages"] = staleStages
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) rustyHumanAvailable() bool {
	if s.RustyHumanDistDir == "" {
		return false
	}
	info, err := os.Stat(filepath.Join(s.RustyHumanDistDir, "index.html"))
	return err == nil && !info.IsDir()
}

func (s *Server) rustyHumanResponse(charID, charDir string) map[string]any {
	cfgPath := filepath.Join(charDir, "orbit", "rusty_human.json")
	var cfg map[string]any
	exists := false
	enabled := false
	if raw, err := os.ReadFile(cfgPath); err == nil {
		if json.Unmarshal(raw, &cfg) == nil && cfg != nil {
			exists = true
			if en, ok := cfg["enabled"].(bool); ok {
				enabled = en
			}
		}
	}
	return map[string]any{
		"char_id":    charID,
		"exists":     exists,
		"enabled":    enabled,
		"available":  s.rustyHumanAvailable(),
		"studio_url": "rusty-human/index.html",
		"config":     cfg,
	}
}

func (s *Server) handleGetRustyHuman(w http.ResponseWriter, _ *http.Request, charID, charDir string) {
	writeJSON(w, http.StatusOK, s.rustyHumanResponse(charID, charDir))
}

func (s *Server) handleSaveRustyHuman(w http.ResponseWriter, r *http.Request, charID, charDir string) {
	var body map[string]any
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<20)).Decode(&body); err != nil || body == nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON payload")
		return
	}

	cfgPath := filepath.Join(charDir, "orbit", "rusty_human.json")
	doc := map[string]any{
		"schema":            "puppet-rusty-human/1",
		"enabled":           true,
		"preset":            "mpfb-paladin",
		"quality":           "medium",
		"mannequin_surface": "mannequin",
		"proxy_surface":     "styled",
	}
	if raw, err := os.ReadFile(cfgPath); err == nil {
		var prev map[string]any
		if json.Unmarshal(raw, &prev) == nil && prev != nil {
			for k, v := range prev {
				doc[k] = v
			}
		}
	}
	for _, key := range []string{"enabled", "preset", "quality", "mannequin_surface", "proxy_surface", "surface_mode", "params", "pose"} {
		if v, ok := body[key]; ok {
			doc[key] = v
		}
	}
	doc["schema"] = "puppet-rusty-human/1"
	doc["updated_at"] = pipeline.NowISO()

	if err := os.MkdirAll(filepath.Dir(cfgPath), 0o755); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	raw, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	raw = append(raw, '\n')
	if err := os.WriteFile(cfgPath, raw, 0o644); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}

	if m, err := pipeline.Adopt(charDir); err == nil {
		pipeline.RefreshStaleness(charDir, m)
		_ = pipeline.Save(charDir, m)
	}

	resp := s.rustyHumanResponse(charID, charDir)
	resp["ok"] = true
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleRustyHumanStatic(w http.ResponseWriter, r *http.Request) {
	if !s.rustyHumanAvailable() {
		http.Error(w, "Rusty Human studio bundle not found. Run `pnpm build` inside experiments/rusty-human or set RUSTY_HUMAN_DIST.", http.StatusServiceUnavailable)
		return
	}
	rel := strings.TrimPrefix(r.URL.Path, "/rusty-human/")
	if rel == "" {
		rel = "index.html"
	}
	abs, ok := safeChild(s.RustyHumanDistDir, rel)
	if !ok {
		http.NotFound(w, r)
		return
	}
	if info, err := os.Stat(abs); err == nil && info.IsDir() {
		abs = filepath.Join(abs, "index.html")
	}
	serveFileWithHeaders(w, r, abs)
}

func (s *Server) handleVdtmList(w http.ResponseWriter, _ *http.Request) {
	type vdtmItem struct {
		ID        string  `json:"id"`
		Label     string  `json:"label"`
		Rel       string  `json:"rel"`
		File      string  `json:"file"`
		URL       string  `json:"url"`
		Bytes     int64   `json:"bytes"`
		SizeBytes int64   `json:"size_bytes"`
		SizeMB    float64 `json:"size_mb"`
	}
	type propItem struct {
		ID       string    `json:"id"`
		Label    string    `json:"label"`
		Socket   string    `json:"socket"`
		File     string    `json:"file"`
		URL      string    `json:"url"`
		Offset   []float64 `json:"offset,omitempty"`
		RotDeg   []float64 `json:"rot_deg,omitempty"`
		Scale    float64   `json:"scale,omitempty"`
		HandPose string    `json:"hand_pose,omitempty"`
	}
	var items []vdtmItem
	var props []propItem
	_ = filepath.WalkDir(s.WorkspaceDir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		name := d.Name()
		if d.IsDir() && strings.HasPrefix(name, ".") {
			return filepath.SkipDir
		}
		if d.IsDir() {
			return nil
		}
		low := strings.ToLower(name)
		rel, err := filepath.Rel(s.WorkspaceDir, path)
		if err != nil {
			return nil
		}
		slash := filepath.ToSlash(rel)
		if strings.HasSuffix(low, ".glb") {
			dirBase := filepath.Base(filepath.Dir(path))
			if dirBase == "props" || dirBase == "_props" {
				stem := strings.TrimSuffix(name, filepath.Ext(name))
				pi := propItem{
					ID:     stem,
					Label:  stem,
					Socket: "weapon_r",
					File:   slash,
					URL:    "api/vdtm/file/" + encodePathSegments(slash),
					Scale:  1.0,
				}
				metaPath := strings.TrimSuffix(path, filepath.Ext(path)) + ".prop.json"
				if raw, merr := os.ReadFile(metaPath); merr == nil {
					var m struct {
						Label    string    `json:"label"`
						Socket   string    `json:"socket"`
						Offset   []float64 `json:"offset"`
						RotDeg   []float64 `json:"rot_deg"`
						Scale    float64   `json:"scale"`
						HandPose string    `json:"hand_pose"`
					}
					if json.Unmarshal(raw, &m) == nil {
						if m.Label != "" {
							pi.Label = m.Label
						}
						if m.Socket != "" {
							pi.Socket = m.Socket
						}
						if len(m.Offset) == 3 {
							pi.Offset = m.Offset
						}
						if len(m.RotDeg) == 3 {
							pi.RotDeg = m.RotDeg
						}
						if m.Scale > 0 {
							pi.Scale = m.Scale
						}
						if m.HandPose != "" {
							pi.HandPose = m.HandPose
						}
					}
				}
				props = append(props, pi)
			}
			return nil
		}
		if !strings.HasSuffix(low, ".rvdtm") {
			return nil
		}
		info, _ := d.Info()
		var sz int64
		if info != nil {
			sz = info.Size()
		}
		label := strings.TrimSuffix(slash, ".rvdtm")
		items = append(items, vdtmItem{
			ID:        label,
			Label:     label,
			Rel:       slash,
			File:      slash,
			URL:       "api/vdtm/file/" + encodePathSegments(slash),
			Bytes:     sz,
			SizeBytes: sz,
			SizeMB:    float64(sz) / (1024.0 * 1024.0),
		})
		return nil
	})
	sort.Slice(items, func(i, j int) bool { return items[i].File < items[j].File })
	sort.Slice(props, func(i, j int) bool { return props[i].ID < props[j].ID })
	if props == nil {
		props = []propItem{}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"root":      s.WorkspaceDir,
		"workspace": s.WorkspaceDir,
		"items":     items,
		"assets":    items,
		"props":     props,
	})
}

func (s *Server) handleVdtmFile(w http.ResponseWriter, r *http.Request) {
	rel, _ := url.PathUnescape(strings.TrimPrefix(r.URL.Path, "/api/vdtm/file/"))
	abs, ok := safeChild(s.WorkspaceDir, rel)
	if !ok {
		http.NotFound(w, r)
		return
	}
	serveFileWithHeaders(w, r, abs)
}

func (s *Server) handleVendor(w http.ResponseWriter, r *http.Request) {
	rel, _ := url.PathUnescape(strings.TrimPrefix(r.URL.Path, "/vendor/"))
	pkgMap := map[string]string{
		"viggle-splat/": "@viggle/splat-engine/dist/",
		"playcanvas/":   "playcanvas/build/",
		"three/":        "three/",
		"spz-js/":       "spz-js/dist/",
	}
	var mapped string
	for prefix, target := range pkgMap {
		if strings.HasPrefix(rel, prefix) {
			mapped = target + strings.TrimPrefix(rel, prefix)
			break
		}
	}
	if mapped == "" {
		http.NotFound(w, r)
		return
	}
	roots := []string{}
	if env := os.Getenv("PUPPET_STUDIO_SPLAT_VENDOR"); env != "" {
		roots = append(roots, env)
	}
	roots = append(roots,
		filepath.Join(s.WebDir, "splat-viewer", "node_modules"),
		filepath.Join(s.RepoRoot, "node_modules"),
		"/home/agent/dev/asset-pipeline/src/AssetWorkbench.Web/web/node_modules",
	)
	for _, root := range roots {
		if abs, ok := safeChild(root, mapped); ok {
			if info, err := os.Stat(abs); err == nil && !info.IsDir() {
				serveFileWithHeaders(w, r, abs)
				return
			}
		}
	}
	http.NotFound(w, r)
}

func (s *Server) handleMedia(w http.ResponseWriter, r *http.Request) {
	rel, _ := url.PathUnescape(strings.TrimPrefix(r.URL.Path, "/media/"))
	abs, ok := safeChild(s.WorkspaceDir, rel)
	if !ok {
		http.NotFound(w, r)
		return
	}
	serveFileWithHeaders(w, r, abs)
}

func (s *Server) handleStatic(w http.ResponseWriter, r *http.Request) {
	rel := strings.TrimPrefix(r.URL.Path, "/")
	if rel == "" {
		rel = "index.html"
	}
	abs, ok := safeChild(s.WebDir, rel)
	if !ok {
		http.NotFound(w, r)
		return
	}
	if info, err := os.Stat(abs); err == nil && info.IsDir() {
		abs = filepath.Join(abs, "index.html")
	}
	serveFileWithHeaders(w, r, abs)
}

// ListenAndServe starts the HTTP server on addr (e.g. "127.0.0.1:7860").
func (s *Server) ListenAndServe(addr string) error {
	fmt.Printf("Puppet Studio (Go) serving %s at http://%s/\n", s.WorkspaceDir, addr)
	return http.ListenAndServe(addr, s)
}
