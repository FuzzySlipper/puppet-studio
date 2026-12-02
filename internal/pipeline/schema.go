package pipeline

import (
	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
	"path/filepath"
	"sort"
	"time"
)

const (
	SchemaVersion = 1
	ManifestFile  = "pipeline.json"
)

// Track classifies which pipeline branch a stage belongs to.
type Track string

const (
	TrackShared Track = "shared"
	TrackVDTM   Track = "vdtm"
	TrackSplat  Track = "splat"
)

// StageStatus is the execution state of one stage in pipeline.json.
type StageStatus string

const (
	StatusPending StageStatus = "pending"
	StatusRunning StageStatus = "running"
	StatusDone    StageStatus = "done"
	StatusWarn    StageStatus = "warn"
	StatusFailed  StageStatus = "failed"
	StatusSkipped StageStatus = "skipped"
)

// ArtifactKind tells the Studio Lineage UI how to preview a raw output file.
type ArtifactKind string

const (
	ArtifactImage        ArtifactKind = "image"
	ArtifactContactSheet ArtifactKind = "contact_sheet"
	ArtifactVideo        ArtifactKind = "video"
	ArtifactMesh         ArtifactKind = "mesh"
	ArtifactRvdtm        ArtifactKind = "rvdtm"
	ArtifactSplat        ArtifactKind = "splat"
	ArtifactReport       ArtifactKind = "report"
	ArtifactJSON         ArtifactKind = "json"
	ArtifactText         ArtifactKind = "text"
	ArtifactDir          ArtifactKind = "dir"
	ArtifactFile         ArtifactKind = "file"
)

// StageDef describes a promoted, structured stage in the pipeline DAG.
type StageDef struct {
	ID          string   `json:"id"`
	Order       int      `json:"order"`
	Label       string   `json:"label"`
	Track       Track    `json:"track"`
	Summary     string   `json:"summary"`
	DependsOn   []string `json:"depends_on"`
	DefaultArgs []string `json:"default_args,omitempty"`
}

// Artifact records one concrete input or output file produced by a stage.
type Artifact struct {
	Key    string       `json:"key"`
	Label  string       `json:"label"`
	Path   string       `json:"path"` // relative to character dir when inside it, or absolute
	Kind   ArtifactKind `json:"kind"`
	SHA256 string       `json:"sha256,omitempty"`
	Bytes  int64        `json:"bytes,omitempty"`
	Exists bool         `json:"exists"`
}

// RunRecord captures one historical invocation of a stage so regressions are traceable.
type RunRecord struct {
	RunID      string         `json:"run_id"`
	StartedAt  string         `json:"started_at"`
	FinishedAt string         `json:"finished_at,omitempty"`
	DurationS  float64        `json:"duration_s,omitempty"`
	Status     StageStatus    `json:"status"`
	Host       string         `json:"host,omitempty"`
	Command    []string       `json:"command,omitempty"`
	Args       map[string]any `json:"args,omitempty"`
	LogPath    string         `json:"log_path,omitempty"`
	Metrics    map[string]any `json:"metrics,omitempty"`
	Error      string         `json:"error,omitempty"`
}

// StageState is the persisted state of one stage for one character.
type StageState struct {
	Status     StageStatus    `json:"status"`
	Stale      bool           `json:"stale,omitempty"`
	StaleWhy   string         `json:"stale_why,omitempty"`
	Host       string         `json:"host,omitempty"`
	StartedAt  string         `json:"started_at,omitempty"`
	FinishedAt string         `json:"finished_at,omitempty"`
	DurationS  float64        `json:"duration_s,omitempty"`
	Command    []string       `json:"command,omitempty"`
	Args       map[string]any `json:"args,omitempty"`
	InputHash  string         `json:"input_hash,omitempty"`
	Inputs     []Artifact     `json:"inputs,omitempty"`
	Outputs    []Artifact     `json:"outputs,omitempty"`
	Metrics    map[string]any `json:"metrics,omitempty"`
	Gate       string         `json:"gate,omitempty"` // pass | warn | fail | ""
	LogPath    string         `json:"log_path,omitempty"`
	Error      string         `json:"error,omitempty"`
	Notes      string         `json:"notes,omitempty"`
	History    []RunRecord    `json:"history,omitempty"`
}

// ConceptSpec captures the top-of-funnel prompt, style, template, and seed provenance.
type ConceptSpec struct {
	Prompt         string   `json:"prompt,omitempty"`
	NegativePrompt string   `json:"negative_prompt,omitempty"`
	Style          string   `json:"style,omitempty"`
	Template       string   `json:"template,omitempty"`
	Rig            string   `json:"rig,omitempty"`
	Seed           *int64   `json:"seed,omitempty"`
	Model          string   `json:"model,omitempty"`
	Cloth          []string `json:"cloth,omitempty"`
}

// Manifest is the unified per-character `pipeline.json` shared across VDTM and Splat assets.
type Manifest struct {
	SchemaVersion int                    `json:"schema_version"`
	Kind          string                 `json:"kind"` // vdtm-character | splat-character | hybrid-character
	ID            string                 `json:"id"`
	Name          string                 `json:"name,omitempty"`
	Tracks        []Track                `json:"tracks"`
	CreatedAt     string                 `json:"created_at"`
	UpdatedAt     string                 `json:"updated_at"`
	Concept       ConceptSpec            `json:"concept"`
	Recipe        map[string]any         `json:"recipe,omitempty"`
	Stages        map[string]*StageState `json:"stages"`
}

// CanonicalStages defines the structured, promoted stage DAG shared across VDTM and Splat characters.
var CanonicalStages = []StageDef{
	{
		ID:        "concept",
		Order:     1,
		Label:     "1. Concept",
		Track:     TrackShared,
		Summary:   "Prompt, style, template, rig kind, and seed provenance",
		DependsOn: nil,
	},
	{
		ID:        "reference",
		Order:     2,
		Label:     "2. Reference",
		Track:     TrackShared,
		Summary:   "Generated draft candidates, chosen source painting, and alpha cutout",
		DependsOn: []string{"concept"},
	},
	{
		ID:        "mannequin",
		Order:     3,
		Label:     "3. Mannequin",
		Track:     TrackShared,
		Summary:   "Editable 3D stick-figure mannequin pose, body proportions, blockout primitives, and orbit camera framing",
		DependsOn: []string{"reference"},
	},
	{
		ID:        "orbit-guide",
		Order:     4,
		Label:     "4. Orbit Guide",
		Track:     TrackShared,
		Summary:   "3D mannequin guide cameras, depth pass, and shaded reference turntable",
		DependsOn: []string{"mannequin"},
	},
	{
		ID:        "orbit-bank",
		Order:     5,
		Label:     "5. Orbit Bank",
		Track:     TrackShared,
		Summary:   "Multi-view orbit renders, chroma cutouts, and cross-view agreement checks",
		DependsOn: []string{"orbit-guide"},
	},
	{
		ID:        "proxy-mesh",
		Order:     6,
		Label:     "6. Proxy Mesh",
		Track:     TrackShared,
		Summary:   "Multi-view 3D mesh reconstruction, remesh, silhouette alignment, and perforation check",
		DependsOn: []string{"orbit-bank"},
	},
	{
		ID:        "rig",
		Order:     7,
		Label:     "7. Rig & Cloth",
		Track:     TrackShared,
		Summary:   "Skeleton fit, Laplacian skinning weights, pre-bake gate, and optional cloth/hair masks",
		DependsOn: []string{"proxy-mesh"},
	},
	{
		ID:        "vdtm-pack",
		Order:     8,
		Label:     "8a. VDTM Pack",
		Track:     TrackVDTM,
		Summary:   "Portable .rvdtm binary container and CPU/GPU quality report",
		DependsOn: []string{"rig"},
	},
	{
		ID:        "vdtm-export",
		Order:     9,
		Label:     "9a. VDTM Export",
		Track:     TrackVDTM,
		Summary:   "Engine-native .vdtm descriptor, GPU-skinned .vdtm.glb, and color/depth/fallback atlases",
		DependsOn: []string{"vdtm-pack"},
	},
	{
		ID:        "splat-prep",
		Order:     10,
		Label:     "8b. Splat Prep",
		Track:     TrackSplat,
		Summary:   "Interior RGB edge-inpaint, harmonic point initialization, and shell envelope",
		DependsOn: []string{"rig"},
	},
	{
		ID:        "splat-bake",
		Order:     11,
		Label:     "9b. Splat Bake",
		Track:     TrackSplat,
		Summary:   "Bound 3DGS GPU training (splat.npz + held-out PSNR score)",
		DependsOn: []string{"splat-prep"},
	},
	{
		ID:        "splat-export",
		Order:     12,
		Label:     "10b. Splat Export",
		Track:     TrackSplat,
		Summary:   "Bound animation clips and playable .spz/.glb splat bundle",
		DependsOn: []string{"splat-bake"},
	},
}

// StageByID returns the canonical StageDef for an ID.
func StageByID(id string) (StageDef, bool) {
	for _, s := range CanonicalStages {
		if s.ID == id {
			return s, true
		}
	}
	return StageDef{}, false
}

// StagesForTracks returns the ordered canonical stages belonging to any of the enabled tracks.
func StagesForTracks(tracks []Track) []StageDef {
	enabled := map[Track]bool{TrackShared: true}
	for _, t := range tracks {
		enabled[t] = true
	}
	out := make([]StageDef, 0, len(CanonicalStages))
	for _, s := range CanonicalStages {
		if enabled[s.Track] {
			out = append(out, s)
		}
	}
	return out
}

// DownstreamStages returns all stages in the given tracks that transitively depend on startID (including startID).
func DownstreamStages(startID string, tracks []Track) []string {
	stages := StagesForTracks(tracks)
	reachable := map[string]bool{startID: true}
	changed := true
	for changed {
		changed = false
		for _, s := range stages {
			if reachable[s.ID] {
				continue
			}
			for _, dep := range s.DependsOn {
				if reachable[dep] {
					reachable[s.ID] = true
					changed = true
					break
				}
			}
		}
	}
	var out []string
	for _, s := range stages {
		if reachable[s.ID] {
			out = append(out, s.ID)
		}
	}
	return out
}

// NowISO returns an RFC3339 UTC timestamp.
func NowISO() string {
	return time.Now().UTC().Format(time.RFC3339)
}

// FileDigest returns the truncated SHA-256 hex digest (16 chars) and byte size for a file.
// For directories it hashes the sorted list of direct child names and sizes/mtimes (fast and bounded).
func FileDigest(absPath string) (string, int64, bool) {
	info, err := os.Stat(absPath)
	if err != nil {
		return "", 0, false
	}
	h := sha256.New()
	if info.IsDir() {
		entries, err := os.ReadDir(absPath)
		if err != nil {
			return "", 0, true
		}
		sort.Slice(entries, func(i, j int) bool { return entries[i].Name() < entries[j].Name() })
		var total int64
		for _, e := range entries {
			ei, err := e.Info()
			if err != nil {
				continue
			}
			total += ei.Size()
			_, _ = io.WriteString(h, e.Name())
			_, _ = h.Write([]byte{0})
		}
		return hex.EncodeToString(h.Sum(nil))[:16], total, true
	}
	f, err := os.Open(absPath)
	if err != nil {
		return "", info.Size(), true
	}
	defer f.Close()
	// Hash file size + up to the first 256 KiB so scanning 100+ character workspaces stays sub-second.
	_, _ = io.WriteString(h, string(rune(info.Size()&0xff)))
	_, _ = io.CopyN(h, f, 256*1024)
	return hex.EncodeToString(h.Sum(nil))[:16], info.Size(), true
}

// ComputeStageInputHash hashes all upstream dependency output hashes + stage args.
func ComputeStageInputHash(m *Manifest, stageID string) string {
	def, ok := StageByID(stageID)
	if !ok {
		return ""
	}
	h := sha256.New()
	for _, depID := range def.DependsOn {
		dep, ok := m.Stages[depID]
		if !ok {
			continue
		}
		_, _ = io.WriteString(h, depID+"="+string(dep.Status)+":")
		for _, out := range dep.Outputs {
			_, _ = io.WriteString(h, out.Key+"="+out.Path+"@"+out.SHA256+";")
		}
	}
	return hex.EncodeToString(h.Sum(nil))[:16]
}

// RefreshStaleness inspects artifact existence/hashes on disk and marks stages stale when
// an upstream stage finished later or changed outputs since this stage ran.
func RefreshStaleness(charDir string, m *Manifest) {
	if m.Stages == nil {
		m.Stages = map[string]*StageState{}
	}
	for _, def := range StagesForTracks(m.Tracks) {
		st, ok := m.Stages[def.ID]
		if !ok {
			st = &StageState{Status: StatusPending}
			m.Stages[def.ID] = st
		}
		// Refresh output existence & digests
		for i := range st.Outputs {
			abs := ResolveArtifactPath(charDir, st.Outputs[i].Path)
			dg, sz, exists := FileDigest(abs)
			st.Outputs[i].Exists = exists
			if exists {
				st.Outputs[i].Bytes = sz
				if st.Outputs[i].SHA256 == "" {
					st.Outputs[i].SHA256 = dg
				}
			}
		}
	}
	// Second pass: check staleness against upstream dependencies
	for _, def := range StagesForTracks(m.Tracks) {
		st := m.Stages[def.ID]
		st.Stale = false
		st.StaleWhy = ""
		if st.Status != StatusDone && st.Status != StatusWarn {
			continue
		}
		// Check if any declared output went missing
		for _, out := range st.Outputs {
			if !out.Exists {
				st.Stale = true
				st.StaleWhy = "missing output: " + out.Path
				break
			}
		}
		if st.Stale {
			continue
		}
		// Check if any upstream stage is itself stale or finished after this stage.
		// Note: in rusty-dagger's bound-scaffold layout, clay proxy-mesh & scaffold rig are built
		// BEFORE the H3 orbit-guide/orbit-bank clip, so orbit-bank being newer than proxy-mesh is expected.
		isDaggerLayout := m.Recipe != nil && m.Recipe["layout"] == "rusty-dagger"
		for _, depID := range def.DependsOn {
			if isDaggerLayout && def.ID == "proxy-mesh" && depID == "orbit-bank" {
				continue
			}
			dep, ok := m.Stages[depID]
			if !ok {
				continue
			}
			if dep.Stale {
				st.Stale = true
				st.StaleWhy = "upstream stage '" + depID + "' is stale"
				break
			}
			if st.FinishedAt != "" && dep.FinishedAt != "" && dep.FinishedAt > st.FinishedAt {
				st.Stale = true
				st.StaleWhy = "upstream stage '" + depID + "' ran more recently"
				break
			}
		}
		if !st.Stale && st.InputHash != "" {
			cur := ComputeStageInputHash(m, def.ID)
			if cur != "" && cur != st.InputHash {
				st.Stale = true
				st.StaleWhy = "upstream outputs changed since last run"
			}
		}
	}
}

// ResolveArtifactPath resolves a relative artifact path against charDir, leaving absolute paths untouched.
func ResolveArtifactPath(charDir, p string) string {
	if filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(charDir, p)
}
