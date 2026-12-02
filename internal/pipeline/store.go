package pipeline

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Load reads `<charDir>/pipeline.json`.
func Load(charDir string) (*Manifest, error) {
	path := filepath.Join(charDir, ManifestFile)
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m Manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	if m.Stages == nil {
		m.Stages = map[string]*StageState{}
	}
	if m.Recipe == nil {
		m.Recipe = map[string]any{}
	}
	return &m, nil
}

// Save atomically writes `<charDir>/pipeline.json`.
func Save(charDir string, m *Manifest) error {
	if err := os.MkdirAll(charDir, 0o755); err != nil {
		return err
	}
	m.UpdatedAt = NowISO()
	raw, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	path := filepath.Join(charDir, ManifestFile)
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// AssetSummary is a lightweight card summary for the Studio sidebar / `puppet list`.
type AssetSummary struct {
	ID            string         `json:"id"`
	Name          string         `json:"name"`
	Kind          string         `json:"kind"`
	Dir           string         `json:"dir"`
	Tracks        []Track        `json:"tracks"`
	Rig           string         `json:"rig,omitempty"`
	Cloth         []string       `json:"cloth,omitempty"`
	HasManifest   bool           `json:"has_manifest"`
	ThumbnailPath string         `json:"thumbnail_path,omitempty"`
	RvdtmPath     string         `json:"rvdtm_path,omitempty"`
	StageCounts   map[string]int `json:"stage_counts"`
	StaleCount    int            `json:"stale_count"`
	UpdatedAt     string         `json:"updated_at,omitempty"`
}

// IsCharacterDir reports whether dir looks like a VDTM, Splat, or unified character workspace.
func IsCharacterDir(dir string) bool {
	markers := []string{
		ManifestFile,
		"splat_pipeline.json",
		"00-brief/npc.json",
		"generation.json",
		"character.json",
		"orbit/bank/manifest.json",
		"orbit/vdtm/proxy.glb",
		"orbit/guide/guide.json",
		"build/vdtm.rvdtm",
	}
	for _, mk := range markers {
		if _, err := os.Stat(filepath.Join(dir, mk)); err == nil {
			return true
		}
	}
	return false
}

// DiscoverWorkspace finds all character directories directly under workspaceDir (or workspaceDir itself
// if it is already a single character folder) and returns sorted summaries.
func DiscoverWorkspace(workspaceDir string) ([]AssetSummary, error) {
	absRoot, err := filepath.Abs(workspaceDir)
	if err != nil {
		return nil, err
	}
	var dirs []string
	if IsCharacterDir(absRoot) {
		dirs = append(dirs, absRoot)
	} else {
		entries, err := os.ReadDir(absRoot)
		if err != nil {
			return nil, err
		}
		for _, e := range entries {
			if !e.IsDir() || strings.HasPrefix(e.Name(), ".") {
				continue
			}
			cand := filepath.Join(absRoot, e.Name())
			if IsCharacterDir(cand) {
				dirs = append(dirs, cand)
			}
		}
	}
	sort.Strings(dirs)
	out := make([]AssetSummary, 0, len(dirs))
	for _, d := range dirs {
		var m *Manifest
		hasManifest := false
		if loaded, err := Load(d); err == nil {
			m = loaded
			hasManifest = true
			RefreshStaleness(d, m)
		} else if adopted, err := Adopt(d); err == nil {
			m = adopted
		} else {
			continue
		}
		out = append(out, Summarize(absRoot, d, m, hasManifest))
	}
	return out, nil
}

// Summarize builds an AssetSummary for one character manifest.
func Summarize(wsRoot, charDir string, m *Manifest, hasManifest bool) AssetSummary {
	counts := map[string]int{"done": 0, "warn": 0, "failed": 0, "running": 0, "pending": 0}
	staleCount := 0
	var thumb, rvdtm string

	for _, def := range StagesForTracks(m.Tracks) {
		st := m.Stages[def.ID]
		if st == nil {
			counts["pending"]++
			continue
		}
		counts[string(st.Status)]++
		if st.Stale {
			staleCount++
		}
		for _, art := range st.Outputs {
			if !art.Exists {
				continue
			}
			if art.Kind == ArtifactRvdtm && rvdtm == "" {
				rvdtm = relToRoot(wsRoot, ResolveArtifactPath(charDir, art.Path))
			}
			if thumb == "" && (art.Key == "source" || art.Key == "front_approved" || art.Key == "ref_front" || art.Key == "mv_front" || art.Key == "rig_gate" || art.Key == "orbit_views") {
				thumb = relToRoot(wsRoot, ResolveArtifactPath(charDir, art.Path))
			}
		}
	}
	if thumb == "" {
		// Fallback to any image output
		for _, def := range StagesForTracks(m.Tracks) {
			if st := m.Stages[def.ID]; st != nil {
				for _, art := range st.Outputs {
					if art.Exists && (art.Kind == ArtifactImage || art.Kind == ArtifactContactSheet) {
						thumb = relToRoot(wsRoot, ResolveArtifactPath(charDir, art.Path))
						break
					}
				}
			}
			if thumb != "" {
				break
			}
		}
	}

	return AssetSummary{
		ID:            m.ID,
		Name:          m.Name,
		Kind:          m.Kind,
		Dir:           relToRoot(wsRoot, charDir),
		Tracks:        m.Tracks,
		Rig:           m.Concept.Rig,
		Cloth:         m.Concept.Cloth,
		HasManifest:   hasManifest,
		ThumbnailPath: thumb,
		RvdtmPath:     rvdtm,
		StageCounts:   counts,
		StaleCount:    staleCount,
		UpdatedAt:     m.UpdatedAt,
	}
}

func relToRoot(root, abs string) string {
	if r, err := filepath.Rel(root, abs); err == nil && !strings.HasPrefix(r, "..") {
		return filepath.ToSlash(r)
	}
	return filepath.ToSlash(abs)
}
