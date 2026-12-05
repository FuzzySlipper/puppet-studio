package pipeline

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

func readJSONMapOrFirst(path string) (map[string]any, bool) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, false
	}
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err == nil && obj != nil {
		return obj, true
	}
	var arr []map[string]any
	if err := json.Unmarshal(raw, &arr); err == nil && len(arr) > 0 && arr[0] != nil {
		return arr[0], true
	}
	return nil, false
}

func readJSONMap(path string) (map[string]any, bool) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, false
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, false
	}
	return out, true
}

func strVal(m map[string]any, keys ...string) string {
	for _, k := range keys {
		if v, ok := m[k]; ok {
			if s, ok := v.(string); ok && strings.TrimSpace(s) != "" {
				return strings.TrimSpace(s)
			}
		}
	}
	return ""
}

func floatVal(m map[string]any, key string) (float64, bool) {
	if m == nil {
		return 0, false
	}
	v, ok := m[key]
	if !ok {
		return 0, false
	}
	switch n := v.(type) {
	case float64:
		return n, true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	}
	return 0, false
}

func int64Val(m map[string]any, key string) (int64, bool) {
	f, ok := floatVal(m, key)
	if !ok {
		return 0, false
	}
	return int64(f), true
}

func makeArtifact(charDir, key, label, relOrAbs string, kind ArtifactKind) (Artifact, bool) {
	abs := ResolveArtifactPath(charDir, relOrAbs)
	dg, sz, exists := FileDigest(abs)
	if !exists {
		return Artifact{}, false
	}
	rel := relOrAbs
	if filepath.IsAbs(relOrAbs) {
		if r, err := filepath.Rel(charDir, relOrAbs); err == nil && !strings.HasPrefix(r, "..") {
			rel = filepath.ToSlash(r)
		}
	} else {
		rel = filepath.ToSlash(relOrAbs)
	}
	return Artifact{
		Key:    key,
		Label:  label,
		Path:   rel,
		Kind:   kind,
		SHA256: dg,
		Bytes:  sz,
		Exists: true,
	}, true
}

func fileMtimeISO(absPath string) string {
	info, err := os.Stat(absPath)
	if err != nil {
		return ""
	}
	return info.ModTime().UTC().Format(timeRFC3339)
}

const timeRFC3339 = "2006-01-02T15:04:05Z"

func firstExisting(charDir string, candidates ...string) string {
	for _, c := range candidates {
		abs := ResolveArtifactPath(charDir, c)
		if _, err := os.Stat(abs); err == nil {
			return c
		}
	}
	return ""
}

// Adopt inspects a character workspace directory on disk and synthesizes (or refreshes)
// a unified `pipeline.json` capturing VDTM and/or Splat provenance without duplicating files.
func Adopt(charDir string) (*Manifest, error) {
	absDir, err := filepath.Abs(charDir)
	if err != nil {
		return nil, err
	}
	info, err := os.Stat(absDir)
	if err != nil || !info.IsDir() {
		return nil, fmt.Errorf("character directory does not exist: %s", absDir)
	}

	// Preserve existing run history & recipe overrides if pipeline.json already exists.
	existing, _ := Load(absDir)

	now := NowISO()
	m := &Manifest{
		SchemaVersion: SchemaVersion,
		ID:            filepath.Base(absDir),
		Name:          filepath.Base(absDir),
		CreatedAt:     now,
		UpdatedAt:     now,
		Recipe:        map[string]any{},
		Stages:        map[string]*StageState{},
	}
	if existing != nil {
		if existing.CreatedAt != "" {
			m.CreatedAt = existing.CreatedAt
		}
		if existing.Name != "" {
			m.Name = existing.Name
		}
		if existing.Recipe != nil {
			for k, v := range existing.Recipe {
				m.Recipe[k] = v
			}
		}
	}

	hasSplat := false
	hasVDTM := false

	// Detect existing splat_pipeline.json OR rusty-dagger bound splat character layout
	splatDoc, hasSplatFile := readJSONMap(filepath.Join(absDir, "splat_pipeline.json"))
	if hasSplatFile {
		hasSplat = true
		if id := strVal(splatDoc, "id"); id != "" {
			m.ID = id
		}
		if rec, ok := splatDoc["recipe"].(map[string]any); ok {
			for k, v := range rec {
				m.Recipe[k] = v
			}
		}
	}
	npcDoc, hasDaggerNpc := readJSONMap(filepath.Join(absDir, "00-brief", "npc.json"))
	daggerCharDoc, hasDaggerChar := readJSONMap(filepath.Join(absDir, "character.json"))
	isDaggerSplat := hasDaggerNpc || (hasDaggerChar && strVal(daggerCharDoc, "recipe") == "bound-scaffold") ||
		firstExisting(absDir, "02-guide/scaffold/scaffold.glb", "09-game/bound/final", "09-game/bound/playable/character.json") != ""
	if isDaggerSplat {
		hasSplat = true
	}

	// Detect VDTM indicators
	if firstExisting(absDir,
		"orbit/vdtm/proxy.glb",
		"orbit/bank/manifest.json",
		"orbit/guide/guide.json",
		"build/vdtm.rvdtm",
		"orbit/vdtm/vdtm.rvdtm",
		"generation.json",
	) != "" {
		hasVDTM = true
	}
	if !hasVDTM && !hasSplat {
		hasVDTM = true
	}

	tracks := []Track{TrackShared}
	if hasVDTM {
		tracks = append(tracks, TrackVDTM)
	}
	if hasSplat {
		tracks = append(tracks, TrackSplat)
	}
	m.Tracks = tracks
	switch {
	case hasVDTM && hasSplat:
		m.Kind = "hybrid-character"
	case hasSplat:
		m.Kind = "splat-character"
	default:
		m.Kind = "vdtm-character"
	}

	// Initialize empty stage states for all active tracks
	for _, def := range StagesForTracks(m.Tracks) {
		st := &StageState{Status: StatusPending, Metrics: map[string]any{}, Args: map[string]any{}}
		if existing != nil {
			if prev, ok := existing.Stages[def.ID]; ok && prev != nil {
				st.History = prev.History
				st.Notes = prev.Notes
			}
		}
		m.Stages[def.ID] = st
	}

	// --- Stage 1: Concept (generation.json, character.json, orbit/prompt.txt) ---
	conceptSt := m.Stages["concept"]
	if gen, ok := readJSONMap(filepath.Join(absDir, "generation.json")); ok {
		if n := strVal(gen, "name"); n != "" {
			m.Name = n
		}
		if tpl, ok := gen["template"].(map[string]any); ok {
			m.Concept.Template = strVal(tpl, "id")
		}
		if sty, ok := gen["style"].(map[string]any); ok {
			m.Concept.Style = strVal(sty, "id")
			m.Concept.Model = strVal(sty, "unet")
		}
		// Extract prompt & seed from top-level or rounds[]
		m.Concept.Prompt = strVal(gen, "prompt", "subject")
		m.Concept.NegativePrompt = strVal(gen, "negative_prompt", "negative")
		if s, ok := int64Val(gen, "seed"); ok {
			m.Concept.Seed = &s
		}
		if rounds, ok := gen["rounds"].([]any); ok && len(rounds) > 0 {
			if last, ok := rounds[len(rounds)-1].(map[string]any); ok {
				if m.Concept.Prompt == "" {
					m.Concept.Prompt = strVal(last, "prompt", "subject")
				}
				if m.Concept.NegativePrompt == "" {
					m.Concept.NegativePrompt = strVal(last, "negative_prompt")
				}
				if picked, ok := int64Val(last, "picked_seed"); ok {
					m.Concept.Seed = &picked
				}
			}
		}
		if art, ok := makeArtifact(absDir, "generation_json", "Generation Manifest", "generation.json", ArtifactJSON); ok {
			conceptSt.Outputs = append(conceptSt.Outputs, art)
			conceptSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, "generation.json"))
		}
		conceptSt.Status = StatusDone
		if m.Concept.Style != "" {
			conceptSt.Args["style"] = m.Concept.Style
		}
		if m.Concept.Template != "" {
			conceptSt.Args["template"] = m.Concept.Template
		}
		if m.Concept.Model != "" {
			conceptSt.Args["model"] = m.Concept.Model
		}
		if m.Concept.Seed != nil {
			conceptSt.Args["seed"] = *m.Concept.Seed
		}
	}
	if promptBytes, err := os.ReadFile(filepath.Join(absDir, "orbit/prompt.txt")); err == nil {
		if m.Concept.Prompt == "" {
			m.Concept.Prompt = strings.TrimSpace(string(promptBytes))
		}
		if art, ok := makeArtifact(absDir, "orbit_prompt", "Orbit Prompt", "orbit/prompt.txt", ArtifactText); ok {
			conceptSt.Outputs = append(conceptSt.Outputs, art)
			if conceptSt.Status == StatusPending {
				conceptSt.Status = StatusDone
				conceptSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, "orbit/prompt.txt"))
			}
		}
	}
	if charDoc, ok := readJSONMap(filepath.Join(absDir, "character.json")); ok {
		if art, ok := makeArtifact(absDir, "character_json", "Character Spec", "character.json", ArtifactJSON); ok {
			conceptSt.Outputs = append(conceptSt.Outputs, art)
		}
		if n := strVal(charDoc, "name"); n != "" && m.Name == m.ID {
			m.Name = n
		}
	}

	// --- Stage 2: Reference (source painting, drafts, mannequin) ---
	refSt := m.Stages["reference"]
	for _, spec := range []struct {
		key, label, path string
		kind             ArtifactKind
	}{
		{"source", "Source Painting", "source.png", ArtifactImage},
		{"mannequin", "Mannequin Painted Over", "mannequin.png", ArtifactImage},
		{"mannequin_depth", "Qwen Pose-Lock Depth Map", "mannequin_depth.png", ArtifactImage},
		{"reference_check", "Painting vs Mannequin Check", "reference_check.png", ArtifactImage},
	} {
		if art, ok := makeArtifact(absDir, spec.key, spec.label, spec.path, spec.kind); ok {
			refSt.Outputs = append(refSt.Outputs, art)
			refSt.Status = StatusDone
			if mt := fileMtimeISO(filepath.Join(absDir, spec.path)); mt > refSt.FinishedAt {
				refSt.FinishedAt = mt
			}
		}
	}
	if cands, err := filepath.Glob(filepath.Join(absDir, "candidates", "seed-*.png")); err == nil {
		sort.Strings(cands)
		for i, p := range cands {
			if i >= 4 {
				break
			}
			rel, _ := filepath.Rel(absDir, p)
			if art, ok := makeArtifact(absDir, fmt.Sprintf("candidate_%d", i+1), filepath.Base(p), rel, ArtifactImage); ok {
				refSt.Outputs = append(refSt.Outputs, art)
				refSt.Status = StatusDone
			}
		}
		if len(cands) > 0 {
			refSt.Metrics["candidates"] = len(cands)
		}
	}
	// Legacy fallback: only treat orbit/guide/ref_front.png as the reference stage output
	// if no source.png / candidates exist (otherwise orbit-guide owns ref_front.png and
	// updating it would make stage 3 'mannequin' appear stale behind stage 2 'reference').
	if refSt.Status == StatusPending {
		if art, ok := makeArtifact(absDir, "ref_front", "Front Reference", "orbit/guide/ref_front.png", ArtifactImage); ok {
			refSt.Outputs = append(refSt.Outputs, art)
			refSt.Status = StatusDone
			refSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, "orbit/guide/ref_front.png"))
		}
	}

	// --- Stage 3: Mannequin & Framing (orbit/guide/mannequin.json + gate sheet) ---
	manSt := m.Stages["mannequin"]
	if mdoc, ok := readJSONMap(filepath.Join(absDir, "orbit/guide/mannequin.json")); ok {
		manSt.Status = StatusDone
		manSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, "orbit/guide/mannequin.json"))
		if arch := strVal(mdoc, "archetype"); arch != "" {
			manSt.Args["archetype"] = arch
			manSt.Metrics["archetype"] = arch
			if m.Concept.Rig == "" {
				m.Concept.Rig = arch
			}
		}
		if src := strVal(mdoc, "source"); src != "" {
			manSt.Args["source"] = src
		}
		if h := strVal(mdoc, "hands"); h != "" {
			manSt.Args["hands"] = h
		}
		if fr, ok := mdoc["framing"].(map[string]any); ok {
			if pitch, ok := floatVal(fr, "pitch_deg"); ok {
				manSt.Metrics["pitch_deg"] = pitch
			}
			if fill, ok := floatVal(fr, "fill_frac"); ok {
				manSt.Args["fill_frac"] = fill
			}
		}
		if prims, ok := mdoc["primitives"].([]any); ok {
			manSt.Metrics["extra_primitives"] = len(prims)
		}
		if art, ok := makeArtifact(absDir, "mannequin_json", "Mannequin Spec", "orbit/guide/mannequin.json", ArtifactJSON); ok {
			manSt.Outputs = append(manSt.Outputs, art)
		}
	}
	if mgdoc, ok := readJSONMap(filepath.Join(absDir, "orbit/guide/mannequin_gate.json")); ok {
		if g := strVal(mgdoc, "gate"); g != "" {
			manSt.Gate = g
			if g == "warn" {
				manSt.Status = StatusWarn
			} else if g == "pass" && manSt.Status == StatusPending {
				manSt.Status = StatusDone
			}
		}
		for _, k := range []string{"figure_height_m", "ortho_scale", "pitch_deg", "fill_y_pct", "fill_x_pct", "clipped_pixels", "arm_torso_clearance_cm", "symmetry_error_cm", "primitive_count", "extra_primitives"} {
			if v, ok := floatVal(mgdoc, k); ok {
				manSt.Metrics[k] = v
			}
		}
		if art, ok := makeArtifact(absDir, "mannequin_gate", "Framing Gate Report", "orbit/guide/mannequin_gate.json", ArtifactReport); ok {
			manSt.Outputs = append(manSt.Outputs, art)
		}
	}
	if art, ok := makeArtifact(absDir, "mannequin_check", "Mannequin & Depth Framing Sheet", "orbit/guide/mannequin_check.png", ArtifactContactSheet); ok {
		manSt.Outputs = append(manSt.Outputs, art)
		if manSt.Status == StatusPending {
			manSt.Status = StatusDone
		}
	}

	// Optional per-character Rusty Human integration (`orbit/rusty_human.json`)
	rhRel := "orbit/rusty_human.json"
	rhAbs := filepath.Join(absDir, filepath.FromSlash(rhRel))
	rhEnabled := false
	var rhDoc map[string]any
	if doc, ok := readJSONMap(rhAbs); ok {
		rhDoc = doc
		if en, ok := doc["enabled"].(bool); ok {
			rhEnabled = en
		}
		m.Recipe["rusty_human_enabled"] = rhEnabled
	}
	if rhEnabled && rhDoc != nil {
		manSt.Args["source"] = "rusty-human"
		if preset := strVal(rhDoc, "preset"); preset != "" {
			manSt.Args["preset"] = preset
			manSt.Metrics["preset"] = preset
		}
		if surf := strVal(rhDoc, "mannequin_surface"); surf != "" {
			manSt.Args["surface"] = surf
		}
		if art, ok := makeArtifact(absDir, "rusty_human_json", "Rusty Human Config", rhRel, ArtifactJSON); ok {
			manSt.Outputs = append(manSt.Outputs, art)
			if manSt.Status == StatusPending {
				manSt.Status = StatusDone
				manSt.FinishedAt = fileMtimeISO(rhAbs)
			}
		}
		if art, ok := makeArtifact(absDir, "source_fit_check", "Portrait vs Rusty Human Fit", "orbit/vdtm/source_fit_check.png", ArtifactContactSheet); ok {
			manSt.Outputs = append(manSt.Outputs, art)
		}
	}

	// --- Stage 4: Orbit Guide ---
	guideSt := m.Stages["orbit-guide"]
	if gdoc, ok := readJSONMap(filepath.Join(absDir, "orbit/guide/guide.json")); ok {
		guideSt.Status = StatusDone
		guideSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, "orbit/guide/guide.json"))
		if rig := strVal(gdoc, "rig", "rig_kind"); rig != "" {
			m.Concept.Rig = rig
			guideSt.Args["rig"] = rig
		}
		if frames, ok := int64Val(gdoc, "frames"); ok {
			guideSt.Metrics["frames"] = frames
		}
		if pitch, ok := floatVal(gdoc, "pitch_deg"); ok {
			guideSt.Metrics["pitch_deg"] = pitch
		}
		if art, ok := makeArtifact(absDir, "guide_json", "Guide Metadata", "orbit/guide/guide.json", ArtifactJSON); ok {
			guideSt.Outputs = append(guideSt.Outputs, art)
		}
	}
	for _, spec := range []struct {
		key, label, path string
		kind             ArtifactKind
	}{
		{"guide_check", "Guide Framing Sheet", "orbit/guide/guide_check.png", ArtifactContactSheet},
		{"ref_front", "Front Reference", "orbit/guide/ref_front.png", ArtifactImage},
		{"shaded_mp4", "Shaded Guide Video", "orbit/guide/shaded.mp4", ArtifactVideo},
		{"depth_mp4", "Depth Guide Video", "orbit/guide/depth.mp4", ArtifactVideo},
		{"cameras_json", "Guide Cameras", "orbit/guide/cameras.json", ArtifactJSON},
	} {
		if art, ok := makeArtifact(absDir, spec.key, spec.label, spec.path, spec.kind); ok {
			guideSt.Outputs = append(guideSt.Outputs, art)
			guideSt.Status = StatusDone
		}
	}
	if rhEnabled && rhDoc != nil {
		guideSt.Args["source"] = "rusty-human"
		if surf := strVal(rhDoc, "mannequin_surface"); surf != "" {
			guideSt.Args["surface"] = surf
		}
	}

	// --- Stage 4: Orbit Bank ---
	bankSt := m.Stages["orbit-bank"]
	if rdoc, ok := readJSONMap(filepath.Join(absDir, "orbit/run.json")); ok {
		bankSt.Status = StatusDone
		bankSt.Host = strVal(rdoc, "host")
		if secs, ok := floatVal(rdoc, "seconds"); ok {
			bankSt.DurationS = secs
		}
		if frames, ok := int64Val(rdoc, "frames"); ok {
			bankSt.Metrics["raw_frames"] = frames
		}
		if sz, ok := int64Val(rdoc, "size"); ok {
			bankSt.Args["size"] = sz
		}
		if seed, ok := int64Val(rdoc, "seed"); ok {
			bankSt.Args["seed"] = seed
		}
		if p := strVal(rdoc, "prompt"); p != "" && m.Concept.Prompt == "" {
			m.Concept.Prompt = p
		}
		if art, ok := makeArtifact(absDir, "run_json", "Orbit Run Metadata", "orbit/run.json", ArtifactJSON); ok {
			bankSt.Outputs = append(bankSt.Outputs, art)
			bankSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, "orbit/run.json"))
		}
	}
	if bdoc, ok := readJSONMap(filepath.Join(absDir, "orbit/bank/manifest.json")); ok {
		bankSt.Status = StatusDone
		if frames, ok := bdoc["frames"].([]any); ok {
			bankSt.Metrics["views"] = len(frames)
		}
		if rig := strVal(bdoc, "rig"); rig != "" && m.Concept.Rig == "" {
			m.Concept.Rig = rig
		}
		if art, ok := makeArtifact(absDir, "bank_manifest", "Orbit Bank Manifest", "orbit/bank/manifest.json", ArtifactJSON); ok {
			bankSt.Outputs = append(bankSt.Outputs, art)
			if mt := fileMtimeISO(filepath.Join(absDir, "orbit/bank/manifest.json")); mt > bankSt.FinishedAt {
				bankSt.FinishedAt = mt
			}
		}
	}
	for _, spec := range []struct {
		key, label, path string
		kind             ArtifactKind
	}{
		{"orbit_views", "Orbit Views Sheet", "orbit_views.png", ArtifactContactSheet},
		{"orbit_8dir", "8-Dir Orbit Sheet", "orbit/orbit_8dir_raw.png", ArtifactContactSheet},
		{"seg_check", "Cutout & Part Check", "orbit/bank/seg_check.png", ArtifactContactSheet},
	} {
		if art, ok := makeArtifact(absDir, spec.key, spec.label, spec.path, spec.kind); ok {
			bankSt.Outputs = append(bankSt.Outputs, art)
			bankSt.Status = StatusDone
		}
	}
	if cuts, err := filepath.Glob(filepath.Join(absDir, "orbit/bank/cutouts", "*.png")); err == nil && len(cuts) > 0 {
		bankSt.Metrics["cutouts"] = len(cuts)
		sort.Strings(cuts)
		// Surface 4 cardinal cutout thumbnails (front, right, back, left) so raw cutouts are inspectable.
		step := max(1, len(cuts)/4)
		for idx, ci := 0, 0; ci < len(cuts) && idx < 4; ci, idx = ci+step, idx+1 {
			rel, _ := filepath.Rel(absDir, cuts[ci])
			if art, ok := makeArtifact(absDir, fmt.Sprintf("cutout_%d", idx), filepath.Base(cuts[ci]), rel, ArtifactImage); ok {
				bankSt.Outputs = append(bankSt.Outputs, art)
			}
		}
	}

	// --- Stage 5: Proxy Mesh ---
	proxySt := m.Stages["proxy-mesh"]
	if pdoc, ok := readJSONMap(filepath.Join(absDir, "orbit/vdtm/proxy.json")); ok {
		proxySt.Status = StatusDone
		proxySt.Host = strVal(pdoc, "host")
		if secs, ok := floatVal(pdoc, "mesh_seconds"); ok {
			proxySt.DurationS = secs
		}
		if vd, ok := floatVal(pdoc, "voxel_div"); ok {
			proxySt.Args["voxel_div"] = vd
			proxySt.Metrics["voxel_div"] = vd
		} else {
			proxySt.Metrics["voxel_div"] = 96.0 // legacy default before h/160
		}
		if th, ok := floatVal(pdoc, "thicken"); ok {
			proxySt.Args["thicken"] = th
			proxySt.Metrics["thicken"] = th
		}
		// A second pass repainted the orbit on the proxy's own shape (`proxy-mesh -- --refine`).
		if rdoc, ok := readJSONMap(filepath.Join(absDir, "orbit/refine.json")); ok {
			proxySt.Metrics["refined"] = true
			if before, ok := floatVal(rdoc, "fit_before"); ok {
				proxySt.Metrics["fit_before_refine"] = before
			}
		}
		if rig := strVal(pdoc, "rig"); rig != "" {
			m.Concept.Rig = rig
			proxySt.Args["rig"] = rig
		}
		if art, ok := makeArtifact(absDir, "proxy_json", "Proxy Build Metadata", "orbit/vdtm/proxy.json", ArtifactJSON); ok {
			proxySt.Outputs = append(proxySt.Outputs, art)
			proxySt.FinishedAt = fileMtimeISO(filepath.Join(absDir, "orbit/vdtm/proxy.json"))
		}
	}
	if adoc, ok := readJSONMap(filepath.Join(absDir, "orbit/vdtm/aligned_mesh.json")); ok {
		if iou, ok := floatVal(adoc, "mean_iou"); ok {
			proxySt.Metrics["mean_iou"] = iou
			if iou >= 0.72 {
				proxySt.Gate = "pass"
			} else {
				proxySt.Gate = "warn"
			}
		}
		if art, ok := makeArtifact(absDir, "aligned_mesh_json", "Silhouette Alignment", "orbit/vdtm/aligned_mesh.json", ArtifactJSON); ok {
			proxySt.Outputs = append(proxySt.Outputs, art)
		}
		if fiou, ok := floatVal(adoc, "front_source_iou"); ok {
			proxySt.Metrics["front_source_iou"] = fiou
		}
	}
	for _, spec := range []struct {
		key, label, path string
		kind             ArtifactKind
	}{
		{"source_fit_check", "Portrait vs Proxy Fit", "orbit/vdtm/source_fit_check.png", ArtifactContactSheet},
		{"parametric_fit_check", "Multi-View Silhouette Fit", "orbit/vdtm/parametric_fit_check.png", ArtifactContactSheet},
		{"mv_front", "Conditioned Front", "orbit/vdtm/mv_front.png", ArtifactImage},
		{"mv_right", "Conditioned Right", "orbit/vdtm/mv_right.png", ArtifactImage},
		{"mv_back", "Conditioned Back", "orbit/vdtm/mv_back.png", ArtifactImage},
		{"mv_left", "Conditioned Left", "orbit/vdtm/mv_left.png", ArtifactImage},
		{"proxy_glb", "Aligned Proxy Mesh (.glb)", "orbit/vdtm/proxy.glb", ArtifactMesh},
		{"proxy_raw_glb", "Raw Mesher Output (.glb)", "orbit/vdtm/proxy_raw.glb", ArtifactMesh},
	} {
		if art, ok := makeArtifact(absDir, spec.key, spec.label, spec.path, spec.kind); ok {
			proxySt.Outputs = append(proxySt.Outputs, art)
			proxySt.Status = StatusDone
		}
	}
	if rhEnabled && rhDoc != nil {
		proxySt.Args["source"] = "rusty-human"
		if preset := strVal(rhDoc, "preset"); preset != "" {
			proxySt.Args["preset"] = preset
		}
		if q := strVal(rhDoc, "quality"); q != "" {
			proxySt.Args["quality"] = q
		}
		if surf := strVal(rhDoc, "proxy_surface"); surf != "" {
			proxySt.Args["surface"] = surf
		}
		if art, ok := makeArtifact(absDir, "rusty_human_json", "Rusty Human Config", rhRel, ArtifactJSON); ok {
			proxySt.Outputs = append(proxySt.Outputs, art)
			if proxySt.Status == StatusPending {
				proxySt.Status = StatusDone
				proxySt.FinishedAt = fileMtimeISO(rhAbs)
			}
		}
	}

	// --- Stage 6: Rig & Cloth ---
	rigSt := m.Stages["rig"]
	if cdoc, ok := readJSONMap(filepath.Join(absDir, "orbit/vdtm/cloth.json")); ok {
		if pcs, ok := cdoc["pieces"].([]any); ok {
			var pieces []string
			for _, p := range pcs {
				if s, ok := p.(string); ok {
					pieces = append(pieces, s)
				} else if pm, ok := p.(map[string]any); ok {
					if t := strVal(pm, "type"); t != "" {
						pieces = append(pieces, t)
					}
				}
			}
			m.Concept.Cloth = pieces
			rigSt.Args["cloth"] = pieces
			rigSt.Metrics["cloth_pieces"] = len(pieces)
		}
		if art, ok := makeArtifact(absDir, "cloth_json", "Cloth Configuration", "orbit/vdtm/cloth.json", ArtifactJSON); ok {
			rigSt.Outputs = append(rigSt.Outputs, art)
			rigSt.Status = StatusDone
			rigSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, "orbit/vdtm/cloth.json"))
		}
	}
	if art, ok := makeArtifact(absDir, "fitted_joints", "Mesh-Fitted Skeleton Joints", "orbit/vdtm/fitted_joints.json", ArtifactJSON); ok {
		rigSt.Outputs = append(rigSt.Outputs, art)
	}
	if m.Concept.Rig == "" {
		m.Concept.Rig = "humanoid"
	}
	rigSt.Args["rig"] = m.Concept.Rig
	if proxySt.Status == StatusDone && rigSt.Status == StatusPending && hasVDTM {
		// VDTM computes Laplacian skinning directly from proxy.glb + rig layout.
		rigSt.Status = StatusDone
		rigSt.FinishedAt = proxySt.FinishedAt
	}

	// --- VDTM Track Stages (7a vdtm-pack, 8a vdtm-export) ---
	if hasVDTM {
		packSt := m.Stages["vdtm-pack"]
		rvdtmRel := firstExisting(absDir,
			"build/vdtm.rvdtm",
			"orbit/vdtm/vdtm.rvdtm",
			"vdtm.rvdtm",
		)
		if rvdtmRel != "" {
			if art, ok := makeArtifact(absDir, "rvdtm", "Portable VDTM Asset (.rvdtm)", rvdtmRel, ArtifactRvdtm); ok {
				packSt.Outputs = append(packSt.Outputs, art)
				packSt.Status = StatusDone
				packSt.FinishedAt = fileMtimeISO(ResolveArtifactPath(absDir, rvdtmRel))
			}
		}
		if art, ok := makeArtifact(absDir, "vdtm_frames", "VDTM Preview Strip", "vdtm_frames.png", ArtifactContactSheet); ok {
			packSt.Outputs = append(packSt.Outputs, art)
		}
		repRel := firstExisting(absDir, "orbit/vdtm/report.json", "vdtm_report.json", "build/vdtm_report.json")
		if repRel != "" {
			if rep, ok := readJSONMapOrFirst(ResolveArtifactPath(absDir, repRel)); ok {
				if art, ok := makeArtifact(absDir, "vdtm_report", "VDTM Quality Report", repRel, ArtifactReport); ok {
					packSt.Outputs = append(packSt.Outputs, art)
					rigSt.Outputs = append(rigSt.Outputs, art)
				}
				extractVDTMReportMetrics(rep, rigSt.Metrics, packSt.Metrics, proxySt.Metrics)
				if iou, ok := floatVal(proxySt.Metrics, "mean_iou"); ok && iou >= 0.72 {
					proxySt.Gate = "pass"
				}
			}
		}

		expSt := m.Stages["vdtm-export"]
		if glbs, err := filepath.Glob(filepath.Join(absDir, "export", "*.vdtm.glb")); err == nil && len(glbs) > 0 {
			for _, g := range glbs {
				rel, _ := filepath.Rel(absDir, g)
				if art, ok := makeArtifact(absDir, "vdtm_glb", filepath.Base(g), rel, ArtifactMesh); ok {
					expSt.Outputs = append(expSt.Outputs, art)
					expSt.Status = StatusDone
					expSt.FinishedAt = fileMtimeISO(g)
				}
				base := strings.TrimSuffix(g, ".glb")
				for _, extra := range []struct {
					key, label, path string
					kind             ArtifactKind
				}{
					{"vdtm_desc", filepath.Base(base), base, ArtifactJSON},
					{"vdtm_color", filepath.Base(base + "_color.png"), base + "_color.png", ArtifactContactSheet},
					{"vdtm_depth", filepath.Base(base + "_depth.png"), base + "_depth.png", ArtifactContactSheet},
					{"vdtm_fallback", filepath.Base(base + "_fallback.png"), base + "_fallback.png", ArtifactImage},
				} {
					if erel, err := filepath.Rel(absDir, extra.path); err == nil {
						if art, ok := makeArtifact(absDir, extra.key, extra.label, erel, extra.kind); ok {
							expSt.Outputs = append(expSt.Outputs, art)
						}
					}
				}
			}
		}
	}

	// --- Splat Track Import (from splat_pipeline.json and/or rusty-dagger dagger-characters layout) ---
	if hasSplat && splatDoc != nil {
		importSplatStages(absDir, splatDoc, m)
	}
	if isDaggerSplat {
		importDaggerSplatStages(absDir, npcDoc, daggerCharDoc, m)
	}

	// Compute initial input hashes for done stages (preserving existing hashes when present)
	for _, def := range StagesForTracks(m.Tracks) {
		st := m.Stages[def.ID]
		if existing != nil {
			if prev, ok := existing.Stages[def.ID]; ok && prev != nil {
				if len(st.Command) == 0 {
					st.Command = prev.Command
				}
				if st.LogPath == "" {
					st.LogPath = prev.LogPath
				}
				if prev.InputHash != "" {
					st.InputHash = prev.InputHash
				}
			}
		}
		if st.InputHash == "" && (st.Status == StatusDone || st.Status == StatusWarn) {
			st.InputHash = ComputeStageInputHash(m, def.ID)
		}
	}

	RefreshStaleness(absDir, m)
	return m, nil
}

func extractVDTMReportMetrics(rep map[string]any, rigMetrics, packMetrics, proxyMetrics map[string]any) {
	if fit, ok := rep["fit"].(map[string]any); ok {
		if iou, ok := floatVal(fit, "align_iou"); ok {
			proxyMetrics["mean_iou"] = iou
		} else if iou, ok := floatVal(fit, "mean_iou"); ok {
			proxyMetrics["mean_iou"] = iou
		}
		if va, ok := fit["views_agree"].(map[string]any); ok {
			if m, ok := floatVal(va, "mean"); ok {
				proxyMetrics["views_agree"] = m
			}
		}
		if perf, ok := fit["perforation"].(map[string]any); ok {
			if mh, ok := floatVal(perf, "holes_mean"); ok {
				proxyMetrics["perforation_holes"] = mh
			} else if mh, ok := floatVal(perf, "mean_holes"); ok {
				proxyMetrics["perforation_holes"] = mh
			}
		}
	}
	if cov, ok := rep["coverage"].(map[string]any); ok {
		if u, ok := floatVal(cov, "unseen_area"); ok {
			packMetrics["unseen_area_pct"] = float64(int(u*10000+0.5)) / 100.0
		}
	}
	if ov, ok := rep["own_view"].(map[string]any); ok {
		if mae, ok := floatVal(ov, "mae"); ok {
			packMetrics["own_view_mae"] = mae
		}
	}
	recordStretch := func(clip string, cd map[string]any) {
		zones, ok := cd["zones"].(map[string]any)
		if !ok {
			return
		}
		all, ok := zones["all"].(map[string]any)
		if !ok {
			return
		}
		if sm, ok := floatVal(all, "stretched_max"); ok {
			v := float64(int(sm*10000+0.5)) / 100.0
			packMetrics[clip+"_stretch_pct"] = v
			rigMetrics[clip+"_stretch_pct"] = v
		}
		if fm, ok := floatVal(all, "flipped_max"); ok {
			v := float64(int(fm*10000+0.5)) / 100.0
			packMetrics[clip+"_inside_out_pct"] = v
			rigMetrics[clip+"_inside_out_pct"] = v
		}
	}
	switch st := rep["stretch"].(type) {
	case map[string]any:
		for _, clip := range []string{"walk", "attack"} {
			if cd, ok := st[clip].(map[string]any); ok {
				recordStretch(clip, cd)
			}
		}
	case []any:
		for _, entry := range st {
			if cd, ok := entry.(map[string]any); ok {
				if clip := strVal(cd, "clip"); clip != "" {
					recordStretch(clip, cd)
				}
			}
		}
	}
}

func importSplatStages(absDir string, splatDoc map[string]any, m *Manifest) {
	stages, ok := splatDoc["stages"].(map[string]any)
	if !ok {
		return
	}
	mapping := map[string]string{
		"source": "proxy-mesh",
		"rig":    "rig",
		"prep":   "splat-prep",
		"bake":   "splat-bake",
		"export": "splat-export",
	}
	for oldKey, newKey := range mapping {
		raw, ok := stages[oldKey].(map[string]any)
		if !ok {
			continue
		}
		st, ok := m.Stages[newKey]
		if !ok {
			continue
		}
		if s := strVal(raw, "status"); s != "" {
			st.Status = StageStatus(s)
		}
		if h := strVal(raw, "host"); h != "" {
			st.Host = h
		}
		if t := strVal(raw, "started_at"); t != "" {
			st.StartedAt = t
		}
		if t := strVal(raw, "finished_at"); t != "" {
			st.FinishedAt = t
		}
		if secs, ok := floatVal(raw, "seconds"); ok {
			st.DurationS = secs
		}
		if e := strVal(raw, "error"); e != "" {
			st.Error = e
		}
		if mets, ok := raw["metrics"].(map[string]any); ok {
			for mk, mv := range mets {
				st.Metrics[mk] = mv
			}
			if gp, ok := mets["gate_passed"].(bool); ok {
				if gp {
					st.Gate = "pass"
				} else {
					st.Gate = "warn"
				}
			}
		}
		if arts, ok := raw["artifacts"].(map[string]any); ok {
			keys := make([]string, 0, len(arts))
			for ak := range arts {
				keys = append(keys, ak)
			}
			sort.Strings(keys)
			for _, ak := range keys {
				ap, ok := arts[ak].(string)
				if !ok || ap == "" {
					continue
				}
				if art, ok := makeArtifact(absDir, ak, ak, ap, inferArtifactKind(ap)); ok {
					st.Outputs = append(st.Outputs, art)
				}
			}
		}
	}
}

func inferArtifactKind(p string) ArtifactKind {
	low := strings.ToLower(p)
	switch {
	case strings.HasSuffix(low, ".png") || strings.HasSuffix(low, ".jpg") || strings.HasSuffix(low, ".webp"):
		if strings.Contains(low, "sheet") || strings.Contains(low, "check") || strings.Contains(low, "gate") {
			return ArtifactContactSheet
		}
		return ArtifactImage
	case strings.HasSuffix(low, ".mp4") || strings.HasSuffix(low, ".webm"):
		return ArtifactVideo
	case strings.HasSuffix(low, ".rvdtm"):
		return ArtifactRvdtm
	case strings.HasSuffix(low, ".spz") || strings.HasSuffix(low, ".ply") || strings.HasSuffix(low, "splat.npz"):
		return ArtifactSplat
	case strings.HasSuffix(low, ".glb") || strings.HasSuffix(low, ".gltf"):
		return ArtifactMesh
	case strings.HasSuffix(low, ".json"):
		if strings.Contains(low, "report") || strings.Contains(low, "score") {
			return ArtifactReport
		}
		return ArtifactJSON
	case strings.HasSuffix(low, ".txt") || strings.HasSuffix(low, ".log") || strings.HasSuffix(low, ".md"):
		return ArtifactText
	default:
		return ArtifactFile
	}
}
