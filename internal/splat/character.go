package splat

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// NpcConfig mirrors rusty-dagger's `00-brief/npc.json` settings with canonical defaults.
type NpcConfig struct {
	Name         string         `json:"name,omitempty"`
	CMS          string         `json:"cms,omitempty"`
	CMSURL       string         `json:"cms_url,omitempty"`
	Walker       bool           `json:"walker,omitempty"`
	Creature     string         `json:"creature,omitempty"`
	FrontOnly    bool           `json:"front_only,omitempty"`
	Side         string         `json:"side,omitempty"`
	Sides        []string       `json:"sides,omitempty"`
	SideGuide    bool           `json:"side_guide,omitempty"`
	Size         int            `json:"size,omitempty"`
	FitHeight    int            `json:"fit_height,omitempty"`
	Sizes        []int          `json:"sizes,omitempty"`
	Mesher       string         `json:"mesher,omitempty"`
	Rigger       string         `json:"rigger,omitempty"`
	Cutter       string         `json:"cutter,omitempty"`
	BakeTo       string         `json:"bake_to,omitempty"`
	CPUHost      string         `json:"cpu_host,omitempty"`
	GPUHost      string         `json:"gpu_host,omitempty"`
	Backdrop     string         `json:"backdrop,omitempty"`
	Skirt        bool           `json:"skirt,omitempty"`
	SkirtBones   int            `json:"skirt_bones,omitempty"`
	RigidProp    string         `json:"rigid_prop,omitempty"`
	ClipsDir     string         `json:"clips_dir,omitempty"`
	NoRings      bool           `json:"no_rings,omitempty"`
	CoreTris     *int           `json:"core_tris,omitempty"`
	UseMannequin *bool          `json:"use_mannequin,omitempty"` // default true for non-creatures
	Raw          map[string]any `json:"-"`
}

// ArchetypeClass returns "creature", "walker", or "static".
func (c NpcConfig) ArchetypeClass() string {
	if c.Creature != "" {
		return "creature"
	}
	if c.Walker {
		return "walker"
	}
	return "static"
}

// RunID converts a Dagger character folder ID into its bake run ID (npc-467 -> 467, creature-021 -> c021).
func RunID(charID string) string {
	if strings.HasPrefix(charID, "npc-") {
		return strings.TrimPrefix(charID, "npc-")
	}
	if strings.HasPrefix(charID, "creature-") {
		return "c" + strings.TrimPrefix(charID, "creature-")
	}
	return charID
}

// LoadNpcConfig reads `<charDir>/00-brief/npc.json` and merges canonical defaults.
func LoadNpcConfig(charDir string) NpcConfig {
	cfg := NpcConfig{
		CMSURL:    "http://192.168.1.10:8784",
		Size:      1920,
		FitHeight: 1675,
		Sizes:     []int{32000},
		Mesher:    "meshy",
		BakeTo:    "r1data",
		CPUHost:   "den-m5",
		GPUHost:   "gpu-lab",
		Raw:       map[string]any{},
	}
	p := filepath.Join(charDir, "00-brief", "npc.json")
	raw, err := os.ReadFile(p)
	if err != nil {
		return cfg
	}
	_ = json.Unmarshal(raw, &cfg.Raw)
	_ = json.Unmarshal(raw, &cfg)
	if cfg.Walker && cfg.Raw["sizes"] == nil {
		cfg.Sizes = []int{16000}
	}
	if cfg.Size == 0 {
		cfg.Size = 1920
	}
	if cfg.FitHeight == 0 {
		cfg.FitHeight = 1675
	}
	if len(cfg.Sizes) == 0 {
		if cfg.Walker {
			cfg.Sizes = []int{16000}
		} else {
			cfg.Sizes = []int{32000}
		}
	}
	if cfg.CPUHost == "" {
		cfg.CPUHost = "den-m5"
	}
	if cfg.GPUHost == "" {
		cfg.GPUHost = "gpu-lab"
	}
	return cfg
}

// StepStatus captures disk verification for one splat pipeline step.
type StepStatus struct {
	ID     string   `json:"id"`
	Kind   ToolKind `json:"kind"`
	Label  string   `json:"label"`
	Done   bool     `json:"done"`
	Output string   `json:"output"`
	Note   string   `json:"note,omitempty"`
}

// StatusReport is the structured result of `puppet splat status <char-dir>`.
type StatusReport struct {
	ID             string       `json:"id"`
	RunID          string       `json:"run_id"`
	CharDir        string       `json:"char_dir"`
	Class          string       `json:"class"` // static | walker | creature
	IsDaggerLayout bool         `json:"is_dagger_layout"`
	Config         NpcConfig    `json:"config"`
	HasMannequin   bool         `json:"has_mannequin"`
	MannequinGate  string       `json:"mannequin_gate,omitempty"`
	NextNormalStep string       `json:"next_normal_step,omitempty"`
	Shipped        bool         `json:"shipped"`
	Steps          []StepStatus `json:"steps"`
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// InspectStatus checks every normal and optional splat step on disk in native Go.
func InspectStatus(charDir string) (*StatusReport, error) {
	abs, err := filepath.Abs(charDir)
	if err != nil {
		return nil, err
	}
	if info, err := os.Stat(abs); err != nil || !info.IsDir() {
		return nil, fmt.Errorf("character directory does not exist: %s", abs)
	}
	id := filepath.Base(abs)
	rid := RunID(id)
	cfg := LoadNpcConfig(abs)
	isDagger := fileExists(filepath.Join(abs, "00-brief")) || fileExists(filepath.Join(abs, "character.json"))
	kDir := filepath.Join(abs, "work", rid, "A")
	sizeStr := fmt.Sprintf("%d", cfg.Size)
	primaryK := cfg.Sizes[0] / 1000

	// Check mannequin gate if present
	hasMannequin := fileExists(filepath.Join(abs, "orbit", "guide", "mannequin.json"))
	manGate := ""
	if raw, err := os.ReadFile(filepath.Join(abs, "orbit", "guide", "mannequin_gate.json")); err == nil {
		var g map[string]any
		if json.Unmarshal(raw, &g) == nil {
			if s, ok := g["gate"].(string); ok {
				manGate = s
			}
		}
	}

	// Check guide output (either Studio mannequin guide or legacy dagger Blender guide)
	daggerGuideDir := filepath.Join(abs, "02-guide", "wip", "orbit-guide", sizeStr)
	studioGuideJSON := filepath.Join(abs, "orbit", "guide", "guide.json")
	guidePath := filepath.ToSlash(filepath.Join("02-guide", "wip", "orbit-guide", sizeStr))
	guideDone := fileExists(filepath.Join(daggerGuideDir, "stick-L11", "shaded.mp4")) || fileExists(daggerGuideDir)
	guideNote := ""
	if fileExists(studioGuideJSON) {
		guideDone = true
		guideNote = "studio mannequin guide"
		if !fileExists(filepath.Join(daggerGuideDir, "stick-L11", "shaded.mp4")) {
			guidePath = "orbit/guide/guide.json"
		}
	}

	// Check walker tidy output
	skirtSuffix := ""
	if cfg.Skirt {
		skirtSuffix = "-skirt"
	}
	walkCand1 := filepath.Join(kDir, "bound", "sizes", fmt.Sprintf("%dk-graft%s-tidy", primaryK, skirtSuffix), "splat.npz")
	walkCand2 := filepath.Join(kDir, "bound", "sizes", fmt.Sprintf("%dk-face-share-cleaned%s-tidy", primaryK, skirtSuffix), "splat.npz")
	walkDone := fileExists(walkCand1) || fileExists(walkCand2)
	walkOut := relSlash(abs, walkCand2)
	if fileExists(walkCand1) {
		walkOut = relSlash(abs, walkCand1)
	}

	// Check rig output (dagger layout or standalone studio layout)
	rigPath := filepath.Join(abs, "02-guide", "scaffold", "scaffold.glb")
	if !fileExists(rigPath) && fileExists(filepath.Join(abs, "rig", "scaffold.glb")) {
		rigPath = filepath.Join(abs, "rig", "scaffold.glb")
	}

	type checkDef struct {
		id    string
		kind  ToolKind
		label string
		path  string
		done  bool
		note  string
		skip  bool
	}
	creature := cfg.ArchetypeClass() == "creature"
	finalGLB := filepath.Join(abs, "09-game/bound/final", id+".glb")
	// A character guided before the Studio mannequin existed needs none: its Blender guide stands (Patch 2026-12-02: the
	// mannequin is the new standard for new characters).
	manDone, manNote := hasMannequin, manGate
	if !hasMannequin && guideDone {
		manDone, manNote = true, "not needed: guided by the legacy Blender guide"
	}
	// The non-humanoid creature route's outputs sit in work/cNNN/A/bound-ROUTE/ (one per rig tried).
	shippedRoute := "" // 09-game's bound_final.route: the rig the shipped creature was filed from
	if raw, err := os.ReadFile(filepath.Join(abs, "character.json")); err == nil {
		var cj struct {
			Stages map[string]struct {
				BoundFinal struct {
					Route string `json:"route"`
				} `json:"bound_final"`
			} `json:"stages"`
		}
		if json.Unmarshal(raw, &cj) == nil {
			shippedRoute = cj.Stages["09-game"].BoundFinal.Route
		}
	}
	anyRoute := func(rel string) (string, bool) {
		if shippedRoute != "" && fileExists(filepath.Join(kDir, "bound-"+shippedRoute, rel)) {
			return relSlash(abs, filepath.Join(kDir, "bound-"+shippedRoute, rel)), true
		}
		m, _ := filepath.Glob(filepath.Join(kDir, "bound-*", rel))
		if len(m) == 0 {
			return relSlash(abs, filepath.Join(kDir, "bound-ROUTE", rel)), false
		}
		return relSlash(abs, m[len(m)-1]), true
	}
	hybPath := filepath.Join(HybridOutRoot(), id+"-hyb.glb")
	hybDone, hybNote := fileExists(hybPath), ""
	if hybDone {
		if hi, err := os.Stat(hybPath); err == nil {
			if fi, err := os.Stat(finalGLB); err == nil && hi.ModTime().Before(fi.ModTime()) {
				hybDone, hybNote = false, "stale: older than the shipped final, rebuild it"
			}
		}
	}
	var checks []checkDef
	if creature {
		rigOut, rigDone := anyRoute("rig.glb")
		bindOut, bindDone := anyRoute("binding.npz")
		playOut, playDone := anyRoute("playable/character.json")
		meshOut := "02-guide/wip/mesh-clay/model.glb"
		meshDone := fileExists(filepath.Join(abs, meshOut))
		if !meshDone && fileExists(filepath.Join(abs, "02-guide/wip/mesh-tripo/model.glb")) {
			meshOut, meshDone = "02-guide/wip/mesh-tripo/model.glb", true
		}
		checks = []checkDef{
			{"init", KindNormal, "Init Brief & Concepts", "01-concept/approved/front.png", fileExists(filepath.Join(abs, "01-concept/approved/front.png")), "", false},
			{"keys", KindNormal, "Cutouts & Keyframes", "01-concept/wip/keys-1920/front.png", fileExists(filepath.Join(abs, "01-concept/wip/keys-1920/front.png")), "", false},
			{"clay", KindNormal, "Clay Turnaround Views", "02-guide/wip/clay/front.png", fileExists(filepath.Join(abs, "02-guide/wip/clay/front.png")), "", false},
			{"mesh", KindNormal, "Clay Proxy Mesh", meshOut, meshDone, "", false},
			{"guide", KindNormal, "Orbit Guide Videos", guidePath, guideDone, "the clay mesh as the figure", false},
			{"clip", KindNormal, "H3 REF2VA Orbit Clip", relSlash(abs, filepath.Join(kDir, "guided", "stick-"+sizeStr, "review.mp4")), fileExists(filepath.Join(kDir, "guided", "stick-"+sizeStr, "review.mp4")) || fileExists(filepath.Join(kDir, "guided", "stick-"+sizeStr, "frames")), "", false},
			{"bake", KindNormal, "Orbit Cutouts, Cams & r1 Data", relSlash(abs, filepath.Join(kDir, "bake", "r1-data", "views.json")), fileExists(filepath.Join(kDir, "bake", "r1-data", "views.json")), "", false},
			{"r1", KindNormal, "Free Round-1 Fit", relSlash(abs, filepath.Join(kDir, "bake", "r1", "splat.npz")), fileExists(filepath.Join(kDir, "bake", "r1", "splat.npz")), "the creature's body", false},
			{"creature-rig", KindNormal, "Creature Rig", rigOut, rigDone, "", false},
			{"creature-motion", KindNormal, "Creature Motion", playOut, playDone, "the walking clip goes into the playable's scaffold.glb", false},
			{"creature-bind", KindNormal, "Fit & Bind Round 1", bindOut, bindDone, "", false},
			{"creature-playable", KindNormal, "Creature Playable & Publish", playOut, playDone, "", false},
			{"ship", KindNormal, "Ship Engine GLB & CMS Link", relSlash(abs, finalGLB), fileExists(finalGLB), "", false},
			{"csize", KindOptional, "Distil Creature Runtime Size", "09-game/bound/final/creature_size.json", fileExists(filepath.Join(abs, "09-game/bound/final/creature_size.json")), "", false},
			{"hybrid", KindOptional, "Hybrid Base Mesh (experiment)", hybPath, hybDone, hybNote, !fileExists(finalGLB)},
		}
	} else {
		checks = []checkDef{
			{"init", KindNormal, "Init Brief & Concepts", "01-concept/approved/front.png", fileExists(filepath.Join(abs, "01-concept/approved/front.png")), "", false},
			{"keys", KindNormal, "Cutouts & Keyframes", "01-concept/wip/keys-1920/front.png", fileExists(filepath.Join(abs, "01-concept/wip/keys-1920/front.png")), "", false},
			{"clay", KindNormal, "Clay Turnaround Views", "02-guide/wip/clay/front.png", fileExists(filepath.Join(abs, "02-guide/wip/clay/front.png")), "", false},
			{"mesh", KindNormal, "Clay Proxy Mesh", "02-guide/wip/mesh-clay/model.glb", fileExists(filepath.Join(abs, "02-guide/wip/mesh-clay/model.glb")), "", false},
			{"rig", KindNormal, "Scaffold Rig", relSlash(abs, rigPath), fileExists(rigPath), "", false},
			{"mannequin", KindNormal, "3D Mannequin & Framing", "orbit/guide/mannequin.json", manDone, manNote, false},
			{"guide", KindNormal, "Orbit Guide Videos", guidePath, guideDone, guideNote, false},
			{"clip", KindNormal, "H3 REF2VA Orbit Clip", relSlash(abs, filepath.Join(kDir, "guided", "stick-"+sizeStr, "review.mp4")), fileExists(filepath.Join(kDir, "guided", "stick-"+sizeStr, "review.mp4")) || fileExists(filepath.Join(kDir, "guided", "stick-"+sizeStr, "frames")), "", false},
			{"bake", KindNormal, "Orbit Cutouts, Cams & r1 Data", relSlash(abs, filepath.Join(kDir, "bake", "r1-data", "views.json")), fileExists(filepath.Join(kDir, "bake", "r1-data", "views.json")), "", false},
			{"bound", KindNormal, "Bound 3DGS Bake & Distil", relSlash(abs, filepath.Join(kDir, "bound", "bound-cleaned", "splat.npz")), fileExists(filepath.Join(kDir, "bound", "bound-cleaned", "splat.npz")), "", false},
			{"walk", KindNormal, "Walker Clips, Skirt & Tidy", walkOut, walkDone, "", !cfg.Walker},
			{"preview", KindNormal, "Static Idle & Look Preview", relSlash(abs, filepath.Join(kDir, "bound", "idle", "renders")), fileExists(filepath.Join(kDir, "bound", "idle", "renders")), "", cfg.Walker || cfg.Creature != ""},
			{"publish", KindNormal, "Publish Workbench Playable", "09-game/bound/playable/character.json", fileExists(filepath.Join(abs, "09-game/bound/playable/character.json")) || fileExists(filepath.Join(abs, "playable/character.json")), "", false},
			{"ship", KindNormal, "Ship Engine GLB & CMS Link", fmt.Sprintf("09-game/bound/final/%s.glb", id), fileExists(filepath.Join(abs, "09-game/bound/final", id+".glb")), "", false},
			// Optional refinements
			{"r1", KindOptional, "Free Round-1 Fit", relSlash(abs, filepath.Join(kDir, "bake", "r1", "splat.npz")), fileExists(filepath.Join(kDir, "bake", "r1", "splat.npz")), "", false},
			{"graft", KindOptional, "Graft Free Face & Hands", relSlash(abs, filepath.Join(kDir, "bound", "sizes", fmt.Sprintf("%dk-graft", primaryK), "splat.npz")), fileExists(filepath.Join(kDir, "bound", "sizes", fmt.Sprintf("%dk-graft", primaryK), "splat.npz")), "", false},
			{"hands", KindOptional, "Re-Rest Open Hands", relSlash(abs, filepath.Join(kDir, "bound", "bound-cleaned", "turn.json")), fileExists(filepath.Join(kDir, "bound", "bound-cleaned", "turn.json")), "", !cfg.Walker},
			{"hybrid", KindOptional, "Hybrid Base Mesh (experiment)", hybPath, hybDone, hybNote, !fileExists(finalGLB)},
		}
	}

	steps := make([]StepStatus, 0, len(checks))
	for _, c := range checks {
		if c.skip {
			continue
		}
		steps = append(steps, StepStatus{
			ID:     c.id,
			Kind:   c.kind,
			Label:  c.label,
			Done:   c.done,
			Output: c.path,
			Note:   c.note,
		})
	}
	// The next step is the first undone normal step after the last one done: a character made before a step existed (or
	// by another route through it) is not sent back to it. A shipped character has none.
	shipped := fileExists(finalGLB)
	nextStep := ""
	if !shipped {
		last := -1
		for i, st := range steps {
			if st.Kind == KindNormal && st.Done {
				last = i
			}
		}
		for i, st := range steps {
			if i > last && st.Kind == KindNormal && !st.Done {
				nextStep = st.ID
				break
			}
		}
	}

	return &StatusReport{
		ID:             id,
		RunID:          rid,
		CharDir:        abs,
		Class:          cfg.ArchetypeClass(),
		IsDaggerLayout: isDagger,
		Config:         cfg,
		HasMannequin:   hasMannequin,
		MannequinGate:  manGate,
		NextNormalStep: nextStep,
		Shipped:        shipped,
		Steps:          steps,
	}, nil
}

func relSlash(base, target string) string {
	if !filepath.IsAbs(target) {
		return filepath.ToSlash(target)
	}
	if r, err := filepath.Rel(base, target); err == nil && !strings.HasPrefix(r, "..") {
		return filepath.ToSlash(r)
	}
	return filepath.ToSlash(target)
}

// RepoPaths locates sibling rusty-dagger and asset-pipeline checkouts for delegating worker scripts.
type RepoPaths struct {
	PuppetStudio  string
	RustyDagger   string
	AssetPipeline string
}

// LocateRepos resolves puppet-studio, rusty-dagger, and asset-pipeline roots without hardcoding one path.
func LocateRepos(puppetStudioRoot, charDir string) RepoPaths {
	absPS, _ := filepath.Abs(puppetStudioRoot)
	rp := RepoPaths{PuppetStudio: absPS}

	if env := os.Getenv("RUSTY_DAGGER"); env != "" {
		rp.RustyDagger = env
	} else {
		// Walk up from charDir first (handles local/art/generated/people/dagger-characters/<id>)
		cur, _ := filepath.Abs(charDir)
		for i := 0; i < 8; i++ {
			if fileExists(filepath.Join(cur, "authoring", "tools", "people", "splat", "static-npc", "static-npc")) {
				rp.RustyDagger = cur
				break
			}
			next := filepath.Dir(cur)
			if next == cur {
				break
			}
			cur = next
		}
		if rp.RustyDagger == "" {
			sib := filepath.Join(filepath.Dir(absPS), "rusty-dagger")
			if fileExists(filepath.Join(sib, "authoring", "tools", "people", "splat", "static-npc", "static-npc")) {
				rp.RustyDagger = sib
			}
		}
	}

	if env := os.Getenv("ASSET_PIPELINE"); env != "" {
		rp.AssetPipeline = env
	} else {
		sib := filepath.Join(filepath.Dir(absPS), "asset-pipeline")
		if fileExists(filepath.Join(sib, "tools")) {
			rp.AssetPipeline = sib
		}
	}
	return rp
}
