package runner

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/FuzzySlipper/puppet-studio/internal/pipeline"
)

// StageSpec binds a canonical stage ID to an explicit, structured CLI invocation.
// As stages graduate out of Python into Go or Rust, only this registry entry changes.
type StageSpec struct {
	Def         pipeline.StageDef `json:"def"`
	Engine      string            `json:"engine"` // "go" | "rust" | "python-worker"
	Runnable    bool              `json:"runnable"`
	Description string            `json:"description"`
	ArgDocs     []ArgDoc          `json:"arg_docs,omitempty"`
}

// ArgDoc documents a typed CLI argument accepted by a promoted stage.
type ArgDoc struct {
	Flag        string `json:"flag"`
	Type        string `json:"type"`
	Default     string `json:"default,omitempty"`
	Description string `json:"description"`
}

// JobStatus tracks a live background run invoked from the Studio UI or CLI.
type JobStatus struct {
	JobID      string   `json:"job_id"`
	CharID     string   `json:"char_id"`
	Stages     []string `json:"stages"`
	Current    string   `json:"current_stage,omitempty"`
	Status     string   `json:"status"` // running | done | failed
	StartedAt  string   `json:"started_at"`
	FinishedAt string   `json:"finished_at,omitempty"`
	LogPath    string   `json:"log_path,omitempty"`
	Error      string   `json:"error,omitempty"`
}

// Runner executes promoted pipeline stages with explicit argument passing and log capture.
type Runner struct {
	RepoRoot string
	Python   string

	mu   sync.Mutex
	jobs map[string]*JobStatus // charID -> latest job
}

// New creates a Runner rooted at the puppet-studio checkout.
func New(repoRoot string) *Runner {
	py := os.Getenv("PUPPET_PYTHON")
	if py == "" {
		if p, err := exec.LookPath("python3"); err == nil {
			py = p
		} else {
			py = "python3"
		}
	}
	return &Runner{
		RepoRoot: repoRoot,
		Python:   py,
		jobs:     map[string]*JobStatus{},
	}
}

// Registry returns metadata for all promoted stages in canonical order.
func Registry() []StageSpec {
	meta := map[string]struct {
		engine   string
		runnable bool
		desc     string
		args     []ArgDoc
	}{
		"concept": {
			engine:   "go",
			runnable: false,
			desc:     "Authored prompt, style, template, rig layout, and cloth declaration (recorded in generation.json / pipeline.json).",
		},
		"reference": {
			engine:   "python-worker",
			runnable: true,
			desc:     "Generate or refresh draft paintings from concept prompt over template mannequin.",
			args: []ArgDoc{
				{Flag: "--prompt", Type: "string", Description: "Subject description prompt"},
				{Flag: "--style", Type: "string", Default: "retro-dark-fantasy", Description: "Style preset id"},
				{Flag: "--seeds", Type: "int", Default: "3", Description: "Number of draft seeds to paint"},
				{Flag: "--over-mannequin", Type: "bool", Default: "false", Description: "Paint the drafts over the character's own 3D mannequin (orbit/guide/mannequin.json) seen from the front, so pose and hands in the painting match the guide the orbit will use"},
				{Flag: "--poselock", Type: "bool", Default: "false", Description: "Two-stage Qwen-Image 2.1 Fun ControlNet depth pose-lock (from orbit/guide/mannequin.json) -> Krea 2 Turbo rusty-dagger-style-v1-krea2 pass in one command"},
				{Flag: "--denoise", Type: "float", Description: "How strongly the round repaints the mannequin (style default when omitted); lower holds its pose and hands more firmly"},
				{Flag: "--pick-source", Type: "int", Description: "Make this draft seed the source painting (copies it to source.png) and write reference_check.png, the painting with the mannequin's outline on it; no GPU host needed"},
			},
		},
		"mannequin": {
			engine:   "python-worker",
			runnable: true,
			desc:     "Author or import editable 3D stick-figure mannequin, proportions, img2threejs-style blockout primitives, and framing gate.",
			args: []ArgDoc{
				{Flag: "--preset", Type: "string", Default: "humanoid-neutral", Description: "Built-in preset (humanoid-neutral, broad-brute, slender-elf, crouched-goblin, winged-biped, quadruped)"},
				{Flag: "--template", Type: "string", Description: "Import from template ID under templates/"},
				{Flag: "--from-scaffold", Type: "path", Description: "Import skeleton joints + crown/antler clearance from rig/scaffold.glb"},
				{Flag: "--pitch", Type: "float", Default: "25", Description: "Orbit camera elevation pitch in degrees"},
				{Flag: "--hands", Type: "string", Default: "fists", Description: "Hand mode (fists | open | relaxed: five-fingered hands hanging palms to the body, to pair with `reference -- --over-mannequin`)"},
				{Flag: "--spread-arms", Type: "float", Default: "0", Description: "Outward arm spread adjustment in degrees"},
				{Flag: "--hand-turn", Type: "float", Default: "0", Description: "Relaxed hands: degrees the hand is turned about the forearm, palm toward the back; set to what the reference painting shows"},
			},
		},
		"orbit-guide": {
			engine:   "python-worker",
			runnable: true,
			desc:     "Render calibrated 3D mannequin guide cameras, depth video, and shaded turnaround.",
			args: []ArgDoc{
				{Flag: "--rig", Type: "string", Default: "humanoid", Description: "Rig layout (humanoid, quadruped, winged_biped)"},
				{Flag: "--frames", Type: "int", Default: "73", Description: "Orbit guide frame count"},
			},
		},
		"orbit-bank": {
			engine:   "python-worker",
			runnable: true,
			desc:     "Cut out orbit frames into calibrated multi-view alpha bank with part segmentation.",
			args: []ArgDoc{
				{Flag: "--views", Type: "int", Default: "24", Description: "Target calibrated views"},
			},
		},
		"proxy-mesh": {
			engine:   "python-worker",
			runnable: true,
			desc:     "Reconstruct multi-view 3D proxy mesh, remesh, and align to orbit silhouettes.",
			args: []ArgDoc{
				{Flag: "--fit-source", Type: "bool", Default: "false", Description: "With Rusty Human enabled: auto-fit body proportions, boot cuffs, fullness, and arm/elbow stance directly to source.png before building the proxy"},
				{Flag: "--voxel-div", Type: "float", Default: "160", Description: "Voxel remesh divisor (h/N)"},
				{Flag: "--thicken", Type: "float", Default: "1", Description: "Voxels of thickness added to the raw surface before the remesh, so thin cloaks and hems keep no holes (0 = off)"},
				{Flag: "--remesh-only", Type: "bool", Default: "false", Description: "Remesh the kept proxy_raw.glb again; no GPU host needed"},
				{Flag: "--refine", Type: "bool", Default: "false", Description: "After the proxy is built, run a second pass: redraw the orbit guide from the proxy's own shape, run the orbit again on it and cut a new bank, so the paintings fit the mesh (first pass kept in orbit/pass1/)"},
				{Flag: "--refine-only", Type: "bool", Default: "false", Description: "Run that second pass on the proxy already there, without building a new one"},
				{Flag: "--refine-seed", Type: "int", Description: "Orbit seed for the second pass (the first pass's seed when omitted)"},
				{Flag: "--restore-first-pass", Type: "bool", Default: "false", Description: "Put back the first pass's bank and alignment; no GPU host needed"},
				{Flag: "--rig", Type: "string", Default: "humanoid", Description: "Rig layout for alignment"},
			},
		},
		"rig": {
			engine:   "python-worker",
			runnable: true,
			desc:     "Compute Laplacian heat-diffusion skinning weights, pre-bake gate, and optional cloth/hair bones.",
			args: []ArgDoc{
				{Flag: "--cloth", Type: "string", Description: "Comma-separated cloth pieces (robe_skirt,cape,tabard,sleeves,long_hair_hood)"},
			},
		},
		"vdtm-pack": {
			engine:   "python-worker",
			runnable: true,
			desc:     "Pack portable .rvdtm binary container (variable bones up to 32) and compute VDTM quality report.",
			args: []ArgDoc{
				{Flag: "--cloth", Type: "string", Description: "Optional cloth override (defaults to orbit/vdtm/cloth.json)"},
				{Flag: "--max-tex-dim", Type: "int", Default: "256", Description: "Per-view texture atlas dimension"},
				{Flag: "--report", Type: "bool", Default: "true", Description: "Run orbit_vdtm_report and save orbit/vdtm/report.json"},
			},
		},
		"vdtm-export": {
			engine:   "python-worker",
			runnable: true,
			desc:     "Export Engine-native .vdtm descriptor, GPU-skinned .vdtm.glb, and color/depth/fallback atlases.",
			args: []ArgDoc{
				{Flag: "--out-dir", Type: "path", Default: "<char>/export", Description: "Output directory for Engine files"},
				{Flag: "--name", Type: "string", Description: "Asset base filename"},
			},
		},
		"splat-prep": {
			engine:   "python-worker",
			runnable: true,
			desc:     "Interior RGB edge-inpaint, harmonic point initialization, and shell envelope for bound 3DGS.",
			args: []ArgDoc{
				{Flag: "--mode", Type: "string", Default: "fast", Description: "Prep mode (fast | r1)"},
			},
		},
		"splat-bake": {
			engine:   "python-worker",
			runnable: true,
			desc:     "Dispatch bound 3DGS GPU training to local or remote GPU host and fetch splat.npz + score.json.",
			args: []ArgDoc{
				{Flag: "--mode", Type: "string", Default: "fast", Description: "Bake mode (fast | r1)"},
				{Flag: "--gpu", Type: "string", Default: "den-m5", Description: "GPU host (den-m5 | den-nimo | local; never gpu-lab, ComfyUI-only since 2026-11-28)"},
			},
		},
		"splat-export": {
			engine:   "python-worker",
			runnable: true,
			desc:     "Bind trained splat to rig clips and write playable .spz/.glb bundle.",
			args: []ArgDoc{
				{Flag: "--mode", Type: "string", Default: "fast", Description: "Source bake mode (fast | r1)"},
			},
		},
	}

	out := make([]StageSpec, 0, len(pipeline.CanonicalStages))
	for _, def := range pipeline.CanonicalStages {
		m := meta[def.ID]
		out = append(out, StageSpec{
			Def:         def,
			Engine:      m.engine,
			Runnable:    m.runnable,
			Description: m.desc,
			ArgDocs:     m.args,
		})
	}
	return out
}

// BuildCommand resolves the concrete OS command for running one promoted stage.
func (r *Runner) BuildCommand(charDir, stageID string, m *pipeline.Manifest, extraArgs []string) ([]string, string, error) {
	absChar, err := filepath.Abs(charDir)
	if err != nil {
		return nil, "", err
	}
	cliMod := []string{r.Python, "-m", "puppet_studio.cli"}
	isSplat := m != nil && m.Kind == "splat-character"

	switch stageID {
	case "concept":
		return nil, "", fmt.Errorf("stage 'concept' is authored metadata (edit generation.json or pipeline.json)")
	case "reference":
		if hasFlag(extraArgs, "--poselock") {
			rest := make([]string, 0, len(extraArgs))
			for _, a := range extraArgs {
				if a != "--poselock" {
					rest = append(rest, a)
				}
			}
			cmd := []string{r.Python, "-m", "puppet_studio.poselock_ref", absChar}
			cmd = append(cmd, rest...)
			return cmd, "comfy-host", nil
		}
		cmd := append(cliMod, "generate", absChar)
		cmd = append(cmd, extraArgs...)
		return cmd, "local", nil
	case "mannequin":
		cmd := []string{r.Python, "-m", "puppet_studio.mannequin", "build", absChar}
		cmd = append(cmd, extraArgs...)
		return cmd, "local", nil
	case "orbit-guide":
		if rustyHumanEnabled(absChar) {
			cmd := []string{r.Python, "-m", "puppet_studio.mannequin", "render-guide", absChar}
			cmd = append(cmd, extraArgs...)
			return cmd, "local", nil
		}
		if _, err := os.Stat(filepath.Join(absChar, "orbit", "guide", "mannequin.json")); err == nil {
			cmd := []string{r.Python, "-m", "puppet_studio.mannequin", "render-guide", absChar}
			cmd = append(cmd, extraArgs...)
			return cmd, "local", nil
		}
		cmd := append(cliMod, "orbit", "guide", absChar)
		if m != nil && m.Concept.Rig != "" && !hasFlag(extraArgs, "--rig") {
			cmd = append(cmd, "--rig", m.Concept.Rig)
		}
		cmd = append(cmd, extraArgs...)
		return cmd, "local", nil
	case "orbit-bank":
		cmd := append(cliMod, "orbit", "bank", absChar)
		cmd = append(cmd, extraArgs...)
		return cmd, "local", nil
	case "proxy-mesh":
		cmd := append(cliMod, "orbit", "vdtm-proxy", absChar)
		cmd = append(cmd, extraArgs...)
		if rustyHumanEnabled(absChar) && !hasFlag(extraArgs, "--refine") && !hasFlag(extraArgs, "--refine-only") {
			return cmd, "local", nil
		}
		return cmd, "comfy-host", nil
	case "rig":
		if isSplat {
			cmd := append(cliMod, "splat", "rig", absChar)
			cmd = append(cmd, extraArgs...)
			return cmd, "local", nil
		}
		// For VDTM characters, rig + cloth is verified via orbit_vdtm_report on the proxy.
		outReport := filepath.Join(absChar, "orbit", "vdtm", "report.json")
		cmd := []string{r.Python, "-m", "puppet_studio.orbit_vdtm_report", absChar, "--out", outReport}
		cmd = append(cmd, extraArgs...)
		return cmd, "local", nil
	case "vdtm-pack":
		outPath := filepath.Join(absChar, "build", "vdtm.rvdtm")
		cmd := append(cliMod, "orbit", "vdtm-export", absChar, "--out", outPath)
		if m != nil && len(m.Concept.Cloth) > 0 && !hasFlag(extraArgs, "--cloth") {
			cmd = append(cmd, "--cloth", strings.Join(m.Concept.Cloth, ","))
		}
		cmd = append(cmd, extraArgs...)
		return cmd, "local", nil
	case "vdtm-export":
		src := filepath.Join(absChar, "build", "vdtm.rvdtm")
		if _, err := os.Stat(src); err != nil {
			src = filepath.Join(absChar, "orbit", "vdtm", "vdtm.rvdtm")
		}
		outDir := filepath.Join(absChar, "export")
		cmd := append(cliMod, "orbit", "vdtm-engine", src, "--out-dir", outDir)
		cmd = append(cmd, extraArgs...)
		return cmd, "local", nil
	case "splat-prep":
		cmd := append(cliMod, "splat", "prep", absChar)
		cmd = append(cmd, extraArgs...)
		return cmd, "local", nil
	case "splat-bake":
		cmd := append(cliMod, "splat", "bake", absChar)
		cmd = append(cmd, extraArgs...)
		host := "den-m5"
		for i := 0; i+1 < len(extraArgs); i++ {
			if extraArgs[i] == "--gpu" {
				host = extraArgs[i+1]
			}
		}
		return cmd, host, nil
	case "splat-export":
		cmd := append(cliMod, "splat", "export", absChar)
		cmd = append(cmd, extraArgs...)
		return cmd, "local", nil
	default:
		return nil, "", fmt.Errorf("unknown stage '%s' (run `puppet stages` to list promoted stages)", stageID)
	}
}

func hasFlag(args []string, flag string) bool {
	for _, a := range args {
		if a == flag || strings.HasPrefix(a, flag+"=") {
			return true
		}
	}
	return false
}

func rustyHumanEnabled(charDir string) bool {
	raw, err := os.ReadFile(filepath.Join(charDir, "orbit", "rusty_human.json"))
	if err != nil {
		return false
	}
	var doc struct {
		Enabled bool `json:"enabled"`
	}
	return json.Unmarshal(raw, &doc) == nil && doc.Enabled
}

// RunStage synchronously runs one promoted stage, capturing logs, recording run history,
// refreshing discovered artifacts & staleness, and atomically saving pipeline.json.
func (r *Runner) RunStage(ctx context.Context, charDir, stageID string, extraArgs []string, dryRun bool) (*pipeline.RunRecord, error) {
	absChar, err := filepath.Abs(charDir)
	if err != nil {
		return nil, err
	}
	m, err := pipeline.Load(absChar)
	if err != nil {
		m, err = pipeline.Adopt(absChar)
		if err != nil {
			return nil, err
		}
	}

	cmdSlice, host, err := r.BuildCommand(absChar, stageID, m, extraArgs)
	if err != nil {
		return nil, err
	}

	runID := fmt.Sprintf("%s-%s", stageID, time.Now().UTC().Format("20060102-150405"))
	rec := &pipeline.RunRecord{
		RunID:     runID,
		StartedAt: pipeline.NowISO(),
		Status:    pipeline.StatusRunning,
		Host:      host,
		Command:   cmdSlice,
	}
	if dryRun {
		rec.Status = pipeline.StatusPending
		return rec, nil
	}

	runsDir := filepath.Join(absChar, "runs")
	if err := os.MkdirAll(runsDir, 0o755); err != nil {
		return nil, err
	}
	logRel := filepath.ToSlash(filepath.Join("runs", runID+".log"))
	logAbs := filepath.Join(absChar, logRel)
	rec.LogPath = logRel

	st := m.Stages[stageID]
	if st == nil {
		st = &pipeline.StageState{Metrics: map[string]any{}, Args: map[string]any{}}
		m.Stages[stageID] = st
	}
	st.Status = pipeline.StatusRunning
	st.Host = host
	st.StartedAt = rec.StartedAt
	st.Command = cmdSlice
	st.LogPath = logRel
	st.Error = ""
	if err := pipeline.Save(absChar, m); err != nil {
		return nil, err
	}

	logFile, err := os.Create(logAbs)
	if err != nil {
		return nil, err
	}
	_, _ = fmt.Fprintf(logFile, "# puppet run %s %s\n# cmd: %s\n# started: %s\n\n", m.ID, stageID, strings.Join(cmdSlice, " "), rec.StartedAt)

	t0 := time.Now()
	cmd := exec.CommandContext(ctx, cmdSlice[0], cmdSlice[1:]...)
	cmd.Dir = r.RepoRoot
	cmd.Env = append(os.Environ(), "PYTHONPATH="+filepath.Join(r.RepoRoot, "studio"))
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	runErr := cmd.Run()
	_ = logFile.Close()

	dur := time.Since(t0).Seconds()
	rec.FinishedAt = pipeline.NowISO()
	rec.DurationS = float64(int(dur*100+0.5)) / 100.0

	// Re-adopt disk artifacts so newly produced files & report metrics appear immediately.
	refreshed, adoptErr := pipeline.Adopt(absChar)
	if adoptErr == nil {
		m = refreshed
	}
	st = m.Stages[stageID]
	if st == nil {
		st = &pipeline.StageState{Metrics: map[string]any{}, Args: map[string]any{}}
		m.Stages[stageID] = st
	}
	st.Host = host
	st.StartedAt = rec.StartedAt
	st.FinishedAt = rec.FinishedAt
	st.DurationS = rec.DurationS
	st.Command = cmdSlice
	st.LogPath = logRel

	if runErr != nil {
		rec.Status = pipeline.StatusFailed
		rec.Error = runErr.Error()
		st.Status = pipeline.StatusFailed
		st.Error = runErr.Error()
	} else {
		rec.Status = pipeline.StatusDone
		st.Status = pipeline.StatusDone
		st.Error = ""
		st.InputHash = pipeline.ComputeStageInputHash(m, stageID)
		rec.Metrics = st.Metrics
	}

	// Keep the most recent 15 run records per stage.
	st.History = append(st.History, *rec)
	if len(st.History) > 15 {
		st.History = st.History[len(st.History)-15:]
	}
	pipeline.RefreshStaleness(absChar, m)
	_ = pipeline.Save(absChar, m)

	return rec, runErr
}

// StartAsync launches one stage (or stage + downstream) in the background for the Studio UI.
func (r *Runner) StartAsync(charDir, charID, stageID string, downstream bool, extraArgs []string) (*JobStatus, error) {
	r.mu.Lock()
	if cur, ok := r.jobs[charID]; ok && cur.Status == "running" {
		r.mu.Unlock()
		return nil, fmt.Errorf("a pipeline job (%s) is already running for %s", cur.Current, charID)
	}
	m, err := pipeline.Load(charDir)
	if err != nil {
		m, err = pipeline.Adopt(charDir)
		if err != nil {
			r.mu.Unlock()
			return nil, err
		}
	}
	stages := []string{stageID}
	if downstream {
		stages = pipeline.DownstreamStages(stageID, m.Tracks)
	}
	job := &JobStatus{
		JobID:     fmt.Sprintf("job-%d", time.Now().UTC().UnixNano()),
		CharID:    charID,
		Stages:    stages,
		Current:   stages[0],
		Status:    "running",
		StartedAt: pipeline.NowISO(),
	}
	r.jobs[charID] = job
	r.mu.Unlock()

	go func() {
		for _, sid := range stages {
			r.mu.Lock()
			job.Current = sid
			r.mu.Unlock()
			args := extraArgs
			if sid != stageID {
				args = nil // only pass custom extra args to the explicitly requested start stage
			}
			rec, runErr := r.RunStage(context.Background(), charDir, sid, args, false)
			r.mu.Lock()
			if rec != nil && rec.LogPath != "" {
				job.LogPath = rec.LogPath
			}
			if runErr != nil {
				job.Status = "failed"
				job.Error = runErr.Error()
				job.FinishedAt = pipeline.NowISO()
				r.mu.Unlock()
				return
			}
			r.mu.Unlock()
		}
		r.mu.Lock()
		job.Status = "done"
		job.Current = ""
		job.FinishedAt = pipeline.NowISO()
		r.mu.Unlock()
	}()

	cp := *job
	return &cp, nil
}

// ActiveJob returns the latest JobStatus for charID (or nil).
func (r *Runner) ActiveJob(charID string) *JobStatus {
	r.mu.Lock()
	defer r.mu.Unlock()
	j, ok := r.jobs[charID]
	if !ok {
		return nil
	}
	cp := *j
	return &cp
}

// FormatJSON helper for CLI output.
func FormatJSON(v any) string {
	b, _ := json.MarshalIndent(v, "", "  ")
	return string(b)
}
