package splat

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/FuzzySlipper/puppet-studio/internal/pipeline"
)

// Plan describes a resolved OS command ready to run (or preview with --dry-run).
type Plan struct {
	Tool       ToolSpec          `json:"tool"`
	CharID     string            `json:"char_id"`
	CharDir    string            `json:"char_dir"`
	WorkDir    string            `json:"work_dir"`
	Command    []string          `json:"command"`
	Env        map[string]string `json:"env,omitempty"`
	UsingStudioMannequin bool    `json:"using_studio_mannequin,omitempty"`
}

// RunOptions configures how `puppet splat run|fix|check` builds or runs a command.
type RunOptions struct {
	Python        string
	LegacyBlender bool
	DryRun        bool
	ExtraArgs     []string
}

func resolvePython(py string) string {
	if py != "" {
		return py
	}
	if env := os.Getenv("PUPPET_PYTHON"); env != "" {
		return env
	}
	if p, err := exec.LookPath("python3"); err == nil {
		return p
	}
	return "python3"
}

// PlanRun resolves a normal or optional splat pipeline step into a concrete command.
// Notably: `mannequin` and `guide` execute through Puppet Studio's structured `mannequin.json`
// pipeline by default (replacing Blender stick_fit/blender_path), falling back to legacy Blender
// only for non-humanoid mesh creatures or when `--legacy-blender` is explicitly set.
func PlanRun(puppetRoot, charDir, stepID string, opts RunOptions) (*Plan, error) {
	spec, ok := ByID(stepID)
	if !ok {
		return nil, fmt.Errorf("unknown splat step '%s' (run `puppet splat steps`)", stepID)
	}
	if spec.Kind != KindNormal && spec.Kind != KindOptional {
		return nil, fmt.Errorf("'%s' is a %s tool, not a normal pipeline step — invoke it with `puppet splat %s %s %s`",
			stepID, spec.Kind, spec.Kind, charDir, stepID)
	}
	absChar, err := filepath.Abs(charDir)
	if err != nil {
		return nil, err
	}
	charID := filepath.Base(absChar)
	cfg := LoadNpcConfig(absChar)
	repos := LocateRepos(puppetRoot, absChar)
	py := resolvePython(opts.Python)
	studioEnv := map[string]string{"PYTHONPATH": filepath.Join(repos.PuppetStudio, "studio")}

	// 1. Studio-native `mannequin` stage
	if stepID == "mannequin" {
		cmd := []string{py, "-m", "puppet_studio.mannequin", "build", absChar}
		cmd = append(cmd, opts.ExtraArgs...)
		return &Plan{
			Tool:                 spec,
			CharID:               charID,
			CharDir:              absChar,
			WorkDir:              repos.PuppetStudio,
			Command:              cmd,
			Env:                  studioEnv,
			UsingStudioMannequin: true,
		}, nil
	}

	// 2. Studio-native `guide` stage (uses mannequin.json -> shaded.mp4 + depth.mp4 + dagger keyframes)
	useStudioMannequin := !opts.LegacyBlender && cfg.Creature == ""
	if cfg.UseMannequin != nil {
		useStudioMannequin = *cfg.UseMannequin && !opts.LegacyBlender
	}
	if stepID == "guide" && useStudioMannequin {
		sizeStr := fmt.Sprintf("%d", cfg.Size)
		cmd := []string{py, "-m", "puppet_studio.mannequin", "render-guide", absChar, "--dagger-guide", "--size", sizeStr}
		if cfg.Backdrop != "" {
			cmd = append(cmd, "--backdrop", cfg.Backdrop)
		}
		cmd = append(cmd, opts.ExtraArgs...)
		return &Plan{
			Tool:                 spec,
			CharID:               charID,
			CharDir:              absChar,
			WorkDir:              repos.PuppetStudio,
			Command:              cmd,
			Env:                  studioEnv,
			UsingStudioMannequin: true,
		}, nil
	}

	// 3. Remaining settled Dagger steps delegate cleanly to rusty-dagger's static-npc orchestrator
	if repos.RustyDagger == "" {
		return nil, fmt.Errorf("rusty-dagger checkout not found for step '%s' (set RUSTY_DAGGER)", stepID)
	}
	staticNpc := filepath.Join(repos.RustyDagger, "authoring", "tools", "people", "splat", "static-npc", "static-npc")
	cmd := []string{py, staticNpc, stepID, charID}
	cmd = append(cmd, opts.ExtraArgs...)
	env := map[string]string{}
	if repos.AssetPipeline != "" {
		env["ASSET_PIPELINE"] = repos.AssetPipeline
	}
	return &Plan{
		Tool:    spec,
		CharID:  charID,
		CharDir: absChar,
		WorkDir: repos.RustyDagger,
		Command: cmd,
		Env:     env,
	}, nil
}

// PlanTool resolves a diagnostic check (`puppet splat check`) or special-handling repair script (`puppet splat fix`).
func PlanTool(puppetRoot, charDir, toolID string, expectedKind ToolKind, opts RunOptions) (*Plan, error) {
	spec, ok := ByID(toolID)
	if !ok {
		return nil, fmt.Errorf("unknown splat %s tool '%s' (run `puppet splat steps --kind %s`)", expectedKind, toolID, expectedKind)
	}
	if spec.Kind != expectedKind {
		return nil, fmt.Errorf("'%s' is classified as '%s', not '%s'", toolID, spec.Kind, expectedKind)
	}
	absChar, err := filepath.Abs(charDir)
	if err != nil {
		return nil, err
	}
	charID := filepath.Base(absChar)
	repos := LocateRepos(puppetRoot, absChar)
	py := resolvePython(opts.Python)
	studioEnv := map[string]string{"PYTHONPATH": filepath.Join(repos.PuppetStudio, "studio")}

	if toolID == "mannequin-gate" {
		cmd := []string{py, "-m", "puppet_studio.mannequin", "gate", absChar}
		cmd = append(cmd, opts.ExtraArgs...)
		return &Plan{
			Tool:                 spec,
			CharID:               charID,
			CharDir:              absChar,
			WorkDir:              repos.PuppetStudio,
			Command:              cmd,
			Env:                  studioEnv,
			UsingStudioMannequin: true,
		}, nil
	}

	// Resolve script path from spec.Script prefix (`asset-pipeline:` or `rusty-dagger:`)
	var scriptAbs, workDir string
	var prefixArgs []string
	switch {
	case strings.HasPrefix(spec.Script, "asset-pipeline:"):
		if repos.AssetPipeline == "" {
			return nil, fmt.Errorf("asset-pipeline checkout not found for tool '%s' (set ASSET_PIPELINE)", toolID)
		}
		parts := strings.Fields(strings.TrimPrefix(spec.Script, "asset-pipeline:"))
		scriptAbs = filepath.Join(repos.AssetPipeline, filepath.FromSlash(parts[0]))
		prefixArgs = parts[1:]
		workDir = repos.AssetPipeline
	case strings.HasPrefix(spec.Script, "rusty-dagger:"):
		if repos.RustyDagger == "" {
			return nil, fmt.Errorf("rusty-dagger checkout not found for tool '%s' (set RUSTY_DAGGER)", toolID)
		}
		parts := strings.Fields(strings.TrimPrefix(spec.Script, "rusty-dagger:"))
		scriptAbs = filepath.Join(repos.RustyDagger, "authoring", "tools", "people", "splat", filepath.FromSlash(parts[0]))
		prefixArgs = parts[1:]
		workDir = repos.RustyDagger
	default:
		return nil, fmt.Errorf("tool '%s' is handled natively in Go (no external script)", toolID)
	}

	cmd := []string{py, scriptAbs}
	cmd = append(cmd, prefixArgs...)
	cmd = append(cmd, opts.ExtraArgs...)
	return &Plan{
		Tool:    spec,
		CharID:  charID,
		CharDir: absChar,
		WorkDir: workDir,
		Command: cmd,
	}, nil
}

// Execute runs a resolved Plan, capturing logs under `<charDir>/runs/` and refreshing unified `pipeline.json`.
func Execute(ctx context.Context, p *Plan) (string, float64, error) {
	runsDir := filepath.Join(p.CharDir, "runs")
	_ = os.MkdirAll(runsDir, 0o755)
	runID := fmt.Sprintf("splat-%s-%s", p.Tool.ID, time.Now().UTC().Format("20060102-150405"))
	logRel := filepath.ToSlash(filepath.Join("runs", runID+".log"))
	logAbs := filepath.Join(p.CharDir, logRel)

	logFile, err := os.Create(logAbs)
	if err != nil {
		return "", 0, err
	}
	defer logFile.Close()
	_, _ = fmt.Fprintf(logFile, "# puppet splat %s %s (%s)\n# cmd: %s\n# cwd: %s\n\n",
		p.Tool.Kind, p.CharID, p.Tool.ID, strings.Join(p.Command, " "), p.WorkDir)

	// If guide runs via Studio mannequin and mannequin.json doesn't exist yet, auto-build it first!
	if p.Tool.ID == "guide" && p.UsingStudioMannequin {
		manPath := filepath.Join(p.CharDir, "orbit", "guide", "mannequin.json")
		if !fileExists(manPath) {
			buildCmd := exec.CommandContext(ctx, p.Command[0], "-m", "puppet_studio.mannequin", "build", p.CharDir)
			buildCmd.Dir = p.WorkDir
			buildCmd.Env = mergeEnv(p.Env)
			buildCmd.Stdout = logFile
			buildCmd.Stderr = logFile
			if err := buildCmd.Run(); err != nil {
				return logRel, 0, fmt.Errorf("auto-building mannequin.json before guide failed: %w (see %s)", err, logAbs)
			}
		}
	}

	t0 := time.Now()
	cmd := exec.CommandContext(ctx, p.Command[0], p.Command[1:]...)
	cmd.Dir = p.WorkDir
	cmd.Env = mergeEnv(p.Env)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	// Tee output to both terminal and run log file
	cmd.Stdout = multiWriter{os.Stdout, logFile}
	cmd.Stderr = multiWriter{os.Stderr, logFile}
	runErr := cmd.Run()
	dur := time.Since(t0).Seconds()

	// Refresh unified pipeline.json so Puppet Studio Lineage reflects the latest outputs immediately
	if m, err := pipeline.Adopt(p.CharDir); err == nil {
		if st := m.Stages[p.Tool.StageMap]; st != nil {
			st.Command = p.Command
			st.LogPath = logRel
			st.DurationS = dur
			if runErr != nil {
				st.Status = pipeline.StatusFailed
				st.Error = runErr.Error()
			}
		}
		pipeline.RefreshStaleness(p.CharDir, m)
		_ = pipeline.Save(p.CharDir, m)
	}
	return logRel, dur, runErr
}

func mergeEnv(extra map[string]string) []string {
	env := os.Environ()
	for k, v := range extra {
		env = append(env, k+"="+v)
	}
	return env
}

type multiWriter struct {
	a, b *os.File
}

func (m multiWriter) Write(p []byte) (int, error) {
	_, _ = m.a.Write(p)
	return m.b.Write(p)
}
