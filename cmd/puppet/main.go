package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/FuzzySlipper/puppet-studio/internal/pipeline"
	"github.com/FuzzySlipper/puppet-studio/internal/runner"
	"github.com/FuzzySlipper/puppet-studio/internal/server"
)

func repoRoot() string {
	if env := os.Getenv("PUPPET_STUDIO_ROOT"); env != "" {
		return env
	}
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Dir(exe)
		// If installed in <repo>/bin/puppet, parent is repo root.
		if _, err := os.Stat(filepath.Join(filepath.Dir(dir), "studio", "web")); err == nil {
			return filepath.Dir(dir)
		}
		if _, err := os.Stat(filepath.Join(dir, "studio", "web")); err == nil {
			return dir
		}
	}
	cwd, _ := os.Getwd()
	return cwd
}

func usage() {
	fmt.Fprintf(os.Stderr, `puppet — structured VDTM & Splat character pipeline CLI and Studio server

Usage:
  puppet stages [--json]
      List all promoted pipeline stages, tracks, and typed arguments.

  puppet adopt <dir> [--all] [--json]
      Scan a character dir (or all characters in a workspace with --all) and write/refresh
      its unified pipeline.json from existing VDTM and/or Splat artifacts.

  puppet list <workspace-dir> [--json]
      List all characters in a workspace with stage progress and staleness counts.

  puppet status <char-dir> [--json]
      Inspect one character's unified pipeline.json (concept, stages, outputs, metrics, staleness).

  puppet run <char-dir> <stage> [--downstream] [--dry-run] [--json] [-- <stage-args...>]
      Execute one promoted stage (or from <stage> downstream) with explicit args and run logging.

  puppet serve <workspace-dir> [--host 127.0.0.1] [--port 7860]
      Serve Puppet Studio (Asset Lineage, VDTM 3D Orbit, Splats Pipeline) over HTTP.

  puppet splat <steps|status|run|fix|check> ...
      Structured Go CLI for the bound Gaussian-splat pipeline (normal stages vs optional
      refinements, diagnostic checks, and special-handling repair tools; uses Studio mannequins).

  puppet legacy <args...>
      Forward an un-migrated Python subcommand to studio/puppet_studio/cli.py.
`)
}

func printJSON(v any) {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	cmd := os.Args[1]
	args := os.Args[2:]

	var err error
	switch cmd {
	case "-h", "--help", "help":
		usage()
		return
	case "stages":
		err = cmdStages(args)
	case "adopt":
		err = cmdAdopt(args)
	case "list":
		err = cmdList(args)
	case "status":
		err = cmdStatus(args)
	case "run":
		err = cmdRun(args)
	case "serve":
		err = cmdServe(args)
	case "splat":
		err = cmdSplat(args)
	case "legacy":
		err = cmdLegacy(args)
	default:
		// Smooth fallback: if someone invokes an older subcommand through `puppet`, tell them explicitly.
		fmt.Fprintf(os.Stderr, "unknown command '%s' (run `puppet --help`, or use `puppet legacy %s ...`)\n", cmd, cmd)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "puppet %s: %v\n", cmd, err)
		os.Exit(1)
	}
}

func cmdStages(args []string) error {
	fs := flag.NewFlagSet("stages", flag.ExitOnError)
	asJSON := fs.Bool("json", false, "output JSON")
	_ = fs.Parse(args)
	reg := runner.Registry()
	if *asJSON {
		printJSON(map[string]any{"stages": reg})
		return nil
	}
	for _, s := range reg {
		deps := "-"
		if len(s.Def.DependsOn) > 0 {
			deps = strings.Join(s.Def.DependsOn, ",")
		}
		fmt.Printf("%-14s [%-6s | %-13s] deps=%-12s %s\n", s.Def.ID, s.Def.Track, s.Engine, deps, s.Description)
	}
	return nil
}

func cmdAdopt(args []string) error {
	fs := flag.NewFlagSet("adopt", flag.ExitOnError)
	all := fs.Bool("all", false, "adopt every character directory under <dir>")
	asJSON := fs.Bool("json", false, "output JSON")
	// Allow flags before or after positional path
	pos, fargs := splitPositional(args, map[string]bool{})
	_ = fs.Parse(fargs)
	if len(pos) < 1 {
		return fmt.Errorf("usage: puppet adopt <dir> [--all] [--json]")
	}
	target := pos[0]
	var dirs []string
	if *all {
		entries, err := os.ReadDir(target)
		if err != nil {
			return err
		}
		for _, e := range entries {
			if !e.IsDir() || strings.HasPrefix(e.Name(), ".") {
				continue
			}
			cand := filepath.Join(target, e.Name())
			if pipeline.IsCharacterDir(cand) {
				dirs = append(dirs, cand)
			}
		}
	} else {
		dirs = []string{target}
	}

	var results []*pipeline.Manifest
	for _, d := range dirs {
		m, err := pipeline.Adopt(d)
		if err != nil {
			return err
		}
		if err := pipeline.Save(d, m); err != nil {
			return err
		}
		results = append(results, m)
	}
	if *asJSON {
		if *all {
			printJSON(map[string]any{"adopted": results})
		} else if len(results) == 1 {
			printJSON(results[0])
		}
		return nil
	}
	for _, m := range results {
		done := 0
		for _, st := range m.Stages {
			if st.Status == pipeline.StatusDone {
				done++
			}
		}
		fmt.Printf("adopted %-20s kind=%-16s rig=%-12s stages=%d/%d\n", m.ID, m.Kind, m.Concept.Rig, done, len(m.Stages))
	}
	return nil
}

func cmdList(args []string) error {
	fs := flag.NewFlagSet("list", flag.ExitOnError)
	asJSON := fs.Bool("json", false, "output JSON")
	pos, fargs := splitPositional(args, map[string]bool{})
	_ = fs.Parse(fargs)
	ws := "workspace"
	if len(pos) >= 1 {
		ws = pos[0]
	}
	assets, err := pipeline.DiscoverWorkspace(ws)
	if err != nil {
		return err
	}
	if *asJSON {
		printJSON(map[string]any{"workspace": ws, "assets": assets})
		return nil
	}
	if len(assets) == 0 {
		fmt.Println("no characters found in", ws)
		return nil
	}
	for _, a := range assets {
		stale := ""
		if a.StaleCount > 0 {
			stale = fmt.Sprintf(" stale=%d", a.StaleCount)
		}
		fmt.Printf("%-20s %-16s rig=%-12s done=%d warn=%d fail=%d%s\n",
			a.ID, a.Kind, a.Rig, a.StageCounts["done"], a.StageCounts["warn"], a.StageCounts["failed"], stale)
	}
	return nil
}

func cmdStatus(args []string) error {
	fs := flag.NewFlagSet("status", flag.ExitOnError)
	asJSON := fs.Bool("json", false, "output JSON")
	pos, fargs := splitPositional(args, map[string]bool{})
	_ = fs.Parse(fargs)
	if len(pos) < 1 {
		return fmt.Errorf("usage: puppet status <char-dir> [--json]")
	}
	charDir := pos[0]
	m, err := pipeline.Load(charDir)
	if err != nil {
		m, err = pipeline.Adopt(charDir)
		if err != nil {
			return err
		}
	} else {
		pipeline.RefreshStaleness(charDir, m)
	}
	if *asJSON {
		printJSON(m)
		return nil
	}
	fmt.Printf("%s (%s) — kind=%s rig=%s cloth=%v\n", m.ID, m.Name, m.Kind, m.Concept.Rig, m.Concept.Cloth)
	if m.Concept.Prompt != "" {
		p := m.Concept.Prompt
		if len(p) > 100 {
			p = p[:100] + "..."
		}
		fmt.Printf("  prompt: %s\n", p)
	}
	for _, def := range pipeline.StagesForTracks(m.Tracks) {
		st := m.Stages[def.ID]
		staleTag := ""
		if st.Stale {
			staleTag = fmt.Sprintf(" [STALE: %s]", st.StaleWhy)
		}
		fmt.Printf("  %-14s %-8s outs=%d%s\n", def.ID, st.Status, len(st.Outputs), staleTag)
	}
	return nil
}

func cmdRun(args []string) error {
	// Split optional `-- <extraArgs>` passthrough
	var ownArgs, extraArgs []string
	for i, a := range args {
		if a == "--" {
			ownArgs = args[:i]
			extraArgs = args[i+1:]
			break
		}
	}
	if ownArgs == nil {
		ownArgs = args
	}

	fs := flag.NewFlagSet("run", flag.ExitOnError)
	downstream := fs.Bool("downstream", false, "also run all downstream stages in this track")
	dryRun := fs.Bool("dry-run", false, "print resolved command(s) without executing")
	asJSON := fs.Bool("json", false, "output JSON")
	pos, fargs := splitPositional(ownArgs, map[string]bool{})
	_ = fs.Parse(fargs)
	if len(pos) < 2 {
		return fmt.Errorf("usage: puppet run <char-dir> <stage> [--downstream] [--dry-run] [--json] [-- <stage-args...>]")
	}
	charDir, stageID := pos[0], pos[1]
	r := runner.New(repoRoot())

	m, err := pipeline.Load(charDir)
	if err != nil {
		m, err = pipeline.Adopt(charDir)
		if err != nil {
			return err
		}
	}
	stages := []string{stageID}
	if *downstream {
		stages = pipeline.DownstreamStages(stageID, m.Tracks)
	}

	var recs []*pipeline.RunRecord
	for _, sid := range stages {
		pass := extraArgs
		if sid != stageID {
			pass = nil
		}
		rec, runErr := r.RunStage(context.Background(), charDir, sid, pass, *dryRun)
		if rec != nil {
			recs = append(recs, rec)
		}
		if runErr != nil {
			if *asJSON {
				printJSON(map[string]any{"runs": recs, "error": runErr.Error()})
			}
			return runErr
		}
	}
	if *asJSON {
		printJSON(map[string]any{"runs": recs})
		return nil
	}
	for _, rec := range recs {
		fmt.Printf("[%s] %s (%.2fs) -> %s\n", rec.Status, rec.RunID, rec.DurationS, strings.Join(rec.Command, " "))
	}
	return nil
}

func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	host := fs.String("host", "127.0.0.1", "bind host")
	port := fs.Int("port", 7860, "bind port")
	pos, fargs := splitPositional(args, map[string]bool{"--host": true, "--port": true, "-host": true, "-port": true})
	_ = fs.Parse(fargs)
	ws := "workspace"
	if len(pos) >= 1 {
		ws = pos[0]
	}
	srv := server.New(ws, repoRoot())
	return srv.ListenAndServe(fmt.Sprintf("%s:%d", *host, *port))
}

func cmdLegacy(args []string) error {
	root := repoRoot()
	py := "python3"
	if p, err := exec.LookPath("python3"); err == nil {
		py = p
	}
	full := append([]string{"-m", "puppet_studio.cli"}, args...)
	c := exec.Command(py, full...)
	c.Env = append(os.Environ(), "PYTHONPATH="+filepath.Join(root, "studio"))
	c.Stdin = os.Stdin
	c.Stdout = os.Stdout
	c.Stderr = os.Stderr
	return c.Run()
}

// splitPositional separates positional args from flags so flags work before or after paths.
func splitPositional(args []string, valueFlags map[string]bool) (pos []string, flags []string) {
	for i := 0; i < len(args); i++ {
		a := args[i]
		if strings.HasPrefix(a, "-") {
			flags = append(flags, a)
			if valueFlags[a] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
		} else {
			pos = append(pos, a)
		}
	}
	return pos, flags
}
