package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/FuzzySlipper/puppet-studio/internal/splat"
)

func splatUsage() {
	fmt.Fprintf(os.Stderr, `puppet splat — Go CLI for the bound Gaussian-splat pipeline (normal stages vs fix/special-handling tools)

Usage:
  puppet splat steps [--kind normal|optional|check|fix] [--json]
      List all normal green-path stages, optional refinements, diagnostic checks, and fix/repair tools.

  puppet splat status <char-dir> [--json]
      Inspect disk progress across normal & optional steps, mannequin gate, and next step (instant Go check).

  puppet splat run <char-dir> <step> [--legacy-blender] [--dry-run] [--json] [-- <extra-args...>]
      Run a normal or optional splat pipeline step (uses Studio mannequin.json for 'mannequin' and 'guide').
      Steps belong to a route: humanoid (walker, static) or creature (npc.json "creature": creature-rig,
      creature-motion, creature-bind, creature-playable, then ship). A step done with one of several tools takes
      the tool's file name first: puppet splat run CH creature-motion -- spider_gait.py RIG OUT.
      hybrid (experiment, after ship): asset-pipeline build_hybrid.sh on npc.json cpu_host, into SPLAT_HYBRID_OUT.

  puppet splat check <char-dir> <check-id> [--dry-run] [--json] [-- <extra-args...>]
      Run a quantitative diagnostic check (status, mannequin-gate, bind-drift, bind-stretch, seethrough).

  puppet splat fix <char-dir> <fix-id> [--dry-run] [--json] [-- <extra-args...>]
      Run a special-handling / repair tool (rigid-weapon, blade-patch, upper-refit, chest-bones,
      wrist-move, hip-blend, panel-weights, adopt-weights, leg-gap, leg-trench, joint-needles,
      hand-islands, eye-mask, layer-clip, garment-recolour).
`)
}

func cmdSplat(args []string) error {
	if len(args) == 0 || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
		splatUsage()
		return nil
	}
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "steps":
		return cmdSplatSteps(rest)
	case "status":
		return cmdSplatStatus(rest)
	case "run":
		return cmdSplatExec(rest, "run")
	case "check":
		return cmdSplatExec(rest, "check")
	case "fix":
		return cmdSplatExec(rest, "fix")
	default:
		splatUsage()
		return fmt.Errorf("unknown splat subcommand '%s'", sub)
	}
}

func cmdSplatSteps(args []string) error {
	fs := flag.NewFlagSet("splat steps", flag.ExitOnError)
	kind := fs.String("kind", "", "filter by kind: normal | optional | check | fix")
	asJSON := fs.Bool("json", false, "output JSON")
	_ = fs.Parse(args)

	items := splat.FilterByKind(splat.ToolKind(*kind))
	if *asJSON {
		printJSON(map[string]any{"tools": items})
		return nil
	}

	order := []struct {
		k     splat.ToolKind
		title string
	}{
		{splat.KindNormal, "NORMAL PIPELINE STEPS (`puppet splat run <char> <step>`)"},
		{splat.KindOptional, "OPTIONAL REFINEMENTS (`puppet splat run <char> <step>`)"},
		{splat.KindCheck, "DIAGNOSTIC CHECKS (`puppet splat check <char> <check>`)"},
		{splat.KindFix, "FIX / SPECIAL-HANDLING TOOLS (`puppet splat fix <char> <tool>`)"},
	}
	for _, grp := range order {
		if *kind != "" && splat.ToolKind(*kind) != grp.k {
			continue
		}
		fmt.Printf("\n=== %s ===\n", grp.title)
		for _, t := range items {
			if t.Kind != grp.k {
				continue
			}
			fmt.Printf("  %-15s [%-8s | %-7s]  %s\n", t.ID, t.AppliesTo, t.Host, t.Summary)
			if t.WhenToUse != "" {
				fmt.Printf("                  when: %s\n", t.WhenToUse)
			}
		}
	}
	fmt.Println()
	return nil
}

func cmdSplatStatus(args []string) error {
	fs := flag.NewFlagSet("splat status", flag.ExitOnError)
	asJSON := fs.Bool("json", false, "output JSON")
	pos, fargs := splitPositional(args, nil)
	_ = fs.Parse(fargs)
	if len(pos) < 1 {
		return fmt.Errorf("usage: puppet splat status <char-dir> [--json]")
	}
	rep, err := splat.InspectStatus(pos[0])
	if err != nil {
		return err
	}
	if *asJSON {
		printJSON(rep)
		return nil
	}
	fmt.Printf("%s  [%s | run=%s | gpu=%s | cpu=%s]\n",
		rep.ID, rep.Class, rep.RunID, rep.Config.GPUHost, rep.Config.CPUHost)
	if rep.Class == "creature" {
		fmt.Printf("  creature route: the clay mesh is its guide; its own rig, motion and playable (asset-pipeline docs/creature-splats.md)\n")
	} else if rep.HasMannequin {
		fmt.Printf("  studio mannequin: present (gate=%s)\n", rep.MannequinGate)
	} else if rep.Shipped {
		fmt.Printf("  studio mannequin: none (shipped on the legacy Blender guide)\n")
	} else {
		fmt.Printf("  studio mannequin: not yet built (`puppet splat run %s mannequin`)\n", pos[0])
	}
	fmt.Println("\n  Normal Pipeline:")
	for _, s := range rep.Steps {
		if s.Kind != splat.KindNormal {
			continue
		}
		mark := "    "
		if s.Done {
			mark = "DONE"
		}
		note := ""
		if s.Note != "" {
			note = " (" + s.Note + ")"
		}
		fmt.Printf("    [%s] %-17s  %-30s  %s%s\n", mark, s.ID, s.Label, s.Output, note)
	}
	fmt.Println("\n  Optional Refinements:")
	for _, s := range rep.Steps {
		if s.Kind != splat.KindOptional {
			continue
		}
		mark := "    "
		if s.Done {
			mark = "DONE"
		}
		note := ""
		if s.Note != "" {
			note = " (" + s.Note + ")"
		}
		fmt.Printf("    [%s] %-17s  %-30s  %s%s\n", mark, s.ID, s.Label, s.Output, note)
	}
	if rep.Shipped {
		fmt.Printf("\n  Shipped: 09-game/bound/final/%s.glb\n", rep.ID)
	}
	if rep.NextNormalStep != "" {
		fmt.Printf("\n  Next normal step: puppet splat run %s %s\n", pos[0], rep.NextNormalStep)
	}
	return nil
}

func cmdSplatExec(args []string, mode string) error {
	// Split optional `--` pass-through args for the underlying worker
	var mainArgs, extraArgs []string
	for i, a := range args {
		if a == "--" {
			mainArgs = args[:i]
			extraArgs = args[i+1:]
			break
		}
	}
	if mainArgs == nil {
		mainArgs = args
	}

	fs := flag.NewFlagSet("splat "+mode, flag.ExitOnError)
	dryRun := fs.Bool("dry-run", false, "print resolved command without executing")
	legacyBlender := fs.Bool("legacy-blender", false, "guide: use legacy Blender stick_fit/blender_path instead of Studio mannequin.json")
	asJSON := fs.Bool("json", false, "output JSON")
	pos, fargs := splitPositional(mainArgs, nil)
	_ = fs.Parse(fargs)

	if len(pos) < 2 {
		return fmt.Errorf("usage: puppet splat %s <char-dir> <id> [--dry-run] [--json] [-- <args...>]", mode)
	}
	charDir, toolID := pos[0], pos[1]
	if mode == "check" && toolID == "status" {
		return cmdSplatStatus(append([]string{charDir}, fargs...))
	}

	opts := splat.RunOptions{
		LegacyBlender: *legacyBlender,
		DryRun:        *dryRun,
		ExtraArgs:     extraArgs,
	}

	var plan *splat.Plan
	var err error
	switch mode {
	case "run":
		plan, err = splat.PlanRun(repoRoot(), charDir, toolID, opts)
	case "check":
		plan, err = splat.PlanTool(repoRoot(), charDir, toolID, splat.KindCheck, opts)
	case "fix":
		plan, err = splat.PlanTool(repoRoot(), charDir, toolID, splat.KindFix, opts)
	}
	if err != nil {
		return err
	}

	if *dryRun {
		if *asJSON {
			printJSON(plan)
			return nil
		}
		fmt.Printf("[dry-run] %s (%s)\n  cwd: %s\n  cmd: %s\n",
			plan.Tool.ID, plan.Tool.Kind, plan.WorkDir, strings.Join(plan.Command, " "))
		return nil
	}

	logRel, dur, runErr := splat.Execute(context.Background(), plan)
	if *asJSON {
		out := map[string]any{
			"tool":       plan.Tool.ID,
			"kind":       plan.Tool.Kind,
			"char_id":    plan.CharID,
			"log_path":   logRel,
			"duration_s": dur,
			"ok":         runErr == nil,
		}
		if runErr != nil {
			out["error"] = runErr.Error()
		}
		printJSON(out)
		return runErr
	}
	if runErr != nil {
		return fmt.Errorf("%s failed after %.1fs (log: %s): %w", plan.Tool.ID, dur, logRel, runErr)
	}
	fmt.Printf("[ok] %s (%s) finished in %.1fs (log: %s)\n", plan.Tool.ID, plan.Tool.Kind, dur, logRel)
	return nil
}
