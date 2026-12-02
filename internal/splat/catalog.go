package splat

import "sort"

// ToolKind cleanly separates standard green-path pipeline stages from optional refinements,
// quantitative diagnostics, and special-handling repair scripts.
type ToolKind string

const (
	KindNormal   ToolKind = "normal"
	KindOptional ToolKind = "optional"
	KindCheck    ToolKind = "check"
	KindFix      ToolKind = "fix"
)

// ToolSpec documents one splat pipeline step, check, or repair tool.
type ToolSpec struct {
	ID          string   `json:"id"`
	Order       int      `json:"order"`
	Kind        ToolKind `json:"kind"`
	Label       string   `json:"label"`
	AppliesTo   string   `json:"applies_to"` // all | walker | static | creature
	Host        string   `json:"host"`       // local | gpu-lab | halo | colab
	StageMap    string   `json:"stage_map"`  // corresponding canonical Lineage stage ID
	Script      string   `json:"script"`
	Summary     string   `json:"summary"`
	WhenToUse   string   `json:"when_to_use,omitempty"`
	ExampleArgs string   `json:"example_args,omitempty"`
}

// Catalog returns the complete, ordered registry of normal splat pipeline steps,
// optional refinements, diagnostic checks, and special-handling repair scripts.
func Catalog() []ToolSpec {
	return []ToolSpec{
		// --- Tier 1: Normal Green-Path Pipeline Steps ---
		{
			ID: "init", Order: 1, Kind: KindNormal, Label: "Init Brief & Concepts",
			AppliesTo: "all", Host: "local", StageMap: "concept",
			Script: "rusty-dagger:static-npc init",
			Summary: "Create character stage folders, fetch approved CMS concept views, and seed 00-brief/npc.json & prompts.",
			ExampleArgs: "--walker [--from DIR]",
		},
		{
			ID: "keys", Order: 2, Kind: KindNormal, Label: "Cutouts & Keyframes",
			AppliesTo: "all", Host: "local", StageMap: "reference",
			Script: "rusty-dagger:mesh-splat/flood_cut.py | image/klein_cut.py",
			Summary: "Cut concept paintings from background (flood or AlphaAnything Klein on Halo) and build 1920px keyframes.",
			ExampleArgs: "[--cutter flood|klein] [--tolerance 9]",
		},
		{
			ID: "clay", Order: 3, Kind: KindNormal, Label: "Clay Turnaround Views",
			AppliesTo: "all", Host: "gpu-lab", StageMap: "reference",
			Script: "rusty-dagger:image/qwen_edit.py",
			Summary: "Edit keyframes into plain matte-grey clay reference views via Qwen Image Edit on ComfyUI.",
			ExampleArgs: "[--gpu gpu-lab|den-m5|den-nimo]",
		},
		{
			ID: "mesh", Order: 4, Kind: KindNormal, Label: "Clay Proxy Mesh",
			AppliesTo: "all", Host: "local", StageMap: "proxy-mesh",
			Script: "rusty-dagger:mesh/meshy_multiview.py | fast-bound hy2mv | tripo",
			Summary: "Reconstruct untextured 3D clay mesh (02-guide/wip/mesh-clay/model.glb) via Meshy, Hunyuan3D-2mv, or Tripo.",
			ExampleArgs: "[--mesher meshy|hy2mv|tripo]",
		},
		{
			ID: "rig", Order: 5, Kind: KindNormal, Label: "Scaffold Rig",
			AppliesTo: "all", Host: "local", StageMap: "rig",
			Script: "rusty-dagger:scaffold/static_rig.py | mesh/meshy_rig.py | fit_rig.py",
			Summary: "Rig clay mesh into 02-guide/scaffold/scaffold.glb (Meshy API rig or fit_rig.py for walkers, short chain for static NPCs).",
			ExampleArgs: "[--rigger meshy|fit]",
		},
		{
			ID: "mannequin", Order: 6, Kind: KindNormal, Label: "3D Mannequin & Framing",
			AppliesTo: "all", Host: "local", StageMap: "mannequin",
			Script: "puppet-studio:puppet_studio.mannequin build",
			Summary: "Import scaffold joints (or preset/template) into editable orbit/guide/mannequin.json + 4-panel framing gate sheet.",
			ExampleArgs: "[--from-scaffold | --preset humanoid-neutral] [--pitch 25]",
		},
		{
			ID: "guide", Order: 7, Kind: KindNormal, Label: "Orbit Guide Videos",
			AppliesTo: "all", Host: "local", StageMap: "orbit-guide",
			Script: "puppet-studio:puppet_studio.mannequin render-guide (fallback: guided_clip.sh)",
			Summary: "Render calibrated shaded.mp4 & depth.mp4 orbit guides directly from Studio mannequin.json (or legacy Blender/creature mesh).",
			ExampleArgs: "[--size 1920] [--legacy-blender]",
		},
		{
			ID: "clip", Order: 8, Kind: KindNormal, Label: "H3 REF2VA Orbit Clip",
			AppliesTo: "all", Host: "gpu-lab", StageMap: "orbit-bank",
			Script: "rusty-dagger:scaffold/guided_clip.sh clip",
			Summary: "Generate 73-frame H3 REF2VA turnaround clip on GPU lab or Strix Halo ComfyUI and pack review.mp4.",
			ExampleArgs: "[--size 1920] [--gpu gpu-lab|den-m5|den-nimo]",
		},
		{
			ID: "bake", Order: 9, Kind: KindNormal, Label: "Orbit Cutouts, Cams & r1 Data",
			AppliesTo: "all", Host: "gpu-lab", StageMap: "splat-prep",
			Script: "rusty-dagger:bake/pipeline.sh",
			Summary: "Run BiRefNet mattes, Solv3R camera solve, fuse, round-0 fit, optional VACE repaint rings, and prepare r1-data.",
			ExampleArgs: "[--to r1data|r1|fuse] [--resume mattes|cams|match] [--gpu gpu-lab|den-m5]",
		},
		{
			ID: "bound", Order: 10, Kind: KindNormal, Label: "Bound 3DGS Bake & Distil",
			AppliesTo: "all", Host: "gpu-lab", StageMap: "splat-bake",
			Script: "rusty-dagger:scaffold/bound_run.sh",
			Summary: "Align scaffold (outline IoU), train 400k bound splat, distil runtime sizes (16k/32k), and clean strays.",
			ExampleArgs: "[--sizes 16000|32000] [--gpu gpu-lab|colab-bake|den-m5]",
		},
		{
			ID: "walk", Order: 11, Kind: KindNormal, Label: "Walker Clips, Skirt & Tidy",
			AppliesTo: "walker", Host: "gpu-lab", StageMap: "splat-export",
			Script: "rusty-dagger:scaffold/bound_run.sh skirt|clips|tidy",
			Summary: "Build optional XPBD skirt/cloak bones, render Mixamo Walking/Around clips, drop loose splats, and write review stills.",
			ExampleArgs: "[--sizes 16000] [--gpu gpu-lab|colab-bake|den-m5]",
		},
		{
			ID: "preview", Order: 11, Kind: KindNormal, Label: "Static Idle & Look Preview",
			AppliesTo: "static", Host: "gpu-lab", StageMap: "splat-export",
			Script: "rusty-dagger:scaffold/bound_run.sh idle",
			Summary: "Render 6-view procedural idle and look check clips for a static NPC.",
			ExampleArgs: "[--sizes 32000]",
		},
		{
			ID: "publish", Order: 12, Kind: KindNormal, Label: "Publish Workbench Playable",
			AppliesTo: "all", Host: "local", StageMap: "splat-export",
			Script: "rusty-dagger:character/dagger-char bound adopt|playable|publish",
			Summary: "Adopt bound bodies, assemble playable clips, and publish to Asset Workbench for Patch's inspection.",
		},
		{
			ID: "ship", Order: 13, Kind: KindNormal, Label: "Ship Engine GLB & CMS Link",
			AppliesTo: "all", Host: "local", StageMap: "splat-export",
			Script: "rusty-dagger:character/dagger-char bound choose + core_extract.py",
			Summary: "Promote approved size to 09-game/bound/final, build Engine GLB + inset core + ready.json, and link in CMS.",
			ExampleArgs: "--size 16k-graft-tidy --said \"Patch's approval note\"",
		},

		// --- Tier 2A: Optional Refinements ---
		{
			ID: "r1", Order: 101, Kind: KindOptional, Label: "Free Round-1 Fit",
			AppliesTo: "all", Host: "gpu-lab", StageMap: "splat-bake",
			Script: "rusty-dagger:bake/pipeline.sh r1",
			Summary: "Train unconstrained round-1 splat fit (used as sharp donor for grafting face/hands when clay proxy is rough).",
			WhenToUse: "Run after bake (--to r1data) when planning to graft sharp face/hands onto a bound body.",
		},
		{
			ID: "graft", Order: 102, Kind: KindOptional, Label: "Graft Free Face & Hands",
			AppliesTo: "all", Host: "local", StageMap: "splat-bake",
			Script: "rusty-dagger:scaffold/graft_free.py",
			Summary: "Graft sharp free round-1 Gaussians onto face/hands of each runtime size (produces NNk-graft).",
			WhenToUse: "Use when Meshy/Hunyuan clay has mitten hands or a thick hood that blurred in the bound bake.",
		},
		{
			ID: "hands", Order: 103, Kind: KindOptional, Label: "Re-Rest Open Hands",
			AppliesTo: "walker", Host: "local", StageMap: "splat-bake",
			Script: "rusty-dagger:scaffold/turn_hands.py",
			Summary: "Rotate palm-forward painted open hands along the forearm axis (thumb forward) before running walk clips.",
			WhenToUse: "Use on walkers with open palm-forward hands after graft and before walk.",
		},
		{
			ID: "csize", Order: 104, Kind: KindOptional, Label: "Distil Creature Runtime Size",
			AppliesTo: "creature", Host: "gpu-lab", StageMap: "splat-export",
			Script: "rusty-dagger:scaffold/bound_run.sh csize",
			Summary: "Distil a shipped non-humanoid creature's 400k bake into a 32k runtime .vsplat + Engine GLB.",
			WhenToUse: "Use on shipped non-humanoid creatures to reduce runtime size from ~20 MB to ~1.7 MB.",
		},

		// --- Tier 2B: Diagnostic Checks ---
		{
			ID: "status", Order: 201, Kind: KindCheck, Label: "Pipeline Disk Status",
			AppliesTo: "all", Host: "local", StageMap: "concept",
			Script: "puppet-studio:go native (internal/splat)",
			Summary: "Instant Go check of all normal/optional stage outputs, mannequin gate, prompts, and npc.json config.",
		},
		{
			ID: "mannequin-gate", Order: 202, Kind: KindCheck, Label: "Mannequin Framing Gate",
			AppliesTo: "all", Host: "local", StageMap: "mannequin",
			Script: "puppet-studio:puppet_studio.mannequin gate",
			Summary: "Re-render 4-panel mannequin_check.png and verify 0 clipped pixels, arm clearance, and symmetry.",
		},
		{
			ID: "bind-drift", Order: 203, Kind: KindCheck, Label: "Measure Bone Drift",
			AppliesTo: "walker", Host: "local", StageMap: "rig",
			Script: "asset-pipeline:tools/splat-rig/bind_check.py drift",
			Summary: "Measure how far upper-chest or hip Gaussians drift against Spine2/Hips over the walking clip.",
			WhenToUse: "Run on any fit_rig.py walker before publish to catch sliding skin or wrong-bone bindings.",
			ExampleArgs: "<body_dir> <scaffold.glb> <transform.json> <walking.json> <out.png>",
		},
		{
			ID: "bind-stretch", Order: 204, Kind: KindCheck, Label: "Measure Seam Stretch",
			AppliesTo: "walker", Host: "local", StageMap: "rig",
			Script: "asset-pipeline:tools/splat-rig/bind_check.py stretch",
			Summary: "Find >2x neighbour-distance stretching seams (buttocks led by thighs, cuffs on wrong bones).",
			WhenToUse: "Run alongside bind-drift to locate tearing seams objectively without guessing by eye.",
			ExampleArgs: "<body_dir> <scaffold.glb> <transform.json> <walking.json> <out.png>",
		},
		{
			ID: "seethrough", Order: 205, Kind: KindCheck, Label: "Face & Robe Seethrough Check",
			AppliesTo: "all", Host: "local", StageMap: "splat-bake",
			Script: "rusty-dagger:scaffold/face_seethrough.py",
			Summary: "Detect see-through patches on the face and robe before publishing to Asset Workbench.",
			ExampleArgs: "--box whole --yaw 0 --png <out.png>",
		},

		// --- Tier 2C: Fix / Special-Handling Scripts (Repairs without full rebake) ---
		{
			ID: "rigid-weapon", Order: 301, Kind: KindFix, Label: "Bind Wiggling Weapon Rigidly",
			AppliesTo: "walker", Host: "local", StageMap: "rig",
			Script: "asset-pipeline:tools/splat-prop/rigid_weapon.py",
			Summary: "Bind every Gaussian of an axe, sword, or staff (and gripping hand) wholly to the hand bone.",
			WhenToUse: "Weapon bends or wiggles with forearm/thigh during walk; always inspect --plot first.",
			ExampleArgs: "<body_dir> <out_dir> --rig <scaffold.glb> --transform <transform.json> --plot sel.png",
		},
		{
			ID: "blade-patch", Order: 302, Kind: KindFix, Label: "Patch Foreshortened Blade",
			AppliesTo: "walker", Host: "local", StageMap: "splat-bake",
			Script: "asset-pipeline:tools/splat-prop/blade_patch.py",
			Summary: "Replace a short/streaked foreshortened sword stub with a clean tiled steel blade bound to the hand.",
			WhenToUse: "Painted sword pointed toward camera and baked as a stub.",
			ExampleArgs: "<body_dir> <out_dir> --rig <scaffold.glb> --transform <transform.json> --base X,Y,Z --dir DX,DY,DZ --length 0.46",
		},
		{
			ID: "upper-refit", Order: 303, Kind: KindFix, Label: "Refit Neck, Head & Shoulders",
			AppliesTo: "walker", Host: "local", StageMap: "rig",
			Script: "asset-pipeline:tools/splat-rig/upper_refit.py",
			Summary: "Move low Neck/Head/Shoulder joints on an older fitted rig while preserving world positions, then rebind upper body.",
			WhenToUse: "Head/Neck sits too low or shifts weirdly between chest and head in bone overlay.",
			ExampleArgs: "rig|bind <args...>",
		},
		{
			ID: "chest-bones", Order: 304, Kind: KindFix, Label: "Add Chest Bones & Calm Clavicle",
			AppliesTo: "walker", Host: "local", StageMap: "rig",
			Script: "asset-pipeline:tools/splat-rig/chest_bones.py",
			Summary: "Append LeftBreast/RightBreast under Spine2 and take excessive Mixamo clavicle pull off the ribcage.",
			WhenToUse: "Upper chest shifts or twists noticeably during walking clip (--no-breasts for non-breast rigs).",
			ExampleArgs: "rig|bind <args...> --clavicle-keep 0.5",
		},
		{
			ID: "wrist-move", Order: 305, Kind: KindFix, Label: "Reposition Wrist & Elbow Joints",
			AppliesTo: "walker", Host: "local", StageMap: "rig",
			Script: "asset-pipeline:tools/splat-rig/wrist_move.py",
			Summary: "Move Hand/ForeArm joints out of the palm back to the true wrist/elbow and rebind arms.",
			WhenToUse: "Wide-A spread hands caused fit_rig to place the wrist in the palm.",
			ExampleArgs: "rig|bind <args...> --keep-rigid 0.98",
		},
		{
			ID: "hip-blend", Order: 306, Kind: KindFix, Label: "Blend Hips Into Thighs",
			AppliesTo: "walker", Host: "local", StageMap: "rig",
			Script: "asset-pipeline:tools/splat-rig/hip_blend.py",
			Summary: "Smoothly blend Hips weights down into each thigh to eliminate buttock/hip tearing.",
			WhenToUse: "bind-stretch reports >2x stretch at the glute/thigh crease.",
			ExampleArgs: "<body_dir> <out_dir> --rig <scaffold.glb> --transform <transform.json>",
		},
		{
			ID: "panel-weights", Order: 307, Kind: KindFix, Label: "Share Front Tabard/Panel Weights",
			AppliesTo: "walker", Host: "local", StageMap: "rig",
			Script: "asset-pipeline:tools/splat-rig/panel_weights.py",
			Summary: "Share a front cloth flap/tabard smoothly between both legs and Hips so it stretches instead of splitting.",
			WhenToUse: "Front panel between legs splits into broken bits during stride.",
			ExampleArgs: "<body_dir> <out_dir> --rig <scaffold.glb> --transform <transform.json>",
		},
		{
			ID: "adopt-weights", Order: 308, Kind: KindFix, Label: "Reassign Stray Bone Bindings",
			AppliesTo: "walker", Host: "local", StageMap: "rig",
			Script: "asset-pipeline:tools/splat-rig/adopt_weights.py",
			Summary: "Move stray skirt-bound cuffs, hand-grabbed thigh guards, or sliding pauldrons onto the proper bone.",
			WhenToUse: "Legs stick to cloak edge, hand grabs thigh armour, or pauldrons slide on clavicles.",
			ExampleArgs: "<body_dir> <out_dir> --rig <scaffold.glb> --transform <transform.json> --bones ...",
		},
		{
			ID: "leg-gap", Order: 309, Kind: KindFix, Label: "Drop Between-Leg Ghost Splats",
			AppliesTo: "walker", Host: "local", StageMap: "splat-bake",
			Script: "asset-pipeline:tools/splat-rig/leg_gap.py",
			Summary: "Drop see-through Gaussians bridging bare legs that touched at rest.",
			WhenToUse: "Bare-legged character shows webbed splats stretching between knees/thighs in stride.",
			ExampleArgs: "<body_dir> <out_dir> --rig <scaffold.glb> --transform <transform.json> --max-hips 0.1",
		},
		{
			ID: "leg-trench", Order: 310, Kind: KindFix, Label: "Recolour Inner-Leg Dark Crease",
			AppliesTo: "walker", Host: "local", StageMap: "splat-bake",
			Script: "asset-pipeline:tools/splat-rig/leg_trench.py",
			Summary: "Recolour the dark shadow crease where bare legs touched at rest to match surrounding skin.",
			WhenToUse: "Dark vertical shadow line shows on inner thighs/calves after walk.",
			ExampleArgs: "<body_dir> <out_dir> --rig <scaffold.glb> --transform <transform.json>",
		},
		{
			ID: "joint-needles", Order: 311, Kind: KindFix, Label: "Trim Bent-Elbow Needles",
			AppliesTo: "walker", Host: "local", StageMap: "splat-bake",
			Script: "asset-pipeline:tools/splat-rig/joint_needles.py",
			Summary: "Trim elongated needle Gaussians along straight arms that poke out of bent elbows.",
			WhenToUse: "Spike/needle splats protrude from elbows during walk on wide-A rigs.",
			ExampleArgs: "<body_dir> <out_dir> --rig <scaffold.glb> --transform <transform.json> --joints LeftForeArm,RightForeArm --radius 0.09 --along 0.4 --max 0.01",
		},
		{
			ID: "hand-islands", Order: 312, Kind: KindFix, Label: "Detach Hand-Grabbed Belt/Bag Islands",
			AppliesTo: "walker", Host: "local", StageMap: "rig",
			Script: "asset-pipeline:tools/splat-rig/hand_islands.py",
			Summary: "Reassign disconnected belt/pouch Gaussians accidentally bound to a hanging hand back to their neighbours.",
			WhenToUse: "A hip bag or belt strip swings away with the hand during walk.",
			ExampleArgs: "<body_dir> <rig> <transform.json>",
		},
		{
			ID: "eye-mask", Order: 313, Kind: KindFix, Label: "Eye Blink Mask Report & Apply",
			AppliesTo: "all", Host: "local", StageMap: "splat-export",
			Script: "rusty-dagger:scaffold/eye_mask.py",
			Summary: "Generate eye detection report PNG or apply hand-picked eye coordinates to an Engine GLB.",
			WhenToUse: "Static NPC or walker needs blink-mask picks in character/eye_picks.json.",
			ExampleArgs: "<id.glb> <out.glb> <report.png> [--eyes ...]",
		},
		{
			ID: "layer-clip", Order: 314, Kind: KindFix, Label: "Hold Weapon Arm in Clips",
			AppliesTo: "walker", Host: "local", StageMap: "splat-export",
			Script: "asset-pipeline:tools/splat-rig/layer_clip.py",
			Summary: "Bake a rig-held weapon arm layer into walking/around/idle clip JSONs so painted weapons stay natural.",
			WhenToUse: "Mixamo walk swings a held sword/staff across the chest.",
			ExampleArgs: "<clip.json> - <out.json> --hold rig --rig <scaffold.glb> --weights 'RightShoulder=0.6,RightArm=1,RightForeArm=1,RightHand=1'",
		},
	}
}

// ByID returns the ToolSpec for a step, check, or fix tool ID.
func ByID(id string) (ToolSpec, bool) {
	for _, t := range Catalog() {
		if t.ID == id {
			return t, true
		}
	}
	return ToolSpec{}, false
}

// FilterByKind returns all tools matching kind (or all tools if kind is empty).
func FilterByKind(kind ToolKind) []ToolSpec {
	all := Catalog()
	if kind == "" {
		return all
	}
	out := make([]ToolSpec, 0, len(all))
	for _, t := range all {
		if t.Kind == kind {
			out = append(out, t)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Order < out[j].Order })
	return out
}
