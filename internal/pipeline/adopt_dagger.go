package pipeline

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

func daggerRunID(id string) string {
	if strings.HasPrefix(id, "npc-") {
		return strings.TrimPrefix(id, "npc-")
	}
	if strings.HasPrefix(id, "creature-") {
		return "c" + strings.TrimPrefix(id, "creature-")
	}
	return id
}

func appendUniqueArtifact(st *StageState, art Artifact) {
	for _, existing := range st.Outputs {
		if existing.Path == art.Path {
			return
		}
	}
	st.Outputs = append(st.Outputs, art)
}

// importDaggerSplatStages populates unified pipeline.json stages from a rusty-dagger
// `local/art/generated/people/dagger-characters/<id>` workspace (00-brief..09-game + work/).
func importDaggerSplatStages(absDir string, npcDoc, charDoc map[string]any, m *Manifest) {
	m.Recipe["layout"] = "rusty-dagger"
	if charDoc != nil {
		if n := strVal(charDoc, "name"); n != "" {
			m.Name = n
		}
		if r := strVal(charDoc, "recipe"); r != "" {
			m.Recipe["recipe"] = r
		}
	}
	rid := daggerRunID(m.ID)
	sizeStr := "1920"
	primaryK := 32
	isWalker := false
	creatureKind := ""

	// --- Stage 1: Concept (00-brief/npc.json, orbit.txt, clay-front.txt) ---
	conceptSt := m.Stages["concept"]
	if npcDoc != nil {
		if n := strVal(npcDoc, "name"); n != "" && (m.Name == "" || m.Name == m.ID) {
			m.Name = n
		}
		if w, ok := npcDoc["walker"].(bool); ok && w {
			isWalker = true
			primaryK = 16
			m.Recipe["class"] = "walker"
			conceptSt.Args["class"] = "walker"
		}
		if cr := strVal(npcDoc, "creature"); cr != "" {
			creatureKind = cr
			m.Recipe["class"] = "creature:" + cr
			conceptSt.Args["creature"] = cr
			m.Concept.Rig = cr
		} else if !isWalker {
			m.Recipe["class"] = "static"
			conceptSt.Args["class"] = "static"
		}
		if sz, ok := int64Val(npcDoc, "size"); ok && sz > 0 {
			sizeStr = fmt.Sprintf("%d", sz)
		}
		if sizes, ok := npcDoc["sizes"].([]any); ok && len(sizes) > 0 {
			if f, ok := sizes[0].(float64); ok && f >= 1000 {
				primaryK = int(f) / 1000
			}
		}
		for _, k := range []string{"mesher", "rigger", "gpu_host", "cpu_host", "backdrop", "rigid_prop", "cutter"} {
			if v := strVal(npcDoc, k); v != "" {
				m.Recipe[k] = v
				conceptSt.Args[k] = v
			}
		}
		if art, ok := makeArtifact(absDir, "npc_json", "NPC Brief Config (npc.json)", "00-brief/npc.json", ArtifactJSON); ok {
			appendUniqueArtifact(conceptSt, art)
			conceptSt.Status = StatusDone
			// npc.json is annotated throughout a character's life (clean_opts, rig_note, clips_note),
			// so anchor concept FinishedAt to character.json's created timestamp when available.
			if charDoc != nil {
				if cr := strVal(charDoc, "created"); cr != "" {
					conceptSt.FinishedAt = cr
				}
			}
			if conceptSt.FinishedAt == "" {
				conceptSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, "00-brief/npc.json"))
			}
		}
	}
	if orbitBytes, err := os.ReadFile(filepath.Join(absDir, "00-brief/orbit.txt")); err == nil {
		if m.Concept.Prompt == "" {
			m.Concept.Prompt = strings.TrimSpace(string(orbitBytes))
		}
		if art, ok := makeArtifact(absDir, "orbit_txt", "Orbit Prompt (00-brief/orbit.txt)", "00-brief/orbit.txt", ArtifactText); ok {
			appendUniqueArtifact(conceptSt, art)
			if conceptSt.Status == StatusPending {
				conceptSt.Status = StatusDone
			}
		}
	}
	if art, ok := makeArtifact(absDir, "clay_front_txt", "Clay Prompt (front)", "00-brief/clay-front.txt", ArtifactText); ok {
		appendUniqueArtifact(conceptSt, art)
	}

	// --- Stage 2: Reference (01-concept/approved/*, keys, clay) ---
	refSt := m.Stages["reference"]
	for _, spec := range []struct {
		key, label, path string
		kind             ArtifactKind
	}{
		{"front_approved", "Approved Front Concept", "01-concept/approved/front.png", ArtifactImage},
		{"back_approved", "Approved Back Concept", "01-concept/approved/back.png", ArtifactImage},
		{"right_approved", "Approved Right Concept", "01-concept/approved/right.png", ArtifactImage},
		{"left_approved", "Approved Left Concept", "01-concept/approved/left.png", ArtifactImage},
		{"clay_front", "Clay Reference (Front)", "02-guide/wip/clay/front.png", ArtifactImage},
		{"clay_back", "Clay Reference (Back)", "02-guide/wip/clay/back.png", ArtifactImage},
	} {
		if art, ok := makeArtifact(absDir, spec.key, spec.label, spec.path, spec.kind); ok {
			appendUniqueArtifact(refSt, art)
			refSt.Status = StatusDone
			if mt := fileMtimeISO(filepath.Join(absDir, spec.path)); mt > refSt.FinishedAt {
				refSt.FinishedAt = mt
			}
		}
	}

	// --- Stage 4: Orbit Guide (dagger 02-guide/wip/orbit-guide/<size>/stick-L11/shaded.mp4) ---
	guideSt := m.Stages["orbit-guide"]
	for _, spec := range []struct {
		key, label, path string
		kind             ArtifactKind
	}{
		{"dagger_shaded_mp4", "Stick Guide Shaded Video", fmt.Sprintf("02-guide/wip/orbit-guide/%s/stick-L11/shaded.mp4", sizeStr), ArtifactVideo},
		{"dagger_depth_mp4", "Stick Guide Depth Video", fmt.Sprintf("02-guide/wip/orbit-guide/%s/stick/depth.mp4", sizeStr), ArtifactVideo},
		{"fit_static_json", "Static Stick Fit", "02-guide/wip/orbit-guide/fit-static.json", ArtifactJSON},
		{"fit_json", "Walker Stick Fit", "02-guide/wip/orbit-guide/fit.json", ArtifactJSON},
	} {
		if art, ok := makeArtifact(absDir, spec.key, spec.label, spec.path, spec.kind); ok {
			appendUniqueArtifact(guideSt, art)
			guideSt.Status = StatusDone
			if mt := fileMtimeISO(filepath.Join(absDir, spec.path)); mt > guideSt.FinishedAt {
				guideSt.FinishedAt = mt
			}
		}
	}

	// --- Stage 5: Orbit Bank (H3 REF2VA orbit clip review.mp4) ---
	bankSt := m.Stages["orbit-bank"]
	clipRel := fmt.Sprintf("work/%s/A/guided/stick-%s/review.mp4", rid, sizeStr)
	if art, ok := makeArtifact(absDir, "orbit_clip_mp4", "H3 REF2VA Orbit Clip", clipRel, ArtifactVideo); ok {
		appendUniqueArtifact(bankSt, art)
		bankSt.Status = StatusDone
		bankSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, clipRel))
	}

	// --- Stage 6: Proxy Mesh (02-guide/wip/mesh-clay/model.glb) ---
	proxySt := m.Stages["proxy-mesh"]
	if art, ok := makeArtifact(absDir, "clay_mesh_glb", "Clay Proxy Mesh (.glb)", "02-guide/wip/mesh-clay/model.glb", ArtifactMesh); ok {
		appendUniqueArtifact(proxySt, art)
		proxySt.Status = StatusDone
		proxySt.FinishedAt = fileMtimeISO(filepath.Join(absDir, "02-guide/wip/mesh-clay/model.glb"))
	}
	if art, ok := makeArtifact(absDir, "mesher_txt", "Mesher Provenance", "02-guide/wip/mesh-clay/mesher.txt", ArtifactText); ok {
		appendUniqueArtifact(proxySt, art)
	}

	// --- Stage 7: Rig & Cloth (02-guide/scaffold/scaffold.glb & scaffold.json) ---
	rigSt := m.Stages["rig"]
	if art, ok := makeArtifact(absDir, "scaffold_glb", "Rigged Scaffold (.glb)", "02-guide/scaffold/scaffold.glb", ArtifactMesh); ok {
		appendUniqueArtifact(rigSt, art)
		rigSt.Status = StatusDone
		rigSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, "02-guide/scaffold/scaffold.glb"))
	}
	if sdoc, ok := readJSONMap(filepath.Join(absDir, "02-guide/scaffold/scaffold.json")); ok {
		if art, ok := makeArtifact(absDir, "scaffold_json", "Scaffold Rig Report", "02-guide/scaffold/scaffold.json", ArtifactReport); ok {
			appendUniqueArtifact(rigSt, art)
		}
		if jn, ok := int64Val(sdoc, "joints"); ok {
			rigSt.Metrics["joints"] = jn
		}
		if tris, ok := int64Val(sdoc, "triangles"); ok {
			rigSt.Metrics["triangles"] = tris
		}
		if hz, ok := floatVal(sdoc, "head_zone_on_head"); ok {
			rigSt.Metrics["head_zone_on_head"] = hz
			if hz >= 0.97 {
				rigSt.Gate = "pass"
			} else {
				rigSt.Gate = "warn"
			}
		}
		if vy, ok := floatVal(sdoc, "view_yaw"); ok {
			rigSt.Args["view_yaw"] = vy
		}
	}
	if creatureKind != "" {
		rigSt.Args["rig"] = creatureKind
	}

	// --- Stage 8b: Splat Prep (r1-data/views.json & scaffold outline score) ---
	if prepSt := m.Stages["splat-prep"]; prepSt != nil {
		viewsRel := fmt.Sprintf("work/%s/A/bake/r1-data/views.json", rid)
		if art, ok := makeArtifact(absDir, "r1_views_json", "Calibrated r1 Views", viewsRel, ArtifactJSON); ok {
			appendUniqueArtifact(prepSt, art)
			prepSt.Status = StatusDone
			prepSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, viewsRel))
		}
		scoreRel := fmt.Sprintf("work/%s/A/bound/score/scores.json", rid)
		if scDoc, ok := readJSONMap(filepath.Join(absDir, scoreRel)); ok {
			if mean, ok := scDoc["mean"].(map[string]any); ok {
				if meshM, ok := mean["mesh"].(map[string]any); ok {
					if iou, ok := floatVal(meshM, "iou"); ok {
						prepSt.Metrics["alignment_iou"] = iou
						if iou >= 0.80 {
							prepSt.Gate = "pass"
						} else {
							prepSt.Gate = "warn"
						}
					}
				}
			}
			if art, ok := makeArtifact(absDir, "bound_scores_json", "Scaffold Alignment Score", scoreRel, ArtifactReport); ok {
				appendUniqueArtifact(prepSt, art)
				prepSt.Status = StatusDone
			}
		}
	}

	// --- Stage 9b: Splat Bake (bound-cleaned + runtime sizes) ---
	if bakeSt := m.Stages["splat-bake"]; bakeSt != nil {
		bcRel := fmt.Sprintf("work/%s/A/bound/bound-cleaned/splat.npz", rid)
		if art, ok := makeArtifact(absDir, "bound_400k", "Bound 400k Splat (.npz)", bcRel, ArtifactSplat); ok {
			appendUniqueArtifact(bakeSt, art)
			bakeSt.Status = StatusDone
			bakeSt.FinishedAt = fileMtimeISO(filepath.Join(absDir, bcRel))
		}
		scoreRel := fmt.Sprintf("work/%s/A/bound/sizes/%dk-face-share-cleaned/score.json", rid, primaryK)
		if bsc, ok := readJSONMap(filepath.Join(absDir, scoreRel)); ok {
			if art, ok := makeArtifact(absDir, "size_score_json", fmt.Sprintf("%dk Bake Score", primaryK), scoreRel, ArtifactReport); ok {
				appendUniqueArtifact(bakeSt, art)
			}
			if psnr, ok := floatVal(bsc, "heldout_psnr"); ok {
				bakeSt.Metrics["heldout_psnr"] = psnr
			} else if psnr, ok := floatVal(bsc, "psnr"); ok {
				bakeSt.Metrics["heldout_psnr"] = psnr
			}
			if g, ok := int64Val(bsc, "gaussians"); ok {
				bakeSt.Metrics["gaussians"] = g
			}
		}
		graftRel := fmt.Sprintf("work/%s/A/bound/sizes/%dk-graft/splat.npz", rid, primaryK)
		if art, ok := makeArtifact(absDir, "graft_splat", fmt.Sprintf("%dk Grafted Splat (.npz)", primaryK), graftRel, ArtifactSplat); ok {
			appendUniqueArtifact(bakeSt, art)
			bakeSt.Status = StatusDone
		}
	}

	// --- Stage 10b: Splat Export (playable + Engine final GLB + inset core) ---
	if expSt := m.Stages["splat-export"]; expSt != nil {
		for _, spec := range []struct {
			key, label, path string
			kind             ArtifactKind
		}{
			{"playable_json", "Workbench Playable Manifest", "09-game/bound/playable/character.json", ArtifactJSON},
			{"final_glb", fmt.Sprintf("Engine Skinned Splat (%s.glb)", m.ID), fmt.Sprintf("09-game/bound/final/%s.glb", m.ID), ArtifactMesh},
			{"final_core_glb", fmt.Sprintf("Inset Core (%s.core.glb)", m.ID), fmt.Sprintf("09-game/bound/final/%s.core.glb", m.ID), ArtifactMesh},
			{"final_glb_json", "Engine GLB Report", fmt.Sprintf("09-game/bound/final/%s.glb.json", m.ID), ArtifactReport},
			{"final_core_json", "Inset Core Report", fmt.Sprintf("09-game/bound/final/%s-core.json", m.ID), ArtifactReport},
		} {
			if art, ok := makeArtifact(absDir, spec.key, spec.label, spec.path, spec.kind); ok {
				appendUniqueArtifact(expSt, art)
				expSt.Status = StatusDone
				if mt := fileMtimeISO(filepath.Join(absDir, spec.path)); mt > expSt.FinishedAt {
					expSt.FinishedAt = mt
				}
			}
		}
		if gdoc, ok := readJSONMap(filepath.Join(absDir, fmt.Sprintf("09-game/bound/final/%s.glb.json", m.ID))); ok {
			if sp, ok := int64Val(gdoc, "splats"); ok {
				expSt.Metrics["splats"] = sp
			}
			if jn, ok := int64Val(gdoc, "joints"); ok {
				expSt.Metrics["joints"] = jn
			}
		}
	}
}
