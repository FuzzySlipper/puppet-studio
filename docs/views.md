# Views: what a figure should look like for where it appears

Every painting of a character has a camera in it: how high the eye is, and which way the
figure is turned. When that camera doesn't match the place the figure is shown, the art
looks off even when it's well painted. A foe that faces the party head-on in a
first-person fight looks like it's fighting the player; the same foe turned to the side
looks like it's fighting someone off screen. A figure standing in a rigging pose (arms
held out from the body) looks like a mannequin in any of them.

This page says which view to paint for each place a puppet appears, what the rest and
action poses should be, what a cut-out puppet can and can't do in that view, and which
template gives it. Pick the view first, then the template. The style (`styles/`) is a
separate choice: any view can be painted in any style.

The general theory of viewpoint in 2D games (floor projections, oblique and isometric
views, how famous games mix them) is on the den-wiki page
[Perspective in 2D games](https://wiki.dragonden.stream/wiki/perspective-in-2d-games).
This page doesn't repeat it.

## Which template

| Where the figure appears | Template | The figure faces | Rusty Tales |
| --- | --- | --- | --- |
| First-person lineup: foes in front of the party (Wizardry, Dragon Quest) | `lineup-front` | the viewer | combat `"presentation": "first_person"` |
| Side-view battle: two sides facing each other (Final Fantasy IV-VI, Darkest Dungeon) | `battle-side` | left (the game mirrors it) | `side_view` |
| Tactical grid, seen from above at an angle (Gold Box) | `tactical-side` | left (the game mirrors it) | `tactical` |
| Walking around a map or town: overworld, overhead CRPG | `walk-overhead` (a turnaround: 5 facings, 8 with mirrors) | every way | `overhead` areas (not wired into the game yet) |
| Portrait | not a puppet: a still | | party cards |
| A rig that must keep its arms clear of the body | `humanoid-armsclear`, `beast-crouched-winged` | right | any, as a fallback |

`puppet-studio templates` lists them. A template's `facing` goes into the rig's
`character.json` and decides which way it moves (below) and which way `tales puppet
export-sheet` says the sheet faces.

## One pose, any view: the 3D skeleton

The view templates keep their pose as a 3D skeleton (`skeleton` in `template.json`), not as
hand-placed 2D points. The template's `view` turns the figure (`yaw`: degrees toward screen
right, so -75 faces left nearly side-on) and raises the camera (`pitch`: degrees looking down).
Projecting the skeleton gives the template's `pose.json` and draws its mannequin back to
front, so far limbs go behind the body. The same pose seen from higher up is a new view with
the same proportions: `tactical-side` is `battle-side` with the camera at 35°. After changing
a skeleton, write its `pose.json` again with `puppet-studio templates --write-pose <id>`.

## Paint wide, pose narrow

Whatever a painting hides, the rig has to invent when that part moves. So a side-view
figure is painted mid-sprint: the near arm swung forward with the elbow bent, the far arm
swung back, the front knee up and the back leg stretched out behind. Nothing hides any of
the four limbs, and a sprint is a pose the image model knows well, so it paints it
naturally (an earlier version held the arms straight out level and came out stiff). The
legs are cut into parts of their own (template `"legs": "parts"`: thigh and shin on each
side), and the rig turns arms and legs into the fighting stance it stands in: the
skeleton's `rest` pose, kept in `character.json` `rest_pose` as the direction each bone
points. The far limbs swing behind the body, which hides them the way a painting would.
Judge the rig preview beside each draft, not the painting.

The rest stance keeps the knees bent. The rig lifts or lowers the whole figure so its
lowest foot stands on the painted ground, and as the body winds up and lunges, the hips
move and each leg turns at hip and knee to keep its foot where it stands. A nearly
straight leg couldn't follow the hips, so the bend is what keeps the feet planted.

This only works when the limbs swing across the picture, so these templates turn the figure
nearly side-on (75°). In a three-quarter view, limbs swung forward and back would cross the
chest.

Seen side-on, the pose detector gets limbs mixed up in two ways, and measuring fixes both
(`measurement.json` `report`):

- It can give one shoulder the other arm's elbow, so both upper arms run across the chest
  and the cut gives chest to the arms. When re-pairing a joint makes a limb's bones
  clearly shorter, measuring re-pairs it (`untangled`).
- It can call the near arm the far one. When swapping left and right matches the
  template better, measuring swaps them (`sides_swapped`).

The off hand rests up as a guard: its arm goes behind the body and only the fist shows,
ahead of the chest, so no stray hand hangs out behind the back.

## Words

Plain meanings for the terms this page and the templates use. Projection terms (oblique,
dimetric, isometric, plan, elevation) are in the wiki page's glossary.

- **Camera, viewpoint.** Where the viewer's eye is relative to the figure. Every
  painting has one, even when nobody chose it.
- **Eye level.** The camera is at the height of the figure's eyes or chest, looking
  straight ahead. You see a sliver of the tops of the feet and almost none of the floor.
  The **horizon line** (where the floor would meet the sky) crosses the figure at that
  height.
- **High angle, looking down.** The camera is above, looking down. You see the tops of
  the head and shoulders, and the legs look shorter. **Low angle** is the opposite: it
  makes a figure look big and threatening.
- **Front view (head-on).** The figure faces the viewer squarely, and both sides of the
  body show equally.
- **Three-quarter view.** The figure is turned about 45° from the viewer: you see its
  face and chest and one side. Most game character art is three-quarter. The **near
  side** (near arm, near leg) is toward the viewer; the **far side** is partly hidden
  behind the body.
- **Profile (side view).** Turned 90°: one eye, the nose against the background.
- **Picture plane.** The flat surface of the picture itself. Motion **in the picture
  plane** is up, down, left, right and turning like a clock hand. Motion **out of the
  picture plane** is toward or away from the viewer, or turning around.
- **Foreshortening.** Something pointing toward the viewer looks shorter than it is: a
  fist punched at the camera hides the forearm behind it. A painting can show it; a
  cut-out part can't do it by moving.
- **A-pose, T-pose.** Arms held out from the body (A: angled down, T: straight out).
  They're for rigging and 3D models, so nothing touches. In a game scene they read as a
  mannequin, not a character.
- **Ready stance, fighting stance.** Knees bent, weight low, hands up or forward, the
  way someone stands just before they act. This is what a rest pose for a fight should
  be.
- **Weight, contrapposto.** A body at rest leans its weight on one leg, so the hips and
  shoulders tilt against each other. It's what keeps a standing figure from looking stiff.
- **Line of action.** One imagined curve through the body from head to feet that the pose
  follows. A clear line reads at a glance; a straight vertical one looks posed.
- **Silhouette.** The figure filled in black. A good one tells you what the figure is
  and what it's doing without detail: weapon, hands, head and stance should break the
  outline, not hide inside it.
- **Footpoint, anchor.** The point between the feet where the figure touches the ground.
  The game places figures by it, so the feet must be in the picture.
- **Mirroring, flipping.** Drawing the picture left-right reversed so the figure faces the
  other way. Cheap and common; it also swaps which hand holds the weapon.
- **Overlap, occlusion.** One part in front of another (an arm across the chest). It
  used to tear a puppet when the arm moved, because nothing was painted behind it.
  See-through backfill now paints what's behind, so overlap is fine with
  `backfill: seethrough`.
- **Heads tall.** Proportion measured in head-heights. A realistic adult is about 7½; a
  heroic one about 8; a cute overworld sprite ("chibi") 2-3.

## The rule for puppets: they move in the picture

A puppet is cut-out parts on pivots. A part can turn in the picture plane, move, grow or
shrink, and be swapped. It can't turn toward or away from the viewer, and the figure
can't turn around. So:

- Choose a view where the action happens across the picture. A side view is the best fit:
  wind-ups, swings, lunges and recoils all move left and right in the picture.
- In a front view, the action comes toward the camera, which a puppet can only fake. It
  grows a little as it lunges (looming) and swings across its own body (diagonally or
  sideways), never in an overhead chop straight at the camera.
- A view that needs several facings (walking around a map) is several pictures painted
  together, each its own rig (`walk-overhead` below).

## First-person lineup

**Where.** Rusty Tales `first_person` combat: the camera is the party's eyes, nearly level
(4° down), and the foes stand in a row in front of it. The party appears only as UI
cards. Games: the Wizardry series' monster pictures, Dragon Quest battles, Might and
Magic, Eye of the Beholder.

- **Camera.** Eye level. The horizon crosses a human-sized foe at its chest, and the feet
  stand on an unseen floor just below.
- **Facing.** The viewer, head-on or turned at most about 20°. The foe looks at the
  player. Never a side or three-quarter turn, which makes it look like it's fighting
  someone else.
- **Rest pose.** Square to the viewer, knees soft, weight on both feet, hands and weapon
  low in front of the body, close to it but not glued to it. Menace is in the head and
  shoulders leaning forward.
- **Action.** It comes at the player. Its attack looms: the whole figure grows about 10%
  with its feet planted, the weapon arm swings across the body, and it shrinks back as it
  recoils.
- **Silhouette.** Head, shoulders, hands and the weapon's shape should read against the
  backdrop. Symmetry is fine (Dragon Quest's foes are nearly symmetric).
- **Puppet.** `lineup-front` (`facing: viewer`). Use `backfill: seethrough`: the arms sit
  near the body. Draft previews use the smear backfill, so they may warn PS08 (an arm
  lying along the body). Read that warning as "needs See-through", not "bad draft".
- **Export.** `export-sheet` marks the sheet as facing left. First-person combat turns
  foes to face left, so a figure facing the viewer is never mirrored.
- **Avoid.** Arms spread wide, a three-quarter side turn, a low camera that looks up its
  nose, or an attack pose painted into the rest pose.

## Side-view battle

**Where.** Rusty Tales `side_view` combat. The camera is a little above eye level (12°
down); foes stand on the left facing right and the party on the right facing left, so
the game mirrors whichever figures face the wrong way. Games: Final Fantasy IV-VI battle
sprites, Darkest Dungeon (whose heroes are cut-out puppets), Octopath Traveler's
battles.

- **Camera.** Slightly above eye level: a little of the tops of the shoulders, the feet
  planted on a floor line.
- **Facing.** Nearly side-on, turned toward the enemy with the chest a little toward the
  viewer (75°). Enough of the face shows to read who it is.
- **Rest pose.** A fighting stance: front foot forward, knees bent, weight on the back
  foot. The near arm holds the weapon hand forward at waist height; the far arm is lower,
  mostly hidden behind the body.
- **Action.** Across the picture toward the enemy: wind up back, lunge and strike
  forward, recoil back. This is what puppets do best.
- **Silhouette.** The weapon and front hand break the outline toward the enemy; the back
  is a clean curve.
- **Puppet.** `battle-side` (`facing: left`), painted as a sprint and posed into a stance
  (above), with its legs as parts. It faces left because puppet-studio puts the weapon in
  the figure's left hand, which faces the viewer when the figure faces left. The motion is
  mirrored to lunge left. Use `backfill: seethrough`: limbs turned into the stance uncover
  body that the sprint covered, and armour or cloth cut into a limb (a pauldron on a raised
  arm) goes back to the body only with See-through's layers.
- **Export.** Marked as facing left; the game mirrors the foes' ranks to face right.

## Tactical grid

**Where.** Rusty Tales `tactical` combat: an orthographic camera 60° down over a grid,
with each figure standing upright on its cell and turned to face the camera. Each side
faces the other, mirrored. Gold Box games (Pool of Radiance and its kin) drew small
side-on combat figures with two facings, left and right, in the same way.

- Use `tactical-side`: the side-battle pose seen from 35° above, so the tops of the head and
  shoulders show and the legs are shorter, and the figure sits on the tilted floor instead
  of floating over it. Painted as a sprint and posed into a stance like `battle-side`.
- At grid size the silhouette matters more than detail: a clear stance and a weapon that
  sticks out.

## Walking views: overworld and overhead CRPG

A figure that walks around a map needs to face where it walks: 4 facings (front, back and
side, mirrored for the other side) or 8 (with the diagonals). A puppet can't turn around,
so each facing needs its own painting, and those paintings must agree on one design.

- **JRPG overworld.** The camera looks steeply down at the map, but the figures are drawn
  nearly upright, about 2-3 heads tall, with a 2-4 frame walk per facing.
- **Overhead CRPG** (Ultima VII, Baldur's Gate). The figures are seen from above: the top
  of the head and shoulders show and the legs are shortened. They stand on their
  footpoint and have 8 facings.

`walk-overhead` makes walkers from one 3D skeleton:

- **A turnaround painting.** The mannequin is the skeleton seen from five facings side by
  side, camera 30° above: facing the viewer, three-quarter front facing left, side facing
  left, three-quarter back, back. Eyes and nose are marked only where the face is toward
  the camera, so the painting knows front from back. One painting of all five keeps the
  outfit and colours the same in every facing. The right-hand facings are the left-hand
  ones mirrored (`turnaround.mirrors`), which makes 8 directions from 5 paintings.
- **A rig per facing.** Picking a draft cuts the painting into its cells and builds each
  one as a rig of its own (`facings/<id>/`), measured and cut with legs as parts, seen
  from its facing (`character.json` `view_yaw`), standing in a relaxed rest pose.
- **One walk, every facing.** The walk cycle is written once on the skeleton in 3D: each
  leg swings from the hip and bends at the knee as it comes through, the arms swing
  against the legs, and the body drops as the legs pass. Each rig plays it as seen from
  its facing: the limb pivots turn, and a limb swinging toward or away from the camera is
  stretched or squashed to the length it looks (foreshortening). From 30° above, a leg
  swinging forward looks a little longer. The `walk` clip is one 16-frame cycle in place.
- **Drafts.** The preview shows all five facings walking side by side.

### Orbit-backed walkers & per-part view banks (`orbit`)

When one turnaround painting drifts across back/side views or when asymmetrical gear (sword and
shield) must never mirror, `puppet-studio orbit` turns a single approved front painting into 8
unmirrored facings and a 24-angle per-part 3D view bank in ~2.5 min (zero clay mesh, zero splat
baking, zero Blender):

- `puppet-studio orbit guide <char> --pitch 25`: renders a native analytic 3D capsule stick-figure
  guide (`shaded.mp4`, `depth.mp4`, `cameras.json`) directly from the template's 3D skeleton and
  widths, with compact spherical fists (`--hands fists|open`) and even ambient lighting.
- `puppet-studio orbit run <char> --comfy HOST:PORT`: runs 73-frame 4-step turbo H3 REF2VA from the
  guide and approved painting (`--guide-from <base>` reuses the base body's exact guide for
  pixel-registered modular outfits and heads; `orbit wardrobe` wraps this per wardrobe item).
- `puppet-studio orbit bank <char>`: cuts a 24-angle 3D-depth-aware part view bank with analytical
  self-occlusion filtering.
- `puppet-studio orbit build <char> [--outfit name=dir] [--head name=dir] [--weapon png] [--mocap name=file.glb[:clip[:r|l]]] [--tex-size 384] [--interp]`:
  compiles one runtime Catchlight `build/orbit.clm` (or `build/orbit_interp.clm` with `--interp`) with
  live bone-local view switching, dynamic 3D `ZOrder`, `facing` (`0..7`), modular `outfit`/`head` swaps,
  3D `weapon` toggle, and built-in + retargeted glTF/GLB mocap clips. Adding `puppet-studio orbit interp <char>`
  + `--interp` computes 5°-step bidirectional optical flow across all 73 H3 frames and emits fold-free
  `6×6` Catchlight `Deform` mesh warps + alpha-compensated cross-fade across compact 12-keyframe part rings
  (~46% less VRAM than 24-angle discrete, eliminating angle-swap pops on slow turns and 300+ px combat figures).
- `puppet-studio orbit bake <char> --clip walk|attack|... --facing all8 [--interp] [--mocap file.glb]`: bakes
  bone-local directional view-bank animations (or 2.5D optical-flow warped animations with `--interp`)
  with dynamic 3D Z-order directly into standard sprite sheets (`sheet.png` + `sheet-manifest.json`).
- `puppet-studio orbit vdtm-proxy <char> --comfy HOST:PORT` + `puppet-studio orbit vdtm-export <char> [--mocap name=file.glb]` + `puppet-studio orbit vdtm-bake <char> [--gpu] --clip ... --facing all8 [--outfit-dir <dir>] [--head-dir <dir>] [--pitch 35] [--weapon <png>] [--mocap <file.glb>]`:
  generates a fast ~20–35 s 4-view `Hunyuan3D-2mv` 3D proxy from the orbit's 4 cardinal cutouts
  with uniform Blender voxel remeshing (eliminating sliver triangles), aligns it to the calibrated
  8-view cutouts, computes topological Laplacian heat-diffusion skin weights onto a 14-bone
  Dual-Quaternion-skinned rig (3-segment curved spine, rigid isolated head/horns, independent
  planted ankles), exports a portable compact binary `.rvdtm` runtime asset (<5 MB VRAM, tight-cropped
  RGBA8 view array + 16-bit rest-depth array + modular body/collar/head triangle slices + sockets +
  skeletal clips) rendered in real time by the zero-unsafe WGSL/wgpu crate `crates/rvdtm` (and
  `puppet-studio-core vdtm-inspect|vdtm-render|vdtm-bake|vdtm-bench|vdtm-batch`), and bakes offline
  sprite sheets on GPU (`--gpu`) or CPU from the exact same `.rvdtm` / proxy asset with zero splat baking.

Not yet: wiring multi-facing walkers directly into Rusty Tales' live `overhead` area renderer.

## Portraits

Head and shoulders, three-quarter, eye level, lit from one side. They are stills, not
puppets (Rusty Tales party cards).

## The rig-safe templates

`humanoid-armsclear` and `beast-crouched-winged` turn the figure three-quarters right with
the arms held out from the body. They came first, when the backfill was a smear of
nearby colour: arms clear of the body never uncover unpainted torso. In a game they look
like a rigging pose. Prefer a view template with `backfill: seethrough`, and keep these
for a figure that can't have See-through layers.

## Reviewing a draft for its view

- Is the camera where the view says (eye level for a lineup, a little above for a side
  battle)? Can you see the feet?
- Does it face the right way: the viewer for a lineup, the enemy for a side battle?
- Is it a stance, with knees bent and weight on a foot, and not a mannequin?
- Does the silhouette show the weapon and hands?
- In the preview, does the motion read: looming at you for a lineup, striking across the
  picture for a side battle?

## Locked references

The reference drafts for each view live in `examples/views/` (serve it and open Drafts).
They use the Wizardry bone guard's subject, colours and sword in each view, so only the
view changes. Once Patch picks one per view, the pick is that view's reference, kept
with its record:

| View | Draft folder | Reference |
| --- | --- | --- |
| First-person lineup | `examples/views/skeleton-lineup-front/` | draft 1002 picked (pose); motion still to redo |
| Side-view battle | `examples/views/skeleton-battle-side/` | round 2 (painted wide) waiting for Patch's pick |
| Tactical grid | `examples/views/skeleton-tactical-side/` | waiting for Patch's pick |
| Walking views | `examples/views/skeleton-walker/` | waiting for Patch's pick |
