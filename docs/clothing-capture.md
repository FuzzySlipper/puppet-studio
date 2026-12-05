# Clothing capture: dressing the parametric body through an image-to-mesh pass

**Status:** steps 4–6 prototyped in `experiments/rusty-human` (2026-12-04, commit 3e47adb).
Registration, per-vertex measurement, shell rebuild and grading work on a synthetic round
trip; hanging pieces and the render/dress/mesh steps are not built. See that repo's
`docs/clothing-capture.md` for what runs and its known gaps.
**Depends on:** a parametric base body in canonical `mannequin.json` space
([parametric-proxy-spec.md](parametric-proxy-spec.md)), currently being explored outside
this repo in `experiments/rusty-human`.

## The idea in one paragraph

Draw our own parametric body, have an image model dress it, and give the dressed images
to an image-to-mesh model. Then cut the clothing back off the mesh it returns. Because the
body underneath is one we built and know exactly, cutting is mostly arithmetic: whatever
stands outside the known body is clothing. The cut clothing is then used one of two ways.
Where its shape is good enough, it is used directly. Elsewhere it is a 3D guide that
parametric clothing is measured from. A virtual tailor, in other words: the mesher sews a
rough garment on a mannequin whose shape we already know, and we take its measurements.

Two small public tools, [MeshShears](https://github.com/khelevaster-ship-it/Meshshears) and
[MeshTailor](https://github.com/khelevaster-ship-it/MeshTailor), show the same shape of
workflow. MeshShears cuts a fused AI-generated character (body, clothes and props as one
mesh) into pieces, and MeshTailor rebuilds those pieces as clean garments fitted to a
body. Their READMEs are the quickest way to picture what this page means. The difference
here is that our body is known before the mesher runs, so the cut that MeshShears does by
hand painting (with a SAM-based piece finder) can be computed.

## Why

The Hunyuan3D-2mv proxy gives us clothing volume for free: robes, capes, pauldrons, boots
and big hair arrive in one mesh. It also gives us noise we spend a lot of time on: joint
and socket drift across outfits, melted hands, wrist asymmetry, and a surface nobody can
edit or reason about (measured in [parametric-proxy-spec.md](parametric-proxy-spec.md)).
A parametric body fixes the body side, but a bare body leaves the silhouette short of
every painted outfit, and capes and robes matter most for our characters.

Parametric clothing authored straight from a 2D reference has gone poorly before. A
picture does not say how deep a cape sits off the back, how a skirt flares behind the
legs, or how far a pauldron stands off the shoulder, so the shape has to be invented. With
a 3D guide the problem changes from design to measurement. Measurement is something the
rusty-human experiment has already shown works: its measured recipe takes cross-sections
of a reference mesh and stores them as an editable recipe, and on the MakeHuman HM08 body
it brought mean trunk error from 41 mm to about 1 mm. Pointed at a robe's sections from
waist to hem, the same machinery gives a parametric skirt fitted to a real shape.

## Where it sits

```text
parametric body ──► dress (image edit) ──► image-to-mesh ──► register body ──► cut ──► outfit pieces
       │                                                                                  │
       └──────────────────────────── dressed proxy = body + pieces ◄─────────────────────┘
                                              │
                                  orbit guide, rig, VDTM pack
```

- **Upstream:** the base body. It must carry its own rig, skin weights, part labels and a
  surface parameterization (part, station along the part, angle around it), which a lofted
  body has by construction.
- **Downstream:** the dressed body replaces the Hunyuan proxy in `proxy-mesh`. Because the
  orbit guide can be drawn from the same dressed body, the paintings start from the same
  shape the proxy has. That is what the `--refine` pass does today by redrawing the guide
  from the proxy, and here it comes without a second orbit run.
- **Relatives in this repo:** the 2D wardrobe (`studio/puppet_studio/wardrobe.py`) does the
  flat version of this. It dresses a base painting with a Qwen-Image edit, recolours bare
  skin magenta, and cuts outfit layers along the base's part labels. The cloth rig
  (`studio/puppet_studio/orbit_cloth.py`) already defines the hanging piece types this
  page produces: `robe_skirt`, `cape`, `tabard`, `sleeves` and `long_hair_hood`.

## Steps

### 1. Render the body

Render the parametric body in its rest pose from the views the mesher wants (Hunyuan3D-2mv
takes four: front, left, back, right) and from the orbit cameras. For each view, save
colour, depth and normals.

Paint the body a flat, unusual colour that no garment will use (the wardrobe's magenta
works). In every later image, that colour means bare body, which gives the cut a second
signal beside geometry.

### 2. Dress it

An image edit dresses each render from an outfit description, conditioned on the body's
depth and pose so that pose and proportions survive. Everything later depends on this
step keeping our body. If the edit lengthens a leg or turns a shoulder, registration has
to absorb it.

The views must agree with each other. Options, in the order to try them:

1. Dress all four views in one image (a 2×2 sheet), so the model sees them together.
2. Dress the front, then dress each other view with the front as a reference.
3. Dress the front only and let a multi-view generator make the others.

### 3. Mesh it

Run the dressed views through the image-to-mesh model (Hunyuan3D-2mv through ComfyUI, as
`proxy-mesh` does now). Keep the raw mesh and its texture. Expect a closed solid: capes
fused to the back as a slab, the space under the arms and between the legs filled, no
inner surfaces.

### 4. Register the body

Fit our body to the raw mesh: first scale and placement, then small pose corrections,
then the body's own proportion parameters. Fit to the regions that should still be bare,
using the flat skin colour to find them (face, hands, any exposed skin), and to the
overall silhouette. Clothing is not used as evidence for the body.

Report the residual on the bare regions in millimetres. A large residual means the dress
step changed the body, and the capture should be redone, not cut.

### 5. Cut

For every vertex of the raw mesh, take its signed distance to the registered body and its
texture colour. A vertex is clothing when it stands more than a few millimetres outside
the body and is not body-coloured. Smooth the labels over the mesh with a graph cut, so
the boundary is a clean line rather than speckle.

Split clothing into pieces by connectivity and by the body part underneath (each body
triangle knows its part). Then sort each piece into one of three kinds, below. The sort is
by rules first (distance from the body, which body part, whether the piece bridges two
parts), with a person or agent able to override it in the Studio.

### 6. Represent each piece

**Shell: close-fitting layers** (tunic, shirt, sleeves, trousers, boot shafts, gloves). A
shell is stored as an offset over the body's own surface parameterization: for each
(part, station, angle), how far the cloth stands off the skin. It has no topology of its
own. It inherits the body's rig, weights and UV layout, and it follows the body when the
body's proportions change. That last property is what lets one outfit fit many bodies.

**Hanging: cloth that leaves the body** (robe skirts, capes, long coats, tabards, wide
sleeves). These bridge gaps the body does not have, so they cannot be an offset. Each
becomes its own loft, hung from a ring on the body (waist, shoulders, wrist) and measured
from the raw volume with the same cross-section method as the body recipe. They are
rigged with the matching `orbit_cloth` piece type. For a cape, the mesher's slab gets a
cutting surface between cape and back so the cape can move.

**Rigid: gear that does not bend** (pauldrons, helmets, bracers, buckles, boot soles,
pouches). The mesher's geometry is used directly after cleanup and decimation, attached
to one bone through a socket. Noise matters least here, because a rigid piece is never
deformed.

A piece can be promoted from shell to hanging when its offset gets too large, which marks
the point where cloth stops following the skin.

### 7. Assemble

The dressed proxy is the body plus its pieces, merged into one mesh for VDTM with part
labels kept. For VDTM, the paintings supply surface detail, so the proxy only needs the
right volume and silhouette. A smoothed shell is enough there even where the raw mesh is
rough.

## What an outfit keeps

A proposed folder layout, beside the character or in a shared outfit library:

```text
outfits/<id>/
  outfit.json            spec, description, body it was captured on, piece list and kinds
  capture/
    views/               body renders and dressed images, each with its edit record
    raw.glb              the mesher's output, untouched
    registration.json    fitted body parameters and the bare-region residual
    labels.json          per-vertex clothing labels and piece ids
  pieces/
    <piece>.shell.json   offset field over body coordinates
    <piece>.loft.json    measured sections, attachment ring, cloth piece type
    <piece>.glb          rigid gear, with its socket
```

Raw captures are kept, so a better cut or fit can be rerun without paying for the dress
and mesh steps again. Each step is a stage with explicit inputs and outputs, so captures
show in Pipeline Lineage like any other run.

## How we judge it

- **Registration:** residual on bare regions, in mm. This gates whether the cut runs.
- **Cut:** fraction of raw clothing surface assigned to a piece, and how far the cut line
  is from the colour boundary where both are visible.
- **Fit:** distance from each shell or loft to the raw volume, in mm per region, measured
  the way rusty-human compares its recipe to HM08.
- **Proxy:** multi-view silhouette IoU of the dressed proxy against the orbit cutouts. The
  target is the same 0.92 or better as the parametric proxy spec, along with its zero
  joint and socket drift across outfits.
- **Grading:** the outfit put on two other bodies (a heavier and a slighter one) has no
  cloth inside the body in the rest pose or under the VDTM clips.
- **In motion:** the clip rows of `orbit_vdtm_report` and a look in the Studio, judging the
  worst region rather than the mean.

## Risks and open questions

- **The dress step may not keep our body.** This is the main risk. Depth and pose
  conditioning should hold it, but it needs measuring early, on several outfits, before
  anything downstream is built.
- **Multi-view agreement.** The four dressed views must describe one garment. Which of
  the dressing options in step 2 holds up is unknown.
- **Invented detail.** The mesher adds folds, merges belts into cloth and thickens edges.
  Fitted shells and lofts smooth that away, which suits a coherent result over a faithful
  one. Rigid pieces keep whatever the mesher made, so they need a check.
- **Layering.** A belt over a tunic, a strap over a cloak: pieces that sit on other pieces
  rather than the body. The first version treats the outermost surface as the garment and
  rigid gear as sitting on it; true layered cloth is later.
- **Non-humanoids.** Wolves and gargoyles have no parametric body yet, so they stay on the
  Hunyuan proxy.
- **Shell to hanging threshold.** Where a tunic hem stops being a shell and becomes a skirt
  is a judgement call; start with a fixed offset and revisit it on real outfits.

## Order of work

1. Base body in canonical space with rig, part labels and surface coordinates (in progress
   in rusty-human).
2. Dress and mesh one outfit by hand through the existing ComfyUI hosts, and measure the
   registration residual. This answers the main risk before anything else is built.
3. Automatic cut by distance and colour, with the labels shown in the Studio.
4. Shell fitting for close layers, then the dressed proxy through the VDTM pack on the
   placeholder-art figures.
5. Hanging lofts for robe skirts and capes, rigged with `orbit_cloth`. Cloth is high
   priority, so this follows straight after shells.
6. Rigid gear on sockets.
7. Grading onto other bodies and an outfit library for the creation kit.
