# MHGU Skin Exporter

A Blender add-on that turns a humanoid model (FBX, glTF/GLB, VRM, XNALara/XPS, Valve SMD, or a .blend) into a skin for
[Skin Loader](https://gamebanana.com/mods/744723), the Monster Hunter Generations Ultimate mod that shows a custom
model on your hunter. It works on Nintendo Switch, Eden, Ryujinx and MHGURecomp.

You bring the model; the add-on fits it onto the hunter's skeleton and writes the files Skin Loader reads.

## Requirements

- Blender 4.2 or later
- Your own copy of Monster Hunter Generations Ultimate 1.4.0, with its RomFS on your PC. The add-on reads the
  hunter's skeleton, two armor materials and a helm's hair table from it. No game files come with the add-on.
  - Ryujinx: right-click the game > Extract Data > RomFS
  - Eden / yuzu: right-click the game > Dump RomFS
  - MHGURecomp: point it at the MHGURecomp folder (it finds `build/data/romfs` or `data/romfs` itself)
- In the game: [Skin Loader](https://gamebanana.com/mods/744723) and [Purple-lib](https://gamebanana.com/mods/740376)
- For VRM files: the [VRM add-on for Blender](https://vrm-addon-for-blender.info/). XNALara / XPS and Valve SMD
  models need nothing extra: the add-on imports them itself.

## Install

1. Download `mhgu_skin_exporter-<version>.zip`.
2. In Blender: Edit > Preferences > Get Extensions > the arrow in the top right > Install from Disk, and pick the zip.
3. In the add-on's preferences, set **Game RomFS** to your RomFS folder (the one holding `nativeNX`).

## Use

1. Import your model as you normally would (File > Import > FBX / glTF / VRM), or open your .blend. For
   XNALara / XPS models use File > Import > **XNALara / XPS (.mesh, .ascii, .xps)**: it reads `.mesh`, `.mesh.ascii`
   and `.xps` files with their bones, weights and diffuse textures (the textures must sit next to the model).
   For Valve Source models use File > Import > **Valve SMD / QC (.smd, .qc)**: pick the `.qc` to bring in every
   model part it lists and find the textures through its `$cdmaterials` folders, or a single `.smd`. Textures must
   be PNG / TGA / JPG (convert VTF first, e.g. with VTFEdit); DMX parts are not read.
2. Set it up the way it should look: shape keys at the values you want, and hide anything you don't want in the
   game (props, alternative outfits). **What is visible in the viewport is what gets exported.**
3. Open the sidebar in the 3D View (N) > **MHGU Skin**.
4. Press **Detect Bones** under *Bones*. Check that the hips, spine, chest, neck, head, arms and legs are filled
   in; pick any missing or wrong ones from the drop-downs.
5. Set the name, which hunter it is for (female, male or both) and the texture size.
6. Press **Preview Fit**. A *MHGU Skin Preview* collection appears next to your model: your model fitted to the
   hunter, and the hunter's own body in grey. Check that it looks right, then delete the collection.
7. Press **Export** (or File > Export > MHGU Skin (Skin Loader)) and pick a folder.

You get one folder per hunter, for example `My Skin (F)` and `My Skin (M)`. Copy them into
`skin-loader-skins/romfs/nativeNX/arc/skins/` in the game's mod folder (or export straight there), start the game,
and pick the skin in **Options > Mod Options > Skin Loader > Hunters**. On the first start Skin Loader converts the
skin into your save and shows a message about it; that is normal.

The skin's gender has to match your hunter's: a female skin only shows on a female hunter. "Both" makes two
versions from the same model.

## Command line

`cli.py` does the same without the UI, for batch work:

```
blender -b --factory-startup --python cli.py -- model.fbx --romfs "D:/MHGU/romfs" --name "My Skin" --out out
```

XNALara / XPS files (`model.mesh`, `model.mesh.ascii`, `model.xps`) and Valve `model.qc` / `model.smd` work here too.

Options: `--sex both|f|m`, `--tex 512|1024|2048`, `--size 1.0`, `--neck 0.25`, `--bone role=BoneName` (override a bone),
`--textures DIR` (find missing texture files), `--skip-untextured`, `--preview preview.blend`. VRM files need the
VRM add-on, so run those without `--factory-startup`.

## What it does

- **Bones.** The hunter has 20 bones: hips, spine, chest, neck, head, shoulders, upper arms, forearms, hands, thighs,
  shins and feet. Bone names are recognised in the Unity, VRM, Mixamo, MMD (Japanese), XNALara / XPS, Valve Biped, Blender /
  Rigify, Unreal and 3ds Max Biped styles, and VRM humanoid data is used when the model has it. When the names say
  nothing (game rips with bones called `Bone10`, `Bone11` ...), the bones are found by the skeleton's shape: the
  chains that reach the floor in a few long bones are the legs, the ones that reach farthest sideways and end in
  fingers are the arms, and the head is the bone above the shoulders that carries the most skin weight. Every other bone (fingers, toes, hair,
  skirt, tail, accessories) follows its nearest mapped parent.
- **Fit.** The model is scaled to the hunter, then each limb is turned and stretched onto the hunter's: A-pose arms
  come out in the hunter's T-pose, and joints line up with the hunter's so the game's animations bend the model in
  the right places. The torso is stretched without tilting, and the pelvis (with any skirt) follows the hip joints.
- **Materials.** Each material's colour texture is used (the Base Color input, or the most likely image in custom
  node setups such as MToon). Textures with transparency are drawn alpha-tested; the rest opaque. A material without
  a texture gets its flat colour, except glass-like ones (names with glass, lens, ...), which are left out: importers
  often turn see-through glass into opaque white.
- **Pieces.** The whole model goes in the body piece. The helm, arms, waist and legs get invisible stand-ins, so none
  of your real armor shows, and the helm hides the hunter's own hair.

## Limits

- **No physics.** Hair, skirts, coats and tails move stiffly with the bone they hang from. Legs can clip through a
  long skirt when running.
- **Proportions change.** Limbs are stretched to the hunter's lengths, so a model with short arms gets longer
  ones. The torso-to-leg ratio always becomes the hunter's, because the joints have to sit at the hunter's hip,
  knee, ankle and shoulder heights for the animations to bend the model in the right places: a leggy model gets
  a longer torso and shorter legs. The torso stretches evenly as one piece, wherever the rig's chest bone sits.
  The neck is the exception: **Neck Length** (default 0.25) keeps most of the model's own neck, because the
  hunter's is far longer than an anime model's. At 1 the head sits exactly on the hunter's head joint and the neck
  looks stretched; lower values sit the head lower, and the game then turns it around a point slightly inside
  the lower head.
- **No normal or specular maps.** MHGU armor has none; only the colour texture is used. With Skin Loader's default
  *Unlit* lighting that is all that shows anyway.
- **Textures** are square, 1024 by default. Larger textures and very heavy models use more of the game's memory;
  start small.
- The hunter's face should stay hidden under the skin's head; this has not been checked on many models.

## Troubleshooting

- *"No MHGU RomFS at ..."*: the folder must contain `nativeNX/arc/player/com/f/001/body.arc`.
- *"Bones not found"*: pick them in the Bones panel. Finding bones by shape needs a standing model in T- or
  A-pose; check its picks after Detect Bones, especially the head and hands on models with many hair or cloth bones.
- *Texture could not be loaded*: Blender can't find the image file. File > External Data > Find Missing Files.
- *A part is white or a flat colour*: its material has no image texture in Blender. Give the material's Base Color
  an image texture, or hide that mesh.
- *Something sits in the wrong place*: run Preview Fit and check the bone list; a wrong bone (for example a
  twist bone picked as the forearm) shows up there.

## Credits

- File formats: [RevilLib](https://github.com/PredatorCZ/RevilLib) and the
  [MH4U Port](https://github.com/Scrimas/MH4U-port-to-MHGU)'s MHGU tools.
- [Skin Loader](https://gamebanana.com/mods/744723) and Purple-lib by PurplefinNeptuna.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
