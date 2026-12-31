# Daz Optimizer

Daz Optimizer is a Blender add-on for converting DAZ Genesis 9 characters and assets into a game-ready, Unreal Engine-friendly scene. It automates common DAZ-to-Unreal preparation tasks: rig merging and conversion, morph loading, material simplification, eye and facial-hair optimization, Golden Palace baking, texture atlas generation, clothing fitting, FBX export, and animation conversion.

The add-on is intended to be used as a pipeline. The buttons in the **DazOptim** panel become available in the order their prerequisites are completed. Not every operation is required; the appropriate path depends on the character, installed assets, and target game-engine setup.

> **Blender compatibility:** The current code is maintained for Blender 5.3 and Diffeomorphic 5.3. Older versions may work, but they are not guaranteed to have a compatible API.

## Contents

- [What the add-on creates](#what-the-add-on-creates)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Using the DazOptim panel](#using-the-dazoptim-panel)
  - [Character pipeline](#character-pipeline)
  - [Morph and bone tools](#morph-and-bone-tools)
  - [Materials and texture tools](#materials-and-texture-tools)
  - [Eyes, eyebrows, and lashes](#eyes-eyebrows-and-lashes)
  - [Golden Palace](#golden-palace)
  - [Mesh merging and UV tools](#mesh-merging-and-uv-tools)
  - [Clothing](#clothing)
  - [UE5 rig conversion](#ue5-rig-conversion)
  - [Exports](#exports)
  - [Animation tools](#animation-tools)
  - [Utilities](#utilities)
- [Morph profiles](#morph-profiles)
- [Texture atlas and UV layout](#texture-atlas-and-uv-layout)
- [UE5-ready export workflow](#ue5-ready-export-workflow)
- [Generated files](#generated-files)
- [Customizing supported assets](#customizing-supported-assets)
- [Troubleshooting](#troubleshooting)

## What the add-on creates

Depending on the selected pipeline steps, Daz Optimizer can:

- Import a DAZ character through Diffeomorphic.
- Merge DAZ body parts and rigs.
- Add or reshape skeleton bones.
- Generate and transfer shape-key morphs.
- Replace complex DAZ materials with a small set of image textures.
- Optimize eyes, eyelashes, eyebrows, and mouth geometry.
- Bake and simplify Golden Palace or genital assets.
- Create a texture atlas and remap the body UVs.
- Fit DAZ clothes to the character.
- Convert the DAZ skeleton to a Manny or Quinn-compatible UE5 hierarchy.
- Export body, clothes, hair, geografts, cum, and animations as separate FBX files.

The operations are destructive Blender operations in many cases. Save a `.blend` file before processing and keep a copy of the original import when you need to retry a step or export an alternate variant.

## Requirements

- **DAZ Studio**.
- **DAZ character and assets** with a valid `.duf`/`.dsf` scene.
- **Diffeomorphic DAZ Importer** installed in Blender.
- **Blender 5.3** for the maintained setup.
- A saved Blender `.blend` file. Several later operators use the `.blend` location as the working directory.
- Python modules used by the add-on:
  - `Pillow` for texture and image operations.
  - `SciPy` for custom-rig KDTree and hair-rig calculations.
  - `NumPy`, which is already required by Blender and Diffeomorphic.

Optional GPU baking:

- Enable a supported GPU renderer in **Edit > Preferences > System**.
- Configure Cycles to use CUDA or OptiX if available.

## Installation

### Recommended: download the ready-to-install ZIP

A ready-to-install add-on ZIP is available on [Gumroad](https://pantydragon.gumroad.com/l/cksaa). This is the simplest installation method and includes the add-on resources, so users do not need to manually copy the repository or set up individual folders.

1. Download the ZIP from the Gumroad page.
2. In Blender, open **Edit > Preferences > Add-ons**.
3. Select **Install from Disk** and choose the downloaded ZIP.
4. Enable **Object: Daz Optimizer** in the add-on list.

Do not extract the ZIP into Blender's add-on directory before installing it through Blender. If using the source repository instead, follow the manual installation steps below.

### 1. Install and configure DAZ/Diffeomorphic

1. Install DAZ Studio and download your character and its required assets.
2. Install Diffeomorphic for Blender and enable it in Blender's add-on preferences.
3. Save a DAZ scene as `.duf` using the character, clothes, hair, geografts, and morphs you intend to export.
4. Use Diffeomorphic to create an appropriate `.dbz` file/import setup for that scene.

Keep the `.duf`, `.dbz`, downloaded textures, and related DAZ content together or in paths that Blender and Diffeomorphic can access.

### 2. Install Daz Optimizer

The add-on folder must be named `DazOptim` for the resource loader to find its bundled rigs, masks, morph metadata, clothes metadata, and textures.

Place the repository at:

```text
<Blender user directory>/scripts/addons/DazOptim
```

For a typical Windows installation, this is:

```text
C:\Users\<user>\AppData\Roaming\Blender Foundation\Blender\5.3\scripts\addons\DazOptim
```

In Blender:

1. Open **Edit > Preferences > Add-ons**.
2. Search for **Daz Optimizer**.
3. Enable **Object: Daz Optimizer**.

If it cannot be found, verify that `DazOptim` contains `__init__.py` and that it is directly under Blender's `scripts/addons` directory.

### 3. Install Python dependencies

Open Blender's **System Console** on Windows with **Window > Toggle System Console**. Run the add-on once if it reports the dependency command.

The command normally has this form:

```powershell
&"<Blender Python executable>" -m pip install Pillow scipy
```

Run it in an elevated PowerShell prompt if Blender is installed in a protected location. A typical Blender-bundled Python path is similar to:

```text
C:\Program Files\Blender Foundation\Blender 5.3\5.3\python\bin\python.exe
```

The add-on looks for the dependencies during startup and prints the exact command for the current Blender installation.

### 4. Open the panel

Open a **3D Viewport**, press **N** to open the sidebar, and select the **DazOptim** tab. The panel contains numbered character-pipeline buttons, animation tools, utilities, and programmer utilities.

The panel also adds controls for morphs, additional bones, custom rigs, eyebrows, clothing displacement, and texture baking.

## Quick start

The recommended path for a standard Genesis 9 character is:

1. Delete the default cube.
2. Load a male or female character.
3. Save the Blender file.
4. Save the DAZ textures locally.
5. Merge all rigs.
6. Generate or load a morph set.
7. Simplify materials and optimize the facial geometry.
8. Process Golden Palace only when the character contains that geograft.
9. Merge the required geografts and facial meshes.
10. Generate the texture atlas.
11. Pack/remap UVs.
12. Create the unified skin material.
13. Fit and process clothes if needed.
14. Convert, scale, reorient, and add IK bones.
15. Export the FBX assets.

Stop if a stage is not present in your character or if the corresponding button is unavailable. Buttons are intentionally stage-gated and may remain disabled until their prerequisites succeed.

## Using the DazOptim panel

The first character-pipeline operations are numbered in the order shown in the panel. Use the following descriptions to choose the correct optional branches.

### Character pipeline

#### Delete default cube

Deletes the Blender scene's default cube. This is optional but recommended for a clean scene.

#### Load Daz (male) / Load Daz (female)

Invokes Diffeomorphic's `Easy Import DAZ` operator with Daz Optimizer-compatible settings.

- Choose **male** or **female** before loading; this controls gender-aware morph selection and skeleton conventions.
- Import a `.duf`, `.dsf`, `.dbz`, or supported image file through Diffeomorphic's file dialog.
- The workflow is configured to use **FITMESHES=DBZFILE**, merge UV sets, transfer face assets, and avoid loading a separate final optimization pass.
- A separate gender button is not an content filter for every material or geograft; it primarily affects gender selection and the target UE5 proportions.

After loading, save a copy immediately with **Save blend file**.

#### Save blend file

Saves the scene next to the imported `.duf` using the DUF basename as the `.blend` filename.

Example:

```text
Character.duf -> Character.blend
Character.blend
Character_fav_morphs.json
Character_<channel>.png
Character.fbx
```

This operator also detects toon characters, Nirv Zero eyes, Golden Palace, and Love Loads before later stages run.

#### Save textures

Calls Diffeomorphic's local texture export and creates a `textures` directory beside the blend file. The textures are used by material simplification, baking, and atlas generation.

#### Merge all rigs

Merges compatible body and clothing rigs into the main character rig. Hair rigs are normally left separate. This is a prerequisite for custom rigs, additional bones, clothes weight transfer, skeleton conversion, and several mesh operations.

Use **Remove subsurface modifiers** and **Merge clothes sub-meshes** as separate cleanup steps when their operations are useful for the imported asset.

#### Merge all materials / Merge cum materials

**Merge all materials** combines matching imported materials.

**Merge cum materials** processes the separate Love Loads cum mesh/material set. It is only available when Love Loads objects are detected.

**Decimate cum meshes** and **Apply decimate cum** provide a staged decimation pass for those objects.

#### Custom rigs

Select a custom-rig preset and apply it with **Apply custom rig**. Custom rigs are discovered from the add-on's `rigs` directory and from user-provided resource paths.

Use **Save custom rig** to serialize the selected bones and vertex weights from the active mesh/armature into the bundled resource format. This utility is most useful for characters with a recognized custom-hair or soft-body mesh.

#### Physics hair

**Auto-rig anime hair for physics** creates additional hair bones and weights for supported anime hair meshes. The operation is separate from the general rig merge.

**Optimize Hair** is currently disabled in the panel.

### Morph and bone tools

#### Make fav morphs file

Scans loaded DAZ meshes and writes a favorite-morph JSON file beside the blend file. The file name is:

```text
<blend basename>_fav_morphs.json
```

It honors the **morph profile**, **morph level**, selected gender, and character figure.

#### Load fav morphs

Loads shape keys listed in the generated favorite-morph file using Diffeomorphic's JSON-favorites importer.

#### Rebind fav morphs

Rebinds the loaded shape keys to the final mesh topology after any topology-affecting operations.

#### Morph transfer

- **Transfer morphs to geografts** transfers loaded body morph weights to recognized geografts.
- **Transfer morphs to clothes** transfers the loaded morph set to clothes meshes.
- **Transfer morphs to cum** transfers morphs to Love Loads cum meshes.
- **Transfer FACS to Eyebrows** transfers facial expression/FACS morphs to generated eyebrows.

Use these operations only after the relevant morph set has been loaded.

#### Additional bones

Select a bundled preset and use **Apply additional bones**. Presets include:

- Glute jiggle bones.
- Thigh jiggle bones.
- Lower, upper, or side thigh bone chains.

The resulting bones and vertex weights are predefined for Genesis 9. **Transfer new bones to clothes** and **Transfer new bones to cum** copy those weights to separate clothing or cum meshes.

#### Subdivide breast bones

Splits the left/right breast bone chains into additional jiggle bones and generates matching vertex weights. Use this before clothing weight transfer and before final UE5 conversion.

### Materials and texture tools

#### Bake materials

Runs a node-aware material baking pass. This is intended for users who need a baked base color or want pre-baked textures before the normal simplification pass.

For standard body texture simplification, use **Simplify materials** instead.

The `bake_diffuse`, `bake_normal_maps`, and `bake_roughness_maps` panel options control which general material channels are requested.

#### Simplify materials

Replaces DAZ material-node networks with simpler image-based materials. It identifies head, arm, leg, body, mouth, nail, eye, eyebrow, eyelash, and genital texture channels, then creates a new material using a principal or extended Principled BSDF setup.

This operation is lossy. It changes exact DAZ shader behavior and may alter the character color. Correct the skin tint or body-part tint in Unreal Engine after import.

#### Merge textures

Scans the simplified materials and concatenates their textures into 4096 by 4096 texture atlas images, organized into square body-part tiles.

Generated channel files use names such as:

```text
<blend basename>_Base Color.png
<blend basename>_Roughness.png
<blend basename>_Normal.png
```

A missing optional channel does not stop processing.

Once an atlas has been generated for a character skin, it can often be reused for a later regeneration of the same skin. Do not regenerate the atlas if the same UV-compatible skin was already processed successfully.

### Eyes, eyebrows, and lashes

#### Optimize eyes

Reduces redundant geometry in the DAZ eye meshes.

- Use **Optimize eyes** for standard characters.
- Use **Optimize eyes for toon** for supported toon eye rigs.

#### Fix Nirv Zero eyes

Available only for recognized Nirv Zero characters. Replaces or adjusts the Nirv Zero eye mesh setup.

#### Simplify eyes material

Creates optimized eye materials after the eye mesh has been reduced.

#### Separate iris UVs

Moves iris UV regions into dedicated atlas/UV regions so iris color can be changed independently in Unreal Engine.

#### Optimize eyelashes

Reduces transparent eyelash layers into a simplified mesh/material setup.

If the operator cannot locate the bundled eyebrow/eyelash image, select a valid PNG through the **eyebrows** resource dropdown. The default assets are in `eyebrows/`.

#### Optimize eyebrows

Creates card-based eyebrow geometry for standard characters or a toon-specific eyebrow setup.

The operator preserves a generated **Eyebrows Mesh** object for adjustment. It should not be removed until the final generated mesh is applied.

#### Bake eyebrows

For artist/advanced workflows, sets up Cycles baking from the original eyebrows to the generated mesh. It configures selected-to-active diffuse baking and selects both objects. Press Blender's **Bake** button after configuration.

#### Remove old eyebrows

Removes the original strand-based eyebrow mesh. This is separate from **Optimize eyebrows** so the original and replacement can be compared before deletion.

Not required for every toon setup.

#### Apply eyebrows

Applies the generated eyebrow modifiers after manual adjustment.

#### Merge eyebrows+eyelashes

Merges the generated eyebrow and eyelash meshes where they share compatible assets and materials.

#### Merge eyes

Merges the eye mesh into the body mesh.

#### Merge eyelashes+body

Merges eyelashes into the body. This is useful when the body, morphs, and eyelashes must be exported as one mesh.

Use **Merge toon eyelashes+body** for supported toon characters.

#### Remove tear

Removes the DAZ tear mesh or toon eyelash-base object. It is not needed for a typical game mesh.

### Golden Palace

Golden Palace uses a separate staged workflow because it is too complex for a simple material-node simplification.

1. **Optimize Golden Palace UVs** creates a unified Golden Palace UV map.
2. **golden palace prepare baking** modifies the mesh/material setup and adds bake target images.
3. Select **base color**, **normal**, and/or **roughness** for baking.
4. Click the matching **Bake** operator.
5. Enable/disable bake channels through the `bake_diffuse`, `bake_normal_maps`, and `bake_roughness_maps` options.
6. **Save baked Golden Palace textures** writes the generated channel images next to the blend file.
7. **Merge Geografts** combines supported geograft meshes and textures.
8. **Simplify Golden Palace materials** creates a simple material using the baked and/or original textures.

Baking is performed with Blender's normal `bpy.ops.object.bake` process. Select Cycles or a supported GPU backend under **Render Properties** and **Edit > Preferences > System** before baking.

Generated Golden Palace baked files are named:

```text
<blend basename>_Base Color_gp_baked.png
<blend basename>_Roughness_gp_baked.png
<blend basename>_Normal_gp_baked.png
```

If these files already exist and match the source Golden Palace material, later runs can skip setup and baking and proceed directly to merging/simplification.

#### Geograft merge rules

Recognized geografts are defined in `constants.py`.

- Golden Palace and breast/nipple assets are commonly merged into body optimization.
- `Genesis 9 Anatomical Elements Male` is kept in `DICK_GEOGRAFTS` so it can be exported and hidden separately.
- The same penis object is also part of `MALE_ONLY_GEOGRAFTS`.

To merge the penis with the body instead of exporting it separately, move it from `DICK_GEOGRAFTS` to `MALE_ONLY_GEOGRAFTS` or otherwise adjust `GEOGRAFTS` in `constants.py`.

Additional Golden Palace cleanup tools are available:

- Remove GP clitzilla.
- Remove GP tentacles.
- Simplify GP rectum.

#### Wet Kitty

**Simplify Wet Kitty materials** provides a specialized branch for recognized Wet Kitty/Toon materials.

### Mesh merging and UV tools

#### Merge mouth

Merges the DAZ mouth mesh into the body mesh. Use it when the mouth must follow body morphs and deformations.

#### Optimize UVs

Repacks body UV regions to match the generated texture atlas.

- **Optimize UVs** uses the full Golden Palace layout.
- **Optimize UVs (half GP)** uses only the clitoris, labia, vagina, and anus from the baked Golden Palace texture; the pubic mound remains on the original skin region. This option generally produces a seamless border and is the preferred default for visible GP seams.

The UV workflow may temporarily make materials appear incorrect. Reassign the finalized unified atlas with **Unify skin materials into one**.

#### Separate Lip UVs

Moves lips into a dedicated UV region so Unreal Engine can tint or shade them independently.

#### Unify skin materials into one

Removes the body skin materials and creates one **UnifiedSkin** material using the generated `Base Color`, `Roughness`, and `Normal` atlas files.

The body keeps only **Base Multi UDIM** plus required face-specific material slots in the final simplified setup.

#### Merge geografts

Merges non-penis geografts such as Golden Palace and breasts according to `constants.py`. To keep genital assets hidden or swapped independently, leave them in a separate export category.

### Clothing

The add-on recognizes bundled clothes through `clothes/all.json` and DAZ fingerprints. A cloth object must have matching metadata, or it can be exported as an additional detected mesh.

#### Fit clothes

Runs general cloth fitting using Shrinkwrap or displacement modifiers. This operation prepares normal clothing for skin-tight fitting and related modifier passes.

#### Bind clothes displacement

Binds prepared clothing displacement against the extruded skin surface.

#### Apply displacement

Applies the general cloth displacement modifiers.

#### Fit panties

Runs the specialized panty fitting pass. Panties are identified through the clothes metadata or the object name.

#### Fit skin-tight clothes

Fits recognized skin-tight clothes using a configured skin displacement value.

- `clothes_displacement` controls the general fit offset.
- `skin_tight_displacement` controls the skin-tight fit offset.

#### Apply skin-tight clothes

Applies the skin-tight fitting modifiers.

#### Transfer new bones to clothes

Copies weights for newly added breast, glute, or thigh bones to recognized clothes meshes.

#### Transfer morphs to clothes

Transfers loaded shape keys to recognized clothes.

### UE5 rig conversion

#### Compare to UE5 Skeleton

Compares the DAZ bone hierarchy and naming against the bundled Manny/Quinn bone hierarchy. Results are printed to Blender's System Console.

#### Scale to Manny height

Scales the character to the configured UE5 Manny or Quinn reference height. Female characters use Quinn height; male characters use Manny height.

#### Translate to Manny position

Moves the character rig to the configured UE5 pelvis/root position.

#### Duplicate skeleton

Duplicates the body skeleton for animation-conversion workflows. The original DAZ skeleton remains the control rig, including Diffeomorphic's helper bones and facial/morph sliders. Use those sliders on the DAZ rig; the duplicate UE5 skeleton is the animation target, not a replacement owner for the Diffeomorphic controls.

#### Convert to UE5 Skeleton

Renames DAZ bones to the UE5 names listed in `constants.py`, reparents the main hierarchy, and adjusts bone positions.

Examples include:

```text
l_thigh   -> thigh_l
r_shin    -> calf_r
spine1    -> spine_02
l_hand    -> hand_l
head      -> head
```

This converts the duplicate skeleton. It does not move Diffeomorphic's sliders or facial morph drivers onto the UE5 rig. Continue to use the original DAZ rig for those controls.

#### Reorient bones

Reorients bone tails to follow UE5 conventions. Use this or **Blenderify rig**, not both, because they are mutually gated.

#### Blenderify rig

An alternative post-conversion step that aligns single-child bone tails to their child bone heads on the body and synchronized child rigs.

#### Add UE5 IK bones

Adds common UE5 IK bones:

```text
ik_foot_root
ik_foot_l
ik_foot_r
ik_hand_root
ik_hand_gun
ik_hand_l
ik_hand_r
center_of_mass
```

#### Scale to UE5 units

Sets Blender's scene unit scale to 0.01 and recursively scales the body rig for Unreal's centimeter-based unit system.

This is a critical step when exporting a finalized `.fbx`.

#### Align pose to UE5 / Apply pose

Aligns the converted rig to Unreal's stored UE5 pose and applies that pose as a staged operation.

### Exports

The export operators save files next to the `.blend` file or in dedicated subdirectories.

| Operator | Output |
| --- | --- |
| Export body to fbx | `<blend basename>.fbx` |
| Export clothes to fbx | `<blend basename>_clothes/<cloth name>.fbx` |
| Export cum to fbx | `<blend basename>_cum/<cum mesh>.fbx` |
| Export geografts to fbx | `<blend basename>_grafts/<geograft>.fbx` |
| Export hair to fbx | `<blend basename>_hair/<hair name>.fbx` |

Each export:

- Uses the main or asset-local rig.
- Removes an active Subsurf modifier from the exported mesh.
- Enables mesh modifiers and triangulation options according to the implementation.
- Disables embedded textures.
- Adds no FBX leaf bones.

Keep clothes, geografts, cum, and hair separate in Blender until export if you want separate Unreal Engine assets.

### Animation tools

#### Attach/detach UE5 skeleton

**Attach duplicate skeleton** enables the duplicate UE5 rig's pose constraints, making its bones follow the corresponding bones on the original DAZ rig. Use the DAZ rig for Diffeomorphic sliders and as the source of motion; the attached UE5 rig follows it. **Detach duplicate skeleton** disables those constraints, for example after baking when you want to inspect or use the UE5 rig independently. These buttons are available after **Duplicate skeleton**.

#### Bake current DAZ action to UE5

With the duplicate UE5 skeleton attached, this bakes the evaluated pose from the current action on the original DAZ rig onto the UE5 `root` rig over that action's frame range. For mocap, first import or assign the motion to the DAZ rig using your usual retargeting workflow, attach the UE5 skeleton, then bake the action. This operation bakes pose location and rotation; facial slider-driven shape keys continue to work on the mesh and can also be baked and exported as morph animation, separately from this pose bake.

#### Export action to FBX

Exports the active rig action to:

```text
<blend basename>_anims/<action name>.fbx
```

The action export selects the armature and body mesh and bakes animation across all bones.

Shape-key/morph animation on the body mesh can also be baked and exported. This is separate from **Bake current DAZ action to UE5**, which bakes the rig's pose.

### Utilities

The **Utilities** section contains scene-visibility and recovery tools:

- Apply all transforms.
- Hide/show all clothes.
- Hide/show all hair.
- Hide/show all cum meshes.
- Hide/show all rigs.
- Show all objects.
- Unlock everything.
- Remove DAZ bone constraints.
- Remove bone drivers.
- Apply pose.
- Join elongated hair-strip quads.
- Align pose to UE5.

The programmer utilities are:

- Print morphs as CSV.
- Serialize extra bones.
- Serialize extra clothes metadata.

**Unlock everything** may bypass stage-gating by defining `UNLOCK` in the code. It is primarily a developer/recovery utility; it does not repair a failed operation.

## Morph profiles

The **morph_profile** selector controls the category of morphs selected:

| Profile | Included categories |
| --- | --- |
| all | Every recognized category |
| only FACS | FACS, FACS expressions, and FACS details |
| only body | Breasts, head, arms, legs, body, ass, genitals, and special |
| only special | Special morphs |
| only genitals | Genital morphs |
| only JCM | Joint correction morphs |
| FACS and genitals | FACS plus genital morphs |
| FACS, genitals and special | FACS, genital, and special morphs |
| FACS and special | FACS plus special morphs |

The **morph_level** selector controls profile depth:

- **full** loads morphs at all levels.
- **medium** loads medium and minimal-profile morphs.
- **minimal** loads only morphs at the minimal level.

The bundled `morphs/all.json` metadata defines figure compatibility, gender, category, and profile for recognized morph names.

## Texture atlas and UV layout

Daz Optimizer's unified atlas uses four body-part rows/regions and multiple 1/8-sized UV tiles.

Conceptually, the shader layout is:

```text
Top or special region:
  8 body-part/material tiles

Bottom skin region:
  Head, arms, legs, body, nails, eyes, etc.
```

A 2D UV-space shader can resolve the atlas tile for teeth, eyes, nails, lips, GP, and mouth. The following Unreal Engine HLSL example is compatible with the atlas layout:

```hlsl
float2 uv = UV.xy - float2(0.5, 13. / 16.);
bool isSpecial = all(uv > 0.);
uv.y = (3. / 16.) - uv.y;
int2 tileCoord = int2(uv / (1. / 8.));

float3 tiles[8] = {
    NailColor,
    TeethColor,
    VaginaColor,
    EyebrowsColor,
    LipColor,
    IrisColor,
    EyeballColor,
    MouthColor
};

int tileIdx = tileCoord.x + 4 * tileCoord.y;
float3 tileColor = tiles[tileIdx];
return isSpecial ? tileColor : SkinTone;
```

The exact tile color set must still match the atlas channels and skin-tone workflow used by the character.

## UE5-ready export workflow

A common Unreal Engine workflow is:

1. Import the DAZ `.dbz` and prepare the Blender character.
2. Save textures and simplify them.
3. Bake or simplify Golden Palace.
4. Merge only the meshes that should be a single Unreal asset.
5. Create the unified skin atlas.
6. Pack the UVs and create **UnifiedSkin**.
7. Add custom bones and transfer them to clothes.
8. Convert to the UE5 skeleton.
9. Reorient or Blenderify the rig.
10. Add UE5 IK bones.
11. Scale to Unreal units.
12. Apply/verify the pose.
13. Export the body FBX.
14. Export clothes, hair, geografts, and cum separately when they are not merged.
15. For animation transfer, use the DAZ rig's sliders and/or assign a mocap action to the DAZ rig, attach the duplicate UE5 skeleton, and bake the action to `root`. Detach afterward if you need the baked UE5 rig to move independently, then export the action. Facial shape-key/morph animation can be baked and exported separately.

Before exporting, inspect:

- Object scales and armature transforms.
- Root bone and pelvis position.
- Hidden meshes and visible collections.
- Active selection and pose.
- Missing textures.
- Material slots in the Blender/FBX asset.
- The character's orientation and Unreal Forward/Up axis.

## Generated files

All work-directory output is based on the `.blend` location or the loaded `.duf` directory.

| File or directory | Purpose |
| --- | --- |
| `<name>.blend` | Saved Blender scene |
| `<name>_fav_morphs.json` | Favorite-morph definition |
| `textures/` | DAZ textures exported locally |
| `<name>_Base Color.png` | Unified base-color texture atlas |
| `<name>_Roughness.png` | Unified roughness texture atlas |
| `<name>_Normal.png` | Unified normal texture atlas |
| `<name>_Base Color_gp_baked.png` | Baked Golden Palace base color |
| `<name>_Roughness_gp_baked.png` | Baked Golden Palace roughness |
| `<name>_Normal_gp_baked.png` | Baked Golden Palace normal |
| `<name>.fbx` | Main body export |
| `<name>_clothes/` | Separate clothes FBX exports |
| `<name>_grafts/` | Separate geograft FBX exports |
| `<name>_hair/` | Separate hair FBX exports |
| `<name>_cum/` | Separate cum FBX exports |
| `<name>_anims/` | Baked action FBX exports |

`baked/` directories may also contain generated material-bake textures.

## Customizing supported assets

Bundled resource directories are:

```text
morphs/             Morph category/profile metadata
clothes/            Clothes fingerprints and fitting metadata
additional_bones/   Jiggle and extra-bone presets
rigs/               Custom-rig fingerprints and sparse weights
boneh/              Manny/Quinn skeleton hierarchy data
masks/              UV and body-region RLE masks
eyebrows/           Eyebrow/eyelash card textures
```

### Geografts

Edit `GEOGRAFTS`, `DICK_GEOGRAFTS`, `FEMALE_ONLY_GEOGRAFTS`, and `MALE_ONLY_GEOGRAFTS` in `constants.py` when Daz object names differ or when assets should be exported separately.

### Clothes

`clothes/all.json` contains recognized cloth fingerprints and metadata, including:

- `fingerprint`
- `skin_tight`
- `panties`
- `symmetrical`
- `dont_resize`

Users can add more clothes without editing the bundled `all.json`: place one or more additional `.json` files in a `clothes` directory. Daz Optimizer merges every JSON file it finds from these locations:

1. Beside the Blender file: `<blend directory>/clothes/`
2. One level beside the Blender file: `<blend directory>/../clothes/`
3. The add-on directory: `<Blender user>/scripts/addons/DazOptim/clothes/`

Each custom file uses the same object keyed by cloth name as `all.json`. For example, `clothes/custom.json` can contain:

```json
{
    "My Skin-Tight Outfit": {
        "fingerprint": "1234-5678-9012",
        "skin_tight": "CLOTHES_MIN_DIST_TO_SKIN",
        "panties": false,
        "symmetrical": false,
        "dont_resize": false
    },
    "My Panties": {
        "fingerprint": "1122-3344-5566",
        "skin_tight": "PANTIE_SCALING",
        "panties": true,
        "symmetrical": false,
        "dont_resize": false
    }
}
```

The `skin_tight` value can be `CLOTHES_MIN_DIST_TO_SKIN`, `PANTIE_SCALING`, or a numeric displacement in Blender units. Set `panties` to `true` for the panties fitting branch. Set `dont_resize` to `true` to exclude an item from automatic resize/fitting while keeping it recognized for merging and exporting.

When a cloth name is present in multiple JSON files, the later matching entry replaces the earlier entry. `all.json` is loaded first, followed by other files sorted by filename. After adding a custom JSON, reload the add-on or reopen Blender so `ClothesStore` is initialized with the new metadata.

The **Serialize extra clothes** utility prints metadata for the currently visible unrecognized clothes. Paste the printed entries into a custom JSON file after verifying the fingerprint and fitting behavior.

### Morph metadata

Edit or add entries in `morphs/all.json` to classify morphs. Use the matching DAZ folder and shape-key name, gender, figure, category, and profile.

The **Print Morphs CSV** utility prints loaded morph names and metadata to the console for easier cataloging.

### Additional bones

Add new JSON presets under `additional_bones/`. Each preset describes the target object, bone names, heads/tails, hierarchy, and sparse vertex weights.

Existing presets demonstrate the expected format:

- `glute_two_bones.json`
- `thigh_jiggle_lower.json`
- `thigh_jiggle_side.json`
- `thigh_jiggle_upper.json`

### Custom rigs

Custom rig JSON and `.npy` weight files are stored below `rigs/`. The fingerprint is derived from mesh geometry and DAZ metadata.

Use **Save custom rig** while the mesh/armature is active, select bones in Edit Mode, and the add-on will serialize them under the detected fingerprint.

## Building a release ZIP

Developers and maintainers can run `build_zip.bat` from the add-on directory on Windows. It creates a clean:

```text
<Blender scripts/addons>/DazOptim.zip
```

The ZIP contains a top-level `DazOptim` folder for direct Blender installation and excludes source-control, IDE, cache, build, and debug files such as `.git`, `.idea`, `__pycache__`, `devtools`, `*.pyc`, `before.json`, `after.json`, `unified.json`, and existing ZIP files.

## Troubleshooting

### A DazOptim button is unavailable

The operator requires a previous stage and/or forbids a later stage. Check for:

- A missing save before Save textures.
- A missing Merge all rigs before rig/bone operations.
- An already completed stage that cannot run twice.
- A missing detected asset such as Golden Palace or Love Loads.
- A wrong male/female selection.

Saving the scene does not automatically reset stage flags. Reopen or reload a scene and execute the pipeline in order.

### Diffeomorphic import does not appear

Verify that Diffeomorphic is installed and enabled. Daz Optimizer invokes `daz.easy_import_daz`; it does not include Diffeomorphic itself.

### Python dependency command does not work

Use the exact Python executable printed in Blender's System Console. Do not copy the command as an ordinary Blender Python script. Run it in PowerShell and give the prompt elevation if needed.

Pillow and SciPy are required for texture and custom-rig operations.

### Textures are missing or paths are wrong

Use **Save textures** after saving the blend file. Open Blender's **System Console** and inspect the texture file paths printed during simplification or atlas generation.

DAZ content paths and `.blend` paths must remain available while processing.

### Materials change color

**Simplify materials** is intentionally lossy. Expected corrections include:

- Base skin tint.
- Unreal sRGB versus linear color settings.
- Roughness map interpretation.
- Normal-map tangent settings.
- Golden Palace baked base color.

Do not compare the original physically based DAZ material and the simplified Unreal material pixel-for-pixel.

### Golden Palace does not bake

Verify:

- Golden Palace is detected and `Optimize Golden Palace UVs` completed.
- Cycles or a supported baking backend is selected.
- The correct bake target image is selected.
- The mesh is in a renderable/visible state.
- GPU baking is enabled in Blender Preferences if intended.
- Save baked textures after all bake passes.

### Morphs do not load

Check:

- Male/female selection.
- The morph profile and profile level.
- The generated favorite-morph JSON file.
- DAZ content paths and object DAZ directories.
- Whether the selected morph file exists in `morphs/`.

Use **Print Morphs CSV** to inspect recognized morph names and categories.

### A custom head, hair, or cloth object is not recognized

DAZ fingerprints and object names are used to detect assets. Check:

- `clothes/all.json` for clothes.
- `rigs/` for custom rigs.
- `constants.py` for geograft names.
- The object's DAZ fingerprint in Blender properties.

Use **Serialize extra clothes** or **Save custom rig** to generate metadata where supported.
