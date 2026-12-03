# Masked training

Train on the part of each picture that matters: the person, not the room around them. A black-and-white mask beside a picture says which part counts. White is trained fully, grey partly, and black only as much as you choose. The picture itself still trains whole, so the LoRA sees your subject in their scene; it just stops copying the scene.

It works for Klein, Krea 2, Qwen Image 2.1, Flux 3, MOSS-Image, Z-Image, SDXL, Anima and MiniMax H3 (photos; not clips or songs).

In our tests of character LoRAs, masks significantly raised both the best likeness a run reached, by eye and in likeness scores, and how quickly it got there, on every recent model. It seems especially effective on MOSS-Image with its default Clean-end share, Slide.

## How do I…?

### …turn it on?

Training tab → **Masked training** card → tick **Train on the parts your masks show**. The line under it says how many pictures have a mask. Pictures without one train as normal.

![The Masked training card, on the Training tab](../assets/masked_training/training_card.png)

Start won't run with it ticked and no masks in the training folder.

### …make masks automatically?

Image Prep tab → **Masks for masked training** card. Pick what the masks show:

![Make masks, on the Image Prep tab](../assets/masked_training/make_masks.png)

- **The person (hair to clothes)**: for a person LoRA. The background counts far less.
- **The person, not their clothes**: a person LoRA that shouldn't learn their outfits. Clothes, accessories and background count far less.
- **Just the face and hair**: likeness only. Clothes, body and background count far less.
- **The body and clothes, not the face or hair**: an outfit or body LoRA that shouldn't learn the face. Face, hair and background count far less.
- **The body's skin, not the face, hair or clothes**: a body or skin LoRA (skin texture, tattoos) that shouldn't learn the face. Face, hair, clothes and background count far less.
- **Just the clothes**: for an outfit LoRA. Clothes and accessories train fully; the person wearing them and the background count far less.
- **Everything but the faces**: for an outfit, body or style LoRA that shouldn't learn anyone's face.
- **Just the background, not the people**: for a place or scene LoRA. The people in the pictures count far less; a picture with nobody in it trains whole.

Press **Make masks**. It runs on the CPU, a fraction of a second a picture. The first time, it downloads Google's person finder (MediaPipe Selfie Multiclass, 16 MB).

Masks already in the folder are kept unless you tick **Replace masks already there**, so a mask you painted yourself is safe.

Make masks after resizing and face crops. A crop made later carries its mask with it, but this way the masks you check are the final ones.

### …make masks of anything, by naming it (SAM 3.1)?

Choose **SAM 3.1** on the same card. Add a row for each phrase you want to detect.

- **Mask these:** strength 0–100%. Overlapping inclusions use the maximum weight, not the sum.
- **Leave these out:** strength 0–100%. The strongest overlapping exclusion reduces the inclusion weight proportionally. With no inclusion rows, the starting mask is the whole picture.
- **Hard:** an exclusion whose direct training and prior-preservation loss is exactly zero, regardless of the mask floor. Turn on Masked training to use it.

For example, Person 60%, Face 100%, Clothing excluded 50% yields 100% over the face, 60% over the rest of the person and 30% over overlapping clothing. At full strengths this is the previous union/subtraction behavior. The training floor still applies to ordinary (not hard) weights, and training normalizes each picture's loss.

**Preview on 2 pictures** shows the combined grayscale mask. Use each row's Inspect control to view its raw detection, weighted mask or overlay. The preview lists instance counts, model scores and covered area. Inspection does not change saved training masks. Changing a strength recomposes cached detections; new phrases need inference. The bounded in-memory cache can be evicted or lost at restart.

Recipes save with the current dataset in `fizgig_masks.json`. Save a named recipe to reuse it on another dataset; loading a preset copies its settings, not a live reference. Changes to a recipe do not change existing mask files until you make masks again. Existing manually painted masks are preserved unless you request replacement.

SAM 3.1 is Meta's Segment Anything model. The first time, press **Download** on the card: it fetches the model (1.75 GB) into Fizgig's models folder. Make masks when nothing is training. **Only my subject** works with it too.

### …remove something from the actual training pictures?

Add phrases under **Redact these**, select a replacement color and padding, then preview **Redacted image**. Redaction overwrites the detected pixels (including transparency), before latent encoding. By default it also hard-excludes those pixels from loss. The **Create redacted dataset** button writes a new sibling folder and keeps your source images and captions untouched. Select **Use redacted dataset** and caption that new folder before caching/training it. Old captions and latent caches are not copied. A redacted dataset records its applied recipe and source in `fizgig_redaction.json`. Automatic mask generation and SAM previews must run on the original source, not on already-redacted pixels; use **Open source dataset** to return to it.

A model can miss an object or its edges: inspect the generated pictures, including any no-match warnings. Redaction removes the detected source pixels, not necessarily every clue to the object's identity or shape. This feature is for still images, not video/audio. A hard loss exclusion alone does not hide content from the model's input.

Hard exclusions also bypass H3 reference-distillation errors and the separate unmasked DOP (Differential Output Preservation) pass on those pictures. The remaining image can still affect model attention and encoding; zero direct loss is not semantic invisibility. Hard-exclusion masks store an alpha plane and PNG metadata in the same `-masklabel.png` file. Keep them in Fizgig or an editor that preserves both. Ordinary grayscale masks still work. Fizgig's mask editor preserves hard regions; regenerate the recipe to change them.

### …keep only my subject when there are other people in the picture?

Tick **Only my subject, when there are several people**. Fizgig finds your subject by their face, using the Look Filter's 3 baselines (the last card on the Image Prep tab: choose them and scan the folder first). The other people count as background.

### …make masks by hand, or use masks from another trainer?

Save a black-and-white picture beside each photo, named after it with `-masklabel` added:

```
beach.jpg
beach-masklabel.png
```

Paint white over what you want learned and black over the rest; grey for in between and soft edges. A mask smaller than its picture is fine (it's stretched to fit), as is one painted white on a transparent layer (transparent counts as black). Other trainers that use this naming make masks that work as they are.

Fizgig paints them too, on the Image Prep tab's masks card: **Edit masks**, whose **Keep these settings…** stores the tool and its Size, Softness and Strength in slot 1, 2 or 3 — press the number, or hit 1, 2 or 3, to take them back. They start as Brush, Eraser and SAM click at the values the sliders ship with, and are kept in this browser.

### …check a mask?

Captions tab: a picture with a mask has a **Show mask** button.

### …choose how much the background counts?

**How much outside the mask counts**, under the tick. 0.1 (recommended) keeps a little of the background, so the LoRA still knows your subject sits in a scene. 0 ignores it completely; then a very small mask trains hard on a few spots.

### …keep the model's own look outside the mask?

**Outside the mask, keep the model's own picture (prior preservation)**, under the tick. Off, the part outside the mask still learns your photos a little (as much as the setting above). On, it learns to draw there what the model itself would draw: at each step Fizgig also asks the model, with your LoRA switched off, what it sees outside the mask, and teaches the LoRA to give the same answer. So the LoRA learns your subject and leaves backgrounds and the model's own look alone. The number is how firmly; 1 counts the outside as much as the inside. It still works with **How much outside the mask counts** at 0: that stops the outside learning your photos, and this keeps it to the model's own picture.

Each step takes longer: one extra pass through the model, without the LoRA. In our tests that added from a few percent to about half again, depending on the model. It's for LoRAs: a slider or a fine-tune trains without it. This is known as masked prior preservation.

## What to watch out for

**A mask Fizgig won't use.** These are named under the tick and in the training log, and their pictures train without a mask:

- **All-black ordinary mask.** It leaves nothing to train on. An explicit all-black SAM recipe mask instead skips that picture in masked training. Hard-exclusion and explicit-skip masks require Masked training; Start will not silently treat them as ordinary pictures.
- **Not its picture's shape.** The picture was cropped or rotated after the mask was made.
- **Unreadable ordinary mask.** Detail crops and LoRA Isolation retain the photo rather than failing solely because its ordinary mask cannot be opened. Detail-crop refresh also removes stale derived masks when the source mask cannot be decoded. Recognizable generated masks with invalid hard-exclusion metadata remain errors; they must not be silently treated as unmasked photos. A file whose header is unreadable cannot identify itself as generated; keep the original recipe and regenerate damaged masks before training.

**Masks go with their pictures.** Remove on the Captions tab, Move Marked in the Look Filter, Image Prep's resize and face crops, Move a run and a training share all take a picture's mask along.

**Each picture counts the same.** A picture with a small mask isn't trained more weakly than one with a big mask: the loss is scaled so every picture's weight is the same as without masks.

**The saved LoRA says it was masked.** Its metadata carries `ss_masked_training`, `ss_mask_floor` and how many pictures had a mask.

### Inference reuse

Multiple uncached text prompts share the existing SAM detector's cached image backbone. Each distinct phrase still runs its own text-conditioned detection and refinement. While detections remain in the bounded in-memory cache, changing strengths, exclusion modes and redaction colors recomposes them without loading SAM again. The real-checkpoint acceptance test compares the shared-trunk detector against the original full-forward result and exercises overlapping person/face prompts.


### Training memory (upstream 9.9.2)

This branch integrates [Fizgig 9.9.2](https://github.com/shootthesound/Fizgig/tree/e011d1f6e23567792e95c0e76c587e285f3ecf51). Its shared trainer enables CPU EMA shadows in both regular and short-run EMA modes when the automatic precision/swap planner retains a tight 4-bit fit with EMA enabled (upstream [#422](https://github.com/shootthesound/Fizgig/issues/422), `families/train.py::train_family`, `training/ema.py::EMAWeights`). A shared-weight merge waits for any pending EMA update before touching its shadow. This is the upstream conditional memory policy, not unconditional CUDA offloading or a measured VRAM guarantee for this branch.
