# Sequence Studio: experimental IS2V workbench

This is an isolated experiment in the Fizgig web application, not a new model or a replacement for Studio. Baseline: sequence-studio-baseline-20261130 (6882bfb3dde5b973bbb619145cd3723ed0177925). Work on sequence-studio-spike and PR into sequence-studio only.

## Start the experiment

Use the normal Fizgig installation and launch procedure on the experimental branch. Restart the running server after checkout. Set the ordinary MiniMax H3 DiT, VAE, text encoder and optional Turbo/LoRA settings in Preferences. Configure Qwen3-VL through the existing caption model preference (the Krea 2 encoder or secondary model). Select Sequence Studio in the sidebar.

1. Drop four ordered photographs in Timeline keystones; drop unrelated appearance guides in References instead.
2. Set the native window to 124 frames, then set keystone indices to 0, 22, 57 and 123 (24 FPS). The last index is 123, not 124. Drag the timeline markers or type frame/second values. Reorder photo cards without changing the time slots.
3. Click Analyze sequence and infer all. Qwen receives ordered photos, separate global and anchor observations, and the two endpoints for every motion prompt. All prompts are editable. Inspect any returned capture timestamps and the literal visual evidence; they are suggestions, not EXIF readings. Relative spacing is opt-in and requires complete, ordered evidence on every keystone. Reference images never receive time positions.
4. Start with the standard first/last checkpoint, 640x768, a fixed seed and 6 steps. Queue pairwise clips. Each native clip length is displayed; pairwise duration can differ from the requested interval because of H3's grid. Compare individual clips in Experiment results. Click a result’s source-keystone thumbnail to pause the player inside the intended guide frame; the thumbnail is the original input, not a claim that inference matched it.
5. Switch to One multi-anchor window with the same guides and seed. Leave the override empty to compile the per-transition prompts. The linked preview updates with strategy, timing, and prompt edits; editing it turns it into a manual override. A single window has one text embedding, not independently masked temporal prompts.
6. Switch to Multi-anchor continuation with a native 73-frame piece length. It uses Fizgig's native timed prompt grammar and selects prompts per piece. The linked preview switches to the native timed grammar automatically, or write a manual override with timed lines such as 2.375s: subject turns. Piece boundaries may not coincide with requested transitions.
7. Save/export the project JSON, record the native Studio logs (including peak VRAM if reported), and compare visible fidelity at interior guides, prompt bleed and motion continuity. A JSON export references uploaded files on the original server; it is not a self-contained archive.

The Studio queue is shared with the original Studio. Captioning may require unloading an idle Studio model after confirming; save any unsaved preview first. Queue jobs are persistent, and their saved videos use the original output folder. Pause/resume is shared. Queue entries may disappear when the normal queue history is pruned; previously observed saved paths remain in the project.

## Controlled spike

Use a real source video, withhold all but four frames at irregular indices, and test the resulting clips against the withheld footage. Compare generic, generated and manually written prompts; hold seed/canvas/steps constant, then repeat seeds. Test a fixed camera and a moving camera. Record wall-clock time, peak VRAM, anchor fidelity, motion at the joins, and actions occurring in unintended spans. Test 57 as a non-boundary guide.

Use the reference checkpoint separately when assessing mixed appearance-reference and temporal-guide conditioning; that mixed path is experimental and not established by a CPU test. With the standard checkpoint, appearance references are used for VLM context only.

## Deliberate limits of this spike

- No automatic source-time inference without human review, EXIF/OCR cleanup, optical-flow routing, scene-cut classifier or stabilization. Images use the existing upright/color-space handling and centered Studio crop.
- No final sequence assembly, retiming, hard-anchor insertion or claimed reconstruction of unrecorded events. Pairwise outputs are independent test clips; continuation produces a native joined clip.
- CPU tests verify controller behavior, request shape, API auth and worker dispatch without model weights. They cannot demonstrate GPU output quality or throughput.
- The existing upstream signature gate is unchanged; it may report drift unrelated to this branch. The Sequence Studio CPU workflow independently executes the actual experiment tests and the existing CPU suite.


### Per-job measurements

Indexed H3 renders now attach their own worker wall time and, when CUDA
reports them, peak PyTorch allocated and reserved GiB to the existing queue
result. These measurements survive page reload and JSON export. Wall time
covers image conditioning, generation, decode, and video-file encoding in
the worker, not queue wait, model load, or final output copying. Peak counters
are reset after guide encoding in the native clip renderer; they do not
include transient model-load/guide-encoding peaks or other processes' VRAM.
Compare the same model, resolution, seed and strategy when evaluating them.


Results show the native continuation piece schedule, including the prompt actually selected for each piece. Short transition prompts can be skipped by the native piece-midpoint selection; use pairwise mode when each transition must receive its own independent prompt. Completed previews remain mounted when other queue jobs update. For cancellation of the active render, use the native Studio button and its Cancel control; this is a shared queue.
