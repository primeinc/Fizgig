# Sequence Studio: experimental IS2V workbench

This is an experimental, model-aware workbench in the Fizgig web application, not a new model or a replacement for Studio. It originated on `sequence-studio` from baseline `sequence-studio-baseline-20261130` (`6882bfb3dde5b973bbb619145cd3723ed0177925`) and is integrated with the current `master` history for [PR #32](https://github.com/primeinc/Fizgig/pull/32). Future changes use the repository's normal pull-request review and test gates.

## Start the experiment

Use the normal Fizgig installation and launch procedure on the current `master` branch. Restart the running server after checkout. Set the ordinary MiniMax H3 DiT, VAE, text encoder and optional Turbo/LoRA settings in Preferences. Configure Qwen3-VL through the existing caption model preference (the Krea 2 encoder or secondary model). Select Sequence Studio in the sidebar and choose MiniMax H3 through its App model selector. It is the same model selection used by Start, Samples and Training, not a private Sequence Studio model list.

1. Drop four ordered photographs in Timeline keystones; drop unrelated appearance guides in References instead.
2. Set the project timeline to 124 frames, then set keystone indices to 0, 22, 57 and 123 (24 FPS). The last index is 123, not 124. Drag the timeline markers or type frame/second values. Reorder photo cards without changing the time slots.
3. Click Analyze sequence and infer all. The button skips already-completed captions, continuity and transition prompts, preserving manually edited text. Use **Replace all existing analysis** in the advanced caption-instructions fold only when deliberately regenerating those outputs, or **Refresh continuity** to update that section alone. Refresh continuity batches more than eight keystones into overlapping, ordered native requests; a failed or cancelled refresh preserves the previous continuity text rather than publishing a partial rewrite. Qwen receives ordered photos, separate global and anchor observations, and the two endpoints for every motion prompt. All prompts are editable. Select a transition in the aligned transition track to inspect and edit its motion prompt; expand a keystone’s metadata to see observed captions and capture evidence. Inspect any returned capture timestamps and the literal visual evidence; they are suggestions, not EXIF readings. Relative spacing is opt-in and requires complete, ordered evidence on every keystone. Reference images never receive time positions.
4. Start with the standard first/last checkpoint, 640x768, a fixed seed and 6 steps. Queue pairwise clips. Each native clip length is displayed; pairwise duration can differ from the requested interval because of H3's grid. Compare individual clips in Experiment results or open **Runs & outputs → Studio & Sequence renders** for durable project/attempt history and side-by-side saved video comparison. Click a result’s source-keystone thumbnail to pause the player inside the intended guide frame; the thumbnail is the original input, not a claim that inference matched it.
5. Switch to One multi-anchor window with the same guides and seed. Leave the override empty to compile the per-transition prompts. The linked preview updates with strategy, timing, and prompt edits; editing it turns it into a manual override. A single window has one text embedding, not independently masked temporal prompts.
6. Switch to Multi-anchor continuation with a native 73-frame piece length. It uses Fizgig's native timed prompt grammar and selects prompts per piece. The linked preview switches to the native timed grammar automatically, or write a manual override with timed lines such as 2.375s: subject turns. Piece boundaries may not coincide with requested transitions.
7. Save/export the project JSON, record the native Studio logs (including peak VRAM if reported), and compare visible fidelity at interior guides, prompt bleed and motion continuity. A JSON export references uploaded files on the original server; it is not a self-contained archive.

The Studio queue is shared with the original Studio; each queued request records the actual model family. Captioning may require unloading an idle Studio model after confirming; save any unsaved preview first. Queue jobs are persistent, and their saved videos use the original output folder. Pause/resume is shared. The Studio queue shows at most 30 completed/failed entries, but a separate server-side Studio render history retains completed requests, output paths and run identifiers after queue eviction. Waiting jobs removed explicitly are recorded as removed. Removing a queue line does not delete the saved media.

## Model-aware controls and generation contracts

The timeline uses a 24 FPS project clock. Switching the application family preserves project length, keystone positions, captions, inferred transition prompts, appearance references, and existing job records. Generation settings are remembered per video family. An image-only or audio-only family leaves project editing available and disables inference.

| Selected model/checkpoint | Strategy | Native conditioning |
| --- | --- | --- |
| MiniMax H3 FL2VA | Pairwise | Native first/last slots, one independent prompt/job per transition |
| MiniMax H3 FL2VA | Multi-anchor window | Indexed temporal guides, one shared text embedding |
| MiniMax H3 FL2VA | Continuation | Indexed guides; prompt selected at each native piece midpoint |
| MiniMax H3 FL2VA | Forward | First-frame slot only; end photo is analysis/comparison |
| MiniMax H3 Ref2VA | Reference-only | Native one/two untimed appearance slots; no temporal guide |
| MiniMax H3 Ref2VA | Mixed pairwise/window/continuation (experimental) | Indexed guides plus one/two appearance slots; GPU validation pending |
| Vimoo 1.0 Lite | Forward | Native first-frame slot and SigLIP; no end-frame constraint |

The existing Studio layout and family descriptors supply model controls and the native frame grid. The inference strategy choices expose their conditioning behavior and limitations before selection. Sequence Studio chooses the closest advertised native canvas aspect when the first keystone is uploaded and the browser can inspect it. **Match first keystone aspect** reapplies the fit on demand; direct width and height controls remain available and manual choices are not overwritten by later uploads. H3 uses Turbo; Vimoo uses Distilled (12 steps; full model 50 steps, CFG 4 with negative prompt). CFG is chosen by the existing model sampling regime, not a free motion control. Vimoo needs SigLIP for I2V. Appearance references are analysis context only for FL2VA and Vimoo. Ref2VA's official contract supports more references than this local Studio's two slots; the workbench does not claim the upstream maximum. Use the local native numbered picture notation in reference prompts.

In forward mode, the next keystone is an unconditioned comparison target, not a frame the model is required to reach. Reference-only mode does not use either timed keystone as a frame guide. A later photo may inform a VLM transition prompt without becoming an inference conditioning image. Independent jobs are not automatically joined.

Project timing is never snapped on model changes. Independent clips report the requested inclusive frame count and native output count (nearest model grid, excluding single-frame outputs). Joint windows round up to the native grid without moving keystones; extra trailing frames are unconstrained. H3 uses 17n+5 and Vimoo uses 4n+1 at 24 FPS. Output duration is frames/FPS; time to last frame is (frames-1)/FPS. No retiming or assembly is implied.

### Source provenance

- [Fizgig upstream e011d1f6e23567792e95c0e76c587e285f3ecf51](https://github.com/shootthesound/Fizgig/tree/e011d1f6e23567792e95c0e76c587e285f3ecf51): `src/fizgig/web/static/app.js` (`chooseFamily`, `studioKind`, `studioExtraKind`), `src/fizgig/web/studio.py#layout`, `src/fizgig/vimoo/workbench.py#VimooWorkbenchEngine`, `docs/VIMOO.md#previews`. Reused app selection and native Studio request shape; adapted layout capabilities in Sequence Studio.
- [MiniMax upstream 199b7d0e1fd95e7b3eafa8c15eca692534142427](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/README.md): README task-family table. Official FL2VA supports endpoints, Ref2VA supports untimed multimodal references. Local indexed H3 guides are an implementation capability, not an official guarantee of arbitrary anchor fidelity.
- [Vimoo upstream df2ea2cbc0a4a21907f21adba3fa8c145f30902c](https://github.com/Vimoo-AI/Vimoo-1.0/blob/df2ea2cbc0a4a21907f21adba3fa8c145f30902c/README.md): README Lite TI2V examples. Optional first image, 24 FPS, 4n+1. Upstream documents /16 spatial alignment; this Fizgig adapter declares /32. Retain the stricter adapter contract.
- [Local baseline 6ad9ffd3b3a130616c26b9a9860a58834bddad31](https://github.com/primeinc/Fizgig/tree/6ad9ffd3b3a130616c26b9a9860a58834bddad31): `src/fizgig/families/{minimax,vimoo}.py`, `src/fizgig/scripts/studio_worker.py#_cond`, `src/fizgig/minimax/continuation.py#piece_prompts`. Native slots for endpoint, first-frame and reference-only jobs; indexed path for temporal windows and experimental mixed conditioning.

## Controlled spike

Use a real source video, withhold all but four frames at irregular indices, and test the resulting clips against the withheld footage. Compare generic, generated and manually written prompts; hold seed/canvas/steps constant, then repeat seeds. Test a fixed camera and a moving camera. Record wall-clock time, peak VRAM, anchor fidelity, motion at the joins, and actions occurring in unintended spans. Test 57 as a non-boundary guide.

Use the reference checkpoint separately when assessing mixed appearance-reference and temporal-guide conditioning; that mixed path is experimental and not established by a CPU test. Switching to the reference checkpoint defaults to reference-only generation. Select a mixed strategy deliberately to test it. With the standard checkpoint, appearance references are used for VLM context only.

## Deliberate limits of this spike

- No automatic source-time inference without human review, EXIF/OCR cleanup, optical-flow routing, scene-cut classifier or stabilization. Images use the existing upright/color-space handling and centered Studio crop.
- Optional FFmpeg assembly of completed pairwise clips is provided in Runs & outputs for a single validated run. It does not retime, remove duplicate boundary frames, enforce hard anchors, or claim reconstruction of unrecorded events. Independent source clips remain saved, and native multi-anchor continuation still produces its own clip.
- CPU tests verify controller behavior, request shape, API auth and worker dispatch without model weights. They cannot demonstrate GPU output quality or throughput.
- The existing upstream signature gate and complete CPU suite run in `.github/workflows/checks.yml`. Sequence Studio's dedicated workflow runs its focused controller, native subsystem and Chromium acceptance without repeating the complete CPU suite. The `windows-upload` job in Checks separately verifies the training-folder concurrent upload and resume contracts using a Windows runner.


### Per-job measurements

Native video renders attach their own worker wall time and, when CUDA
reports them, peak PyTorch allocated and reserved GiB to the existing queue
result. These measurements survive page reload and JSON export. Wall time
covers image conditioning, generation, decode, and video-file encoding in
the worker, not queue wait, model load, or final output copying. Peak counters
are reset after guide encoding in the native clip renderer; they do not
include transient model-load/guide-encoding peaks or other processes' VRAM.
Compare the same model, resolution, seed and strategy when evaluating them.


Results show the native continuation piece schedule, including the prompt actually selected for each piece. Short transition prompts can be skipped by the native piece-midpoint selection; use pairwise mode when each transition must receive its own independent prompt. Completed previews remain mounted when other queue jobs update. For cancellation of the active render, use the native Studio button and its Cancel control; this is a shared queue.

Native slot requests reject missing images and unsupported or repeated slots rather than silently dropping a condition. When the speed adapter is not configured, the editor uses base-model steps and disables its strength control; crossing zero strength selects the corresponding native step default.

### Upstream integration (9.9.2)

The experimental branch integrates the 24 upstream commits from common ancestor `e0c55f45df518a9efe84987d7389e04a078dfd36` through [`e011d1f6e23567792e95c0e76c587e285f3ecf51`](https://github.com/shootthesound/Fizgig/tree/e011d1f6e23567792e95c0e76c587e285f3ecf51), including their regression tests and release documentation. The existing whole-tree callable-signature gate remains enabled. Three overlapping hunks were reconciled in preview seed display, the shared Studio reference crop path (use `is_ref`, not checkpoint mode, to distinguish mixed temporal guides), and application upload wiring. Sequence uploads remain separate from training-folder drops. Native Studio's newly expanded H3 dimension choices come through the same family layout, not a fork-specific size registry.

## Post-merge workflow (WI-877)

**Analysis:** The main Analyze sequence and infer all action is incremental. Existing
non-empty captions, global continuity and transition prompts are not overwritten.
The advanced Replace all action requires confirmation. The UI checks the native
render plan before submitting GPU work and shows missing inputs in a readiness
status. Oversized transition instructions now return a visible error rather than
silently deleting material after 12,000 characters. For Sequence requests, the caption output budget is configurable (64–2048
tokens, default 512) and reaching that budget without a clearly complete
generation causes a visible error instead of saving partial text. Increase the
budget and retry. Human quality review is still required for completed captions.

**Caption disclosures:** Each keystone and appearance-reference card keeps its
individual expanded/collapsed state through input updates and redraws; the
state is stored with the local Sequence project. The editor's project JSON
continues to reference uploads on the originating server.

**Activity and progress:** The sidebar distinguishes running training, Studio
worker activity and Studio waiting jobs; the training/caption queue still has
its own scheduler and control. Upload progress uses bytes actually transferred,
caption-batch progress counts completed requests, and render progress uses
the native worker's done/total steps when available. Without a measurable
step count the progress bar is indeterminate. Time remaining is not invented.
Navigating away from Studio does not implicitly pause queued renders.
Explicit Pause/Resume controls remain in the original Studio.

**Saved renders:** Queue entries live in `user_data/studio_queue.json`;
finished, failed and explicitly removed requests are indexed separately in
`user_data/studio_runs.json`. The historical index retains each request's
model, parameters, job provenance and saved paths as the short queue is cleared
or trimmed. Old records evicted *before installing this change* cannot be
recovered from the queue index; on upgrade the surviving done/failed queue
records are imported. Saved files themselves remain in Studio_Outputs.
A corrupt or unwritable history file is reported and blocks destructive queue
clearing rather than losing unarchived records.

**Attempts and variants:** One Sequence project has a stable project ID. Each
Queue inference action creates a new run ID shared by its submitted segment
jobs. Retry/Rerun offers a chooser when several historical jobs could be
selected; every rerun uses the exact saved native settings, gets a fresh run
ID and records `retry_of`. It never overwrites the old file. Original and
tweaked videos remain distinct media variants of the same job, not separate
generation attempts. The Runs & outputs view groups projects and attempts,
provides a per-job video selector, side-by-side comparison and optional exact
native request inspection.

**Pairwise assembly:** Once every pairwise segment in a recorded attempt is complete,
expand that attempt in Runs & outputs and choose **Assemble final pairwise video**.
Select Original or Tweaked outputs and explicitly choose whether to **Keep audio**
(all clips must have an audio stream) or produce a **Silent final video**.
The same native FFmpeg binary used by Fizgig's clip writer reencodes a combined
MP4 after verifying that all source IDs belong to one project and run, are
chronological and point to saved files in Studio_Outputs. Source clips are
never deleted. The export runs independently of GPU queue scheduling, reports
the actual number of encoded frames and output duration as FFmpeg reports
them, and uses an indeterminate progress bar when no verified total is known.
A successful export is decoded again before being registered in the durable
Studio render history, so it remains available after navigation and queue
pruning. Incompatible resolutions or missing audio in Keep audio mode are
reported rather than silently changed. Do not infer seam quality, motion
consistency or source-timeline authenticity from assembly success.

**Continue is not the same as Retry:** Native Studio's Continue and Loop back
operate on the current worker's in-memory `last_clip` and compatible engine.
Fizgig does not yet rehydrate an arbitrary saved historical MP4 into that
state. The history viewer therefore offers safe Retry/Rerun but does not
mislabel it as historical video continuation. Native interactive Continue
remains available in Studio without hiding its advanced settings.

**Verification:** The Node behavioral contracts in
`checks/sequence_studio_contract.cjs` and `checks/studio_runs_contract.cjs`,
Python queue/history tests, browser fixture and existing CPU checks provide
non-GPU regression coverage. A real GPU reconstruction remains a separate
acceptance requirement.

**Saved editor snapshots (WI-877):** Each new Sequence render attempt saves one immutable project snapshot with its first submitted job (up to 512 KB). In Runs & outputs, open the specific attempt and choose **Continue editing this saved sequence…** to restore its images, captions, prompts, and generation settings to the editor after explicit replacement confirmation. It creates no new render until the user queues another one. Older jobs created before this feature may have native render settings and output paths without a complete project snapshot; do not claim those can restore their original editor state.

**Pairwise recovery:** Each queued pairwise segment records its zero-based index and expected segment count. Retrying a failed or removed pairwise segment stays in the original attempt and preserves the previous failure record. Assembly only becomes available when every required segment index has a completed version; the user can choose which successful version to use for a segment if multiple exist. New attempts with another strategy remain separate comparison variants. Audio choices and original/tweaked sources are explicit, and no intermediate files are deleted.

**Existing Studio media:** Manual Save and Save every render now index newly saved Studio image, video and audio files without requiring a queued job. The saved-file record does not invent a native render request or offer an unsupported rerun. **Find older saved files** in Runs & outputs imports files already on disk under the configured Studio_Outputs/images, videos and songs folders; it never edits the originals or follows symlinks. Older imported media may lack an exact prompt/LoRA history. A scan is capped at 5,000 files and reports truncation.

**Automatic assembly (opt-in):** Pairwise strategy offers **Assemble final MP4 when all pairwise transitions finish** and an explicit final-audio choice. The existing GPU queue runs each clip normally, and completion of the last required successful segment schedules FFmpeg CPU assembly without requiring the Sequence tab to remain open. Source pairwise MP4s are always preserved; deleting generated inputs is intentionally not automated. If FFmpeg assembly fails or the server stops during it, the source clips remain and the Runs & outputs manual **Assemble final** action is the recovery path. The sidebar shows active FFmpeg output frame counts without inventing an estimated percent.


## Release and acceptance evidence (WI-877 follow-up)

The maintained installation source is [primeinc/Fizgig](https://github.com/primeinc/Fizgig),
not the original upstream. The Windows installation artifact built by
`.github/workflows/windows-install-bundle.yml` contains a credential-free Git
checkout and the normal Windows installer. Its Git commit and remote are checked
before publishing the artifact, and again after extracting it. It is **not** a
precompiled executable, does not bundle NVIDIA drivers, PyTorch, model weights,
or a configured GPU. The side-by-side clone migration in `docs/INSTALL.md`
leaves existing ZIP installations and output media untouched.

Do not claim complete acceptance from archive creation or synthetic browser tests
alone. Release closure requires the exact reviewed commit, green Linux/Windows
unit gates, actual Chrome/HTTP/FFmpeg browser test, independently assessed PR
diff, a verified available installation artifact, and clean workstation tests
for Python dependency install, launch, Qwen3-VL caption, multi-keystone sequence
render, history persistence, assembly and update. Record unavailable GPU/live
observations as **unverified**, never as passed.
