# Project N 2.0: research and delivery roadmap

This is the active roadmap. Phase 0–5 documents describe a historical prototype; their completion checkboxes are not evidence of deployment readiness.

| WP | Scope | Exit evidence |
| --- | --- | --- |
| WP0 | Brownfield reconciliation, scientific reset, quarantine unsafe paths | Repository state inventory, current contracts, synthetic-only legacy server and standalone local extraction path, candidate evaluation cannot pass on stored embeddings, no promotion |
| WP1a | Minimal local notebook | Import existing local clips, timeline, notes, AAC and vocalization review, deletion, restart recovery; usable without a model |
| WP1b | Capture and operations | Phone or web capture, retention policy, unattended queue, backup policy, accessibility review |
| WP2 | Representation laboratory | Versioned event/source attribution, real extracted tensors, immutable replay manifests, reproducible comparison against metadata/DSP/frozen baselines; H1 answered |
| WP3 | Personal lexicon | Cross-day reproducible motifs, per-modality retrieval, hypothesis/counterevidence ledger, neutral review |
| WP4 | Local multimodal cognition | Measured runtime capabilities, timestamped observable descriptions, evidence-bound renderer and independent evaluation against structured output |
| WP5 | Adaptive memory | Nightly consolidation, drift, annotation budget, candidate learning only if justified, complete promotion protocol |
| WP6 | Prospective usefulness and collaboration | Longitudinal caregiver utility, independent expert review, documented limitations; no population efficacy claim |

The personal lexicon precedes multimodal cognition because it needs only retrieval and review, while the multimodal model is the least certain component. WP1 begins with direct local file processing, not network or vault hardening. Usability feedback begins when the local notebook can reliably persist and delete data, not after WP6. Research WPs are not a promise that more complex methods outperform simpler ones.

## Current implementation reconciliation

| Existing path | Status / next step |
| --- | --- |
| extraction, models/contracts | Retain as experimental DSP/pose baseline. `audio_dsp_v2` tracks 50-2000 Hz and is not comparable with `legacy_audio_dsp_v1`, which halved pitch above 600 Hz; verify physical units, time alignment, source attribution, masking and quality against known signals |
| models/projection, clip_encoder | Legacy experiment; historical train/infer mismatch; uniform deterministic pooling replaces random initialization but does not establish validity |
| training/splitter | Historical episode-count split and mutable holdout; replace with explicit immutable manifests and session/time replay |
| training/train_projection | Synthetic tensor smoke tests only; retire mean-filled real-data training until actual feature storage exists |
| training/evaluate_candidate | Quarantined: previously scored stored embeddings without evaluating weights, mixed holdout neighbors, conflated similarity with probability |
| server/deps, storage/vault, rag | Ephemeral mock dependencies in legacy server; standalone local audio extraction bypasses server and vault. Replace with durable private-root storage in WP1a |
| server/routes/models | Promotion and rollback disabled until full candidate bundle evaluation and atomic activation |
| server/services/card_builder | No automatic action recommendations; preserve recorded actions and outcomes for future historical review |
| app, ui | Retain prototype; the lexicon scatter is a placeholder with arbitrary positions, not a projection; defer network/mobile hardening until after local processing works. Audit permissions, deletion and accessible workflow before private mobile use |
| CI | Useful engineering checks; do not treat synthetic fixtures, coverage or citation metadata checks as validation |

## WP1a: first vertical slice

- **Source.** Import clips already on the local disk, including home-camera recordings indexed by another local system. That system must grant export for the camera explicitly; the importer never works around a denied permission. Read clips in place or copy them into the private root, and never modify the source.
- **Presence is not authorship.** A label saying the person appears in a clip does not say who made a sound. Keep the label's origin (machine-suggested or human-confirmed), and record the sound's source separately as: the person, someone else, not a voice, or unsure. Clips from the same camera and hour are not independent.
- **Review.** Propose short sound segments. The caregiver marks the source and may add a neutral note. Asking for a meaning is optional and never required. Speech transcripts are not evidence about non-speech sounds.
- **AAC.** Record AAC events (device, card, gesture or choice; independent or prompted; refused) as first-class entries with the person's own selection, separate from adult interpretation.
- **Unknown.** Every observation can be *not recorded*, which differs from *observed: none*. No field is prefilled with an outcome, an action or a system suggestion.
- **Household privacy.** Other people appear in home recordings. Import only what is needed, honour their objections, and exclude private rooms.
- **Done when** a clip can be imported, reviewed, found again after a restart, and deleted together with everything derived from it.

Home-camera audio is compressed, distant and triggered by motion, so quiet or stationary moments are missing. Compare it with deliberate close recordings before drawing acoustic conclusions, and never mix devices without recording which is which.

## WP1b acceptance checklist

The items below complete WP1 and do not block WP1a.

- Explicit synthetic demo and trusted local research profiles. Private processing uses a dedicated local data root outside source control, cloud sync and development-agent workspaces. Prefer owner-only permissions and volume encryption; no mandatory application vault, Keychain or interactive approval.
- Unattended local file import, extraction, inference, caching, replay and candidate training; no server or network credential dependency. Measure restart recovery and throughput. Optional encrypted storage must not introduce a human dependency into overnight jobs.
- Keep temporary files and artifacts in the private root when practical; no raw media in shared logs, cloud-backed directories or external endpoints. Test network behavior, not just import linting. A connected host is allowed.
- Record permissions, opt-out/dissent, no recording by default, restricted locations, bystander permissions; independent deletion propagates to embeddings, indexes, annotations, exports, backup policy and model artifacts.
- Local import is mandatory. One-tap capture needs a phone or web client, so it arrives with LAN upload and is not on the critical path. When implemented, require authenticated encrypted transport, ownership and bounded retryable uploads; verify private endpoints and SSE do not leak information.
- Restart/power-loss tests: atomic writes, database migrations, consistent references, recovery and no silent data loss. A lightweight local diary works with inference disabled.
- Usability, once a capture client exists: one-tap capture/stop, clear recording indicator, timeline playback, neutral notes and optional corrections. Explicit unknown/refused/not observed states. Accessibility and caregiver burden review.

## WP2 acceptance checklist

- Source/actor attribution and modality masks; do not fabricate absent data.
- Persist exact extraction artifacts and provenance; separately version encoders and preprocessing; verify units and timestamps with synthetic ground truth.
- Reproducible chronological replay with fixed manifests, availability timestamps, session isolation, no leakage and candidate re-encoding. Compare metadata, DSP, frozen encoders, modality ablations and shuffled controls.
- Start with exact search and simple deterministic masked pooling. Measure representation quality, latency, peak memory, cost and missingness on the target hardware. No need for ANN, neural graph models or learned metric if simpler methods work.
- Publish a research decision record including negative results and next hypothesis, without private data.

The [first local experiments](RESEARCH_NOTES.md) are exploratory input to WP2. They do not complete any item above.

## DevCadence adoption

Use DevCadence as an external engineering/research control plane, not a runtime dependency. Adopt as brownfield; record accepted commit, state, existing constraints, available hardware/runtime and outstanding blockers. Separate product decisions, scientific decisions and execution contracts. Each WP declares hypothesis or functional objective, immutable inputs, allowed data classification, explicit acceptance checks, negative controls, reproduction commands and artifact destinations. Independent scientific and engineering reviews inspect the same revision and adjudicate once. Failed hypotheses close an experiment with evidence, not with fabricated success. [Shared GPU leases](LOCAL_RESEARCH.md#shared-gpus) and serial resource admission on a shared host prevent concurrent inference, training and heavy validation from exhausting memory. Never send private recordings, embeddings, transcripts, personalized hypotheses or clinical notes to coding agents or remote endpoints. Authorized local experiments and shadow inference may run autonomously; no automatic caregiver-facing model promotion or changes to clinical policy.

## First next action

WP0 is a partial foundational reset, not complete WP1. Follow the [trusted local research contract](LOCAL_RESEARCH.md). Review this PR and run CI; then adopt the exact resulting commit in DevCadence and implement WP1a as a bounded work package. Reconcile remaining legacy code/specs against the new normative contracts as each work package lands. Prefer small testable vertical slices over speculative framework migration.
