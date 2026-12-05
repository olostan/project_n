# Project N 2.0: research and delivery roadmap

This is the active roadmap. Phase 0–5 documents describe a historical prototype; their completion checkboxes are not evidence of deployment readiness.

| WP | Scope | Exit evidence |
| --- | --- | --- |
| WP0 | Brownfield reconciliation, scientific reset, quarantine unsafe paths | Repository state inventory, current contracts, synthetic-only server, candidate evaluation cannot pass on stored embeddings, no promotion |
| WP1 | Local observational notebook | Persistent encrypted media and metadata, explicit capture/retention/deletion, authenticated transport and review access, crash/restart recovery, usable diary without a model |
| WP2 | Representation laboratory | Versioned event/source attribution, real extracted tensors, immutable replay manifests, reproducible comparison against metadata/DSP/frozen baselines |
| WP3 | Local multimodal cognition | Measured runtime capabilities, timestamped observable descriptions, evidence-bound renderer and independent evaluation against structured output |
| WP4 | Personal lexicon | Cross-day reproducible motifs, per-modality retrieval, hypothesis/counterevidence ledger, neutral review |
| WP5 | Adaptive memory | Nightly consolidation, drift, annotation budget, candidate learning only if justified, complete promotion protocol |
| WP6 | Prospective usefulness and collaboration | Longitudinal caregiver utility, independent expert review, documented limitations; no population efficacy claim |

WP1 usability feedback begins once privacy gates are verified, not after WP6. Research WPs are not a promise that more complex methods outperform simpler ones.

## Current implementation reconciliation

| Existing path | Status / next step |
| --- | --- |
| extraction, models/contracts | Retain as experimental DSP/pose baseline; verify physical units, time alignment, source attribution, masking and quality against known signals |
| models/projection, clip_encoder | Legacy experiment; historical train/infer mismatch; uniform deterministic pooling replaces random initialization but does not establish validity |
| training/splitter | Historical episode-count split and mutable holdout; replace with explicit immutable manifests and session/time replay |
| training/train_projection | Synthetic tensor smoke tests only; retire mean-filled real-data training until actual feature storage exists |
| training/evaluate_candidate | Quarantined: previously scored stored embeddings without evaluating weights, mixed holdout neighbors, conflated similarity with probability |
| server/deps, storage/vault, rag | Ephemeral mock dependencies, no validated persistent two-key boundary; real data prohibited until WP1 |
| server/routes/models | Promotion and rollback disabled until full candidate bundle evaluation and atomic activation |
| server/services/card_builder | No automatic action recommendations; preserve recorded actions and outcomes for future historical review |
| app, ui | Retain prototype; audit pairing, encrypted outbox, permissions, deletion and accessible user workflow before personal data |
| CI | Useful engineering checks; do not treat synthetic fixtures, coverage or citation metadata checks as validation |

## WP1 acceptance checklist

- Explicit synthetic and private modes; private mode fails closed if any real storage, authentication or retention prerequisite is unavailable.
- OS-backed key management, authenticated encryption including metadata/derived vectors, persistent key recovery and encrypted backup/recovery policy. Define threat model: logged-in user, stolen device, other local users, network clients, development agents and backups. A review key is not an access boundary if the same unauthenticated endpoint can use the ingest key.
- Minimize temporary plaintext; no raw media in logs, shared system caches, cloud-backed directories, crash reports or external endpoints. Test actual OS/network isolation, not just import linting.
- Record permissions, opt-out/dissent, no recording by default, restricted locations, bystander permissions; independent deletion propagates to embeddings, indexes, annotations, exports, backup policy and model artifacts.
- Authenticated, bounded, retryable capture upload with per-client ownership and idempotent finalize; transport identity verified on both ends. Review API authorization separate from ingestion. Verify SSE, static serving and health endpoints cannot leak information.
- Restart/power-loss tests: atomic writes, database migrations, consistent references, key persistence, recovery and no silent data loss. A lightweight local diary works with inference disabled.
- Usability: one-tap capture/stop, clear recording indicator, timeline playback, neutral notes and optional corrections. Explicit unknown/refused/not observed states. Accessibility and caregiver burden review.

## WP2 acceptance checklist

- Source/actor attribution and modality masks; do not fabricate absent data.
- Persist exact extraction artifacts and provenance; separately version encoders and preprocessing; verify units and timestamps with synthetic ground truth.
- Reproducible chronological replay with fixed manifests, availability timestamps, session isolation, no leakage and candidate re-encoding. Compare metadata, DSP, frozen encoders, modality ablations and shuffled controls.
- Start with exact search and simple deterministic masked pooling. Measure representation quality, latency, peak memory, cost and missingness on the target hardware. No need for ANN, neural graph models or learned metric if simpler methods work.
- Publish a research decision record including negative results and next hypothesis, without private data.

## DevCadence adoption

Use DevCadence as an external engineering/research control plane, not a runtime dependency. Adopt as brownfield; record accepted commit, state, existing constraints, available hardware/runtime and outstanding blockers. Separate product decisions, scientific decisions and execution contracts. Each WP declares hypothesis or functional objective, immutable inputs, allowed data classification, explicit acceptance checks, negative controls, reproduction commands and artifact destinations. Independent scientific and engineering reviews inspect the same revision and adjudicate once. Failed hypotheses close an experiment with evidence, not with fabricated success. Serial resource admission on a shared host prevents concurrent inference, training and heavy validation from exhausting memory. Never send private recordings, embeddings, transcripts, personalized hypotheses or clinical notes to coding agents or remote endpoints. No automatic release to personal use, model promotion, or changes to clinical policy.

## First next action

WP0 is a partial foundational reset, not complete WP1. Review this PR and run CI; then adopt the exact resulting commit in DevCadence and implement WP1 as a bounded work package. Reconcile remaining legacy code/specs against the new normative contracts as each work package lands. Prefer small testable vertical slices over speculative framework migration.
