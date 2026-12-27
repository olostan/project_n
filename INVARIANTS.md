# Project N: binding system and research invariants (V2)

These rules supersede conflicting legacy specifications. See [vision](https://github.com/olostan/project_n/blob/main/docs/VISION_V2.md), [evaluation](https://github.com/olostan/project_n/blob/main/docs/EVALUATION_V2.md) and [roadmap](https://github.com/olostan/project_n/blob/main/docs/ROADMAP_V2.md). Requirements for future private use are not claims of present implementation.

## Invariant 1: privacy and local execution

Personal media, observations, embeddings, metadata, hypotheses and clinical information stay within the operator-authorized local environment. No external inference, telemetry or personal data in Git/CI/development prompts. The trusted single-user OS account and private data directory are the default boundary; FileVault or equivalent is recommended. Keychain, biometric prompts, two-key vaults and application-level encryption are optional and must never block authorized unattended local extraction, indexing, inference or experimental training. Separate network-facing access from local computation. Test network behavior; import scans alone do not establish isolation. Require durable storage and explicit deletion/recovery behavior for personal use; do not claim the ephemeral legacy server provides these. See [local research contract](https://github.com/olostan/project_n/blob/main/docs/LOCAL_RESEARCH.md).

## Invariant 2: measured hardware resource admission

Measure actual RAM, accelerator allocations, latency, context and headroom. Bound inputs, queues and concurrency; stop cleanly on resource exhaustion. Hardware-specific limits are tunable validated profiles, not universal constants.

## Invariant 3: frozen foundation models by default

Foundation encoders and generators remain frozen in normal operation. Authorized local experimental training can run unattended; record reproducible candidate lineage. Independent evaluation is required for accepting a candidate into caregiver-facing inference, not for running an experiment. No autonomous weight updates to accepted inference.

## Invariant 4: preserve sensory information

Preserve original temporal ordering, attribution, modality masks and signal quality; missing is not zero or negative evidence. Avoid phonemic collapse, forced single-vector fusion and fixed semantic labels. Retain deterministic baselines and use pretrained features only if empirically justified.

## Invariant 5: gated activation

No model promotion or rollback to unverified checkpoints. Require candidate re-encoding, immutable bundle and evaluation provenance, chronological replay, accepted baselines, explicit review, verified staging, atomic activation and recovery. Current legacy model activation is disabled. A failed or pending evaluation never passes by default. A research hypothesis can fail without the experiment failing.

## Invariant 6: epistemic separation

Keep measured observations, human reports, historical associations, clinical references and model-generated hypotheses distinct, with provenance and availability timestamps. Show contradictory evidence; unknown and abstention are first-class outputs. Do not present unsupported causes, emotion/intent translation, probabilities inferred from similarity, or clinical claims.

## Invariant 7: independent safety boundary

No diagnosis, reassurance about absence of pain/distress, automated medical decisions or intervention recommendations. Experimental signal deviation monitoring is not clinical screening. Direct caregiver assessment and existing clinician-approved care remain independent of the system; no withheld support or provoked distress. Clinical instrument use must respect its validated scope and professional oversight.

## Invariant 8: child agency

Capture is voluntary, explicit, limited and immediately stoppable. Respect assent, dissent, bystander privacy and restricted spaces. Independent AAC and communication remain the individual's own; no generated speech attributed to the person. Do not optimize for compliance or suppression of self-regulation. Preserve refusals and unknown responses.

## Invariant 9: scientific lineage

Version dataset, encoder, feature, model, calibration and index artifacts. For each query use only information available by its cutoff; partition whole sessions/days, and use separate fixed calibration and sealed evaluation manifests. No leakage from later labels, holdout tuning or cross-version embeddings. Report denominators, missingness, uncertainty and negative findings. Deletion invalidates dependent artifacts; reproducibility never overrides consent.

## Invariant 10: backend neutrality, local runtime

The core runs on CPU without an accelerator framework. MLX on Apple Silicon and llama.cpp on NVIDIA GPUs are optional; allow other reviewed local runtime adapters based on measured capability, license, isolation and benchmark evidence. Existing code and CI retain the stricter no-cloud/no-PyTorch-import gate until an adapter-specific isolation and verification design is accepted. No remote endpoint may receive private data.

## Verification

Maintain executable regression tests, synthetic fixtures, failure-path tests and documentation reconciliation. Technical verification is not clinical validation. See [roadmap](https://github.com/olostan/project_n/blob/main/docs/ROADMAP_V2.md) for gated acceptance.
