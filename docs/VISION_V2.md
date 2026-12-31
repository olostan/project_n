# Project N 2.0: longitudinal communication understanding

**Status:** normative target architecture, not a claim of implemented or clinically validated capability. December 2026. Read with the [evaluation protocol](EVALUATION_V2.md), [implementation roadmap](ROADMAP_V2.md) and [invariants](INVARIANTS.md). This document supersedes conflicting architecture and scientific assumptions in the Phase 0–5 documents, which remain useful historical references.

## Mission

Build a free, local-first observational companion that helps a person and their chosen caregivers recognize individual communication, retain context across time, and investigate patterns with appropriate uncertainty. Start with a useful diary; earn every additional inference capability through evidence. Communication is not limited to speech. No machine-generated statement is attributed to the person, no behavior is assumed to be pathological, and no inference is represented as a translation of internal intent. Preserve refusal, dissent, autonomy, enjoyment, and independently initiated AAC as outcomes in their own right. Do not optimize for compliance, eye contact, or reduced stimming.

## Architecture

1. Capture: explicit, brief, opt-in recordings and optional caregiver notes. No continuous passive recording by default. Keep capture timestamps, session identity, device, consent scope and modality availability; support independent deletion and retention.
2. Extraction: preserve waveform-derived pitch, voicing, spectral/temporal structure, pose and motion alongside optional frozen pretrained features. Signal quality and attribution are per modality and interval. Unknown is a valid value; do not turn missing audio into silence or missing video into motionless behavior. Distinguish camera motion, other speakers, TV, background sounds and occlusion from the person's activity.
3. Event stream: aligned audio, movement, context, observable interaction, caregiver action offered/performed/refused, AAC events and outcomes with original timestamp ranges. Preserve sequence, multiple timescales and missingness; do not collapse all sensory information into a single vector.
4. Episodic memory: original observations and revision history, evidence availability timestamps, representation-specific indexes keyed by extractor/model/preprocessing versions. Exact nearest-neighbor search is sufficient initially. Keep sensory similarity separate from contextual similarity and outcome similarity.
5. Semantic memory: versioned pattern IDs, alternative hypotheses, contradictory observations, provenance and uncertainty. Pattern occurrence is not proof of communicative intent. Cluster splitting/merging must preserve historical identity and evidence.
6. Local cognition: frozen multimodal models may propose timestamped observable descriptions and synthesize retrieved evidence. Schema validation and evidence references are necessary but not sufficient for factual accuracy; human review and abstention remain essential. Do not pass unsupported hypotheses as facts, and never allow a model to execute actions or override safety/privacy policy.
7. Presentation: first show directly observed events and matched clips, then caregiver reports, associations and clearly labeled hypotheses, including counterexamples. A useful interface must work when no model is installed, all models abstain, or a sensor fails.
8. Consolidation: unattended local background jobs identify recurrence, drift, counterexamples and high-value neutral annotation questions. Initially update indexes and hypothesis records only. Candidate parameter learning may run autonomously as a separate reproducible local research activity, never an automatic deployment.

### Time and representation contracts

Use capture time and availability time independently; a later annotation of an older recording was not known earlier. Session IDs prevent adjacent windows from crossing validation partitions. Use original media timebase and explicit alignment uncertainty. Events can represent 10–100 ms acoustic structure, subsecond gestures, seconds-long interaction sequences or longer episodes; durations are exploratory rather than fixed semantic boundaries. Represent each modality using its own versioned encoder, dimension, confidence/quality and provenance; fuse only for a defined question. Begin with deterministic masked pooling, sequence alignment and simple statistical models; compare learned temporal pooling and graph models only when justified.

### Model and framework policy

The core (import, extraction, storage, diary, retrieval) runs on an ordinary CPU, on Linux or macOS, without MLX. Accelerators are optional adapters: MLX on Apple Silicon, llama.cpp or ONNX Runtime on NVIDIA GPUs. Python, FastAPI, Flutter and React are retained where useful. No cloud inference or external model telemetry. A model server that receives private data must listen on loopback only, and must not log content. Provision pinned weights separately from private-data processing.

Model capabilities are measured, not inferred from family names or parameter count. Candidates as of December 2026, none of them validated for this population:

| Purpose | Candidates | Known limits |
| --- | --- | --- |
| Visual context, evidence-bound rendering | Qwen4-35B-A3B through llama.cpp | Text, image and video input; its model card lists no audio input |
| Vocal similarity | DSP baseline first; then BEATs, HuBERT, BabyHuBERT, Perch 2.0 | Speech models can encode who is vocalizing better than what differs between sounds |
| Who made the sound | BabyHuBERT voice-type model, plus caregiver review | Trained on recordings of younger children |
| Audio description | Qwen3-Omni and other audio language models | Experimental only: open models score poorly on acoustic attributes even for speech |
| Movement | Pose and optical flow, compared side by side | Landmarks can miss repetitive movement |

Do not assume sparse active parameters equal resident memory, or that language models preserve non-speech vocal structure. The diary requires no model.

Resource admission must account for actual host RAM, measured peak allocations, OS headroom, competing workloads, and cancellation; use bounded context, sampling and sequential residency. No hardcoded hardware-specific capacity is a scientific invariant. Existing MLX limits remain conservative legacy test defaults until replaced by verified profiles.

### Personal learning

Start with unsupervised or weakly supervised recurring motifs across sessions; use neutral IDs rather than names implying meaning. Separate who produced a signal, whether it recurs, when it occurs, how others responded and whether independent confirmation exists. Store alternative hypotheses and contrary examples. Review questions should maximize expected information gain subject to annotation burden, never seek confirmation of an AI-suggested intent. Use cross-day reproducibility and negative controls before interpreting clusters. Do not treat observer agreement as access to internal experience.

### Trusted local operation

The primary profile is a trusted single-user local machine. Authorized jobs may directly access a private filesystem data root and run unattended without Keychain, separate review keys, biometrics or an encryption service. Prefer OS permissions and volume encryption. Optional hardened deployment and mobile/network access are separate from local execution and must not delay it. The host may be online; private-data processing is local and external inference/telemetry is prohibited. See the [operating contract](LOCAL_RESEARCH.md).

### Safety

This is observational research software, not a diagnostic or monitoring device. The existing acoustic/motion deviation heuristics are experimental and not pain detection. Absence of an alert never implies safety. Automated intervention suggestions and medical reassurance are out of scope. Preserve caregiver-initiated direct observation and existing clinician-approved communication supports independent of the software. No trial delays or withdraws support; no intentional provocation of distress. Any clinical instrument use requires appropriate scope and professional review.

### References and evidence scope

- [ASHA AAC practice guidance](https://www.asha.org/practice-portal/professional-issues/augmentative-and-alternative-communication): independent individualized communication support.
- [BEATs](https://proceedings.mlr.press/v202/chen23ag.html): general audio representation candidate, not validation for this population.
- [DINOv3](https://arxiv.org/abs/2508.10104): general visual representation candidate.
- [Qwen3-Omni](https://arxiv.org/abs/2509.17765): candidate audio-visual foundation model; see [measured limits of open audio language models](https://arxiv.org/abs/2611.11573) (preprint).
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): candidate visual model.
- [BabyHuBERT](https://arxiv.org/abs/2509.15001): speech representation trained on child-centred recordings.
- [PRISM](https://arxiv.org/abs/2611.23646): repetitive-movement measurement without relying on landmarks (preprint, six participants).
- [Original scientific background](WHITE_PAPER.md): historical clinical rationale and citations, not proof of system performance.

Clinical review, actual local model benchmarks and longitudinal data are required before efficacy claims. The project is not attempting to infer consciousness, diagnose autism, or generalize a single-person model to all autistic people.
