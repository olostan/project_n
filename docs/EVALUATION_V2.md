# Project N 2.0: prospective evaluation contract

Normative research protocol; supersedes the [legacy protocol](evaluation_protocol.md). No promotion or clinical claim is authorized by this document alone.

## Questions and comparators

| ID | Hypothesis | Required comparison |
| --- | --- | --- |
| H1 | Individual signals recur across sessions | Cross-day recurrence vs device/room/speaker and shuffled-session controls |
| H2 | Frozen encoders improve retrieval | Raw DSP/pose vs frozen audio and visual representations |
| H3 | Temporal order adds information | Sequence alignment vs deterministic pooling vs order permutation |
| H4 | Context helps without masking sensory signal | Metadata only vs sensory only vs late fusion |
| H5 | Personal learning adds value | Frozen models vs candidate learned projection with identical source features |
| H6 | Rendering reduces caregiver burden | Structured evidence vs evidence-grounded model narrative, equal underlying facts |
| H7 | Longitudinal memory helps | Current episode only vs timestamp-available historical evidence |
| H8 | Active learning reduces annotation work | Neutral targeted questions vs ordinary annotation, measure burden and agreement |

### Primary question and decision rule

**H1 is primary. H2-H8 are exploratory** until H1 is answered: with a small single-participant dataset, eight equal hypotheses would produce false positives.

- **Unit.** One reviewed vocal segment whose source is marked as the person. Calendar day is the independent unit for splitting and resampling.
- **Relevant match.** Two segments from different days that a reviewer, without seeing model output, judged to be the same kind of sound. This is a judgement of similarity, not meaning. Re-review a sample later to measure the reviewer's own consistency.
- **Measure.** Precision among the five nearest neighbours, taken only from other days.
- **Comparators.** Labels shuffled within day; metadata only (camera, hour, loudness, duration); and nuisance prediction of camera and day from the same features.
- **Provisional minimum.** At least 10 recording days, and at least 3 kinds of sound each seen on 4 or more days. Below that, report "not enough data".
- **Provisional decision.** Supported when the lower 95% bound, resampled by day, exceeds both the shuffled and the metadata-only results. Otherwise report not supported or inconclusive.

These values are provisional. Fix them in a dated protocol version before scoring the sealed days, using development days only.

A no-ML chronological diary and metadata-only retrieval are mandatory baselines. Each experiment adds one capability at a time, includes negative controls and modality ablations, and reports latency, peak memory, missingness and sample counts. Negative or inconclusive findings are successful research deliverables. Do not change the success threshold after seeing results without recording a new protocol version.

## Data and time

Each immutable dataset manifest contains pseudonymous episode/session IDs, capture interval, observation/annotation availability times, source and feature digests, consent eligibility, extraction version and group/split assignment. It stays in the private data environment, not Git or agent prompts. Deletion supersedes a snapshot and invalidates dependent results; never preserve deleted child data for reproducibility. No private child data may enter public benchmarks, CI or development agents.

Published research datasets do not replace the person's own recordings and say nothing about what their sounds mean. An openly licensed, consented dataset may be used only to check that the evaluation code detects leakage and handles cross-day splits, and only after the project owner approves that dataset by name. None is approved yet.

For each query cutoff, the training corpus, normalization, clustering, index, prompts, calibration and reference annotations may only depend on information available strictly before that cutoff. Query observations may be available at the cutoff; outcomes and later corrections are for scoring only. Partition by complete session and calendar day in a declared timezone; use temporal buffers for near-duplicate episodes. Detect overlaps and timestamp ambiguity; reject invalid manifests. Group resampling by session/day rather than treating neighboring windows as independent. Use separate development, calibration, and sealed evaluation datasets. A holdout is an explicit fixed manifest, not a fresh filter on outcome labels. Repeated use of a holdout for tuning invalidates its independence. For sparse samples report unavailable metrics rather than zero or perfect scores.

## Labels, endpoints and uncertainty

Do not use adult inference about intention or emotion as ground truth. Distinguish source attribution, descriptive signal similarity, context similarity, observed action, whether it was attempted/performed, refusal, independent AAC, and outcome. Unlabeled and ambiguous are not negatives. Settling is an observational endpoint, not proof of benefit or an objective to suppress self-regulation. For a subset obtain independently annotated observations and measure inter-rater agreement; adjudicate disagreements without manufacturing certainty. Capture unsuccessful and uneventful observations to reduce selection bias.

Report retrieval precision/recall, MRR with explicit relevance definition, coverage vs selective risk, confidence intervals and counts. Similarity is not a calibrated probability. Only estimate probability for a named observable event using held-out calibration and report Brier score/reliability and uncertainty when sample size permits. No compulsory minimum prediction coverage. For pattern discovery report stability under resampling and across sessions, nuisance-prediction controls and counterexamples; a two-dimensional visualization is not validation.

For interface utility measure time to find relevant evidence, task success, annotation time, optional caregiver utility, unsupported claims and correction rates. Interface conditions can be randomized when safe; acknowledge that natural language and table formatting cannot be fully blinded. Do not withhold support or deliberately cause distress. Report missing data, burden and dissent. A family single-participant longitudinal study does not establish generalizable clinical efficacy. Seek appropriate ethics and consent review before research dissemination or adding participants.

## Safety evaluation

Signal deviation is not distress or pain detection. Evaluate measurement correctness separately from observational clinical instruments; compare actual detector output to independently observed labels rather than using nearest-neighbor outcomes as a surrogate. Include degraded modalities, unknown attribution, false-alert burden and missed cases. No automated medical interpretation or intervention suggestions in initial deployment. A zero observed error count does not establish zero risk: report denominators and uncertainty; zero in 20 independent cases has an approximately 14% one-sided exact 95% upper bound, and correlated samples weaken this inference.

## Model lifecycle

Authorized local candidate training and shadow evaluation may run unattended under the [local research contract](LOCAL_RESEARCH.md); these do not imply acceptance for caregiver-facing inference. Current legacy evaluator and promotion routes are quarantined. No legacy checkpoint is grandfathered into use. Before enabling any promotion, implement and test:

- Candidate bundle digest over weights, preprocessing, pooling, standardization, model and tokenizer versions, calibration, retrieval snapshot and rendering policy; recompute features and embeddings under that candidate, never reuse cached embeddings of unknown lineage.
- Independently generated replay results comparing all relevant baselines and current accepted version, with explicit case counts, metrics, confidence intervals, missingness, unsupported outputs and safety limitations.
- Immutable machine-readable evaluation artifact binding code commit, candidate bundle, protocol and manifest digests, seed, hardware/runtime versions, and exact results; independent review of protocol conformance and data leakage.
- Explicit authorized review, verified bundle staging, atomic activation with restart recovery and last-known-good rollback; no DB pointer changes before loading succeeds; no suppressed load failures.
- Confirmed consent and appropriate local data handling. No application encryption or Keychain prerequisite for research. Technical test success is not clinical validation.

Research reports may be inconclusive. Missing evidence is a blocker, never an implicit pass.
