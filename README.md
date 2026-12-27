# Project N — Local communication companion and research laboratory

Project N is a free, open-source, local-first observational companion motivated by a father's desire to better understand his child's individual ways of communicating. It aims to help people, families and therapists notice, remember and investigate communication patterns without speaking for the individual or making ungrounded claims about intent.

**Current status: local research prototype.** The legacy HTTP demo is synthetic-only; a separate local audio extraction path supports operator-authorized files without Keychain or an application vault. Full persistent notebook, clinical interpretation and model validation are not ready. Model promotion is disabled.

## Project N 2.0

- Useful private observational diary before custom model training.
- Time-aligned, multi-resolution acoustic, motion, context and interaction observations; explicit missingness and source attribution.
- Episodic memory plus a versioned personal pattern lexicon, hypotheses and counterevidence.
- Optional frozen local multimodal models and pretrained encoders, benchmarked against simple deterministic baselines.
- Child agency, independent AAC, dissent, non-diagnostic framing and no automated intervention recommendations.
- Chronological replay, reproducible candidate evaluation and independent review before any deployment.

## Active documents

| Document | Purpose |
| --- | --- |
| [Vision and architecture](docs/VISION_V2.md) | Normative target architecture and research direction |
| [Trusted local research](docs/LOCAL_RESEARCH.md) | Unattended execution, practical privacy and deployment profiles |
| [Evaluation contract](docs/EVALUATION_V2.md) | Hypotheses, comparison baselines, leakage prevention and evidence requirements |
| [Roadmap](docs/ROADMAP_V2.md) | Implementation reconciliation, acceptance criteria and DevCadence adoption |
| [System invariants](INVARIANTS.md) | Binding privacy, agency, safety and scientific integrity rules |
| [Agent instructions](AGENTS.md) | Development and research workflow |
| [Engineering standards](ENGINEERING_STANDARDS.md) | Existing engineering quality conventions |
| [Original whitepaper](docs/WHITE_PAPER.md) | Historical scientific background |
| [Original technical specification](docs/SPECS.md) | Historical implementation reference, not a current normative target |

See [documentation site](https://olostan.github.io/project_n/). Historical documents retain prior context but the V2 documents supersede conflicting assumptions.

## Local research and synthetic development

Python 3.11 or 3.12, uv and ffmpeg, on Linux or macOS. The audio path needs no GPU, MLX or video libraries; the legacy MLX experiments use the CPU backend on Linux. Flutter and React clients are experimental. Keep private data outside source checkouts and development tools. No cloud inference or external model telemetry.

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run python tests/check_markdown_links.py
uv run mkdocs build --strict
uv run pytest
# Explicitly opt into the ephemeral SYNTHETIC-ONLY demonstration:
PROJECT_N_SYNTHETIC_ONLY=1 uv run uvicorn server.main:app --host 127.0.0.1
```

The synthetic demo uses ephemeral stores and a mock keychain. It is not a persistent notebook and cannot establish clinical safety. Do not expose it to the LAN. For operator-authorized personal audio, use the standalone local path described in the [trusted local research contract](docs/LOCAL_RESEARCH.md). Future unattended local experiments do not require application-level encryption or Keychain. Candidate activation remains disabled; legacy real-data training remains disabled because its feature representation is invalid.

## Contributing

See [contributor guidelines](CONTRIBUTING.md). Clinical, accessibility, privacy, engineering and scientific critique are welcome. Do not contribute personal recordings or identifiable clinical data. Project N is licensed under Apache 2.0. It is not a medical device, emergency monitor or replacement for existing care or AAC.
