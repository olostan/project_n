# Trusted local research: operating contract

## Primary deployment

Project N is first a personal research laboratory on a trusted single-user computer. The trusted local account and its dedicated data directory are the default security boundary, not a separate vault service. This policy supersedes stricter legacy Keychain, biometric, two-key and mTLS requirements.

The operator chooses a private local data root outside source checkouts, cloud-sync folders and coding-agent workspaces. Use owner-only directory permissions, normal OS account protection and preferably FileVault or equivalent volume encryption. FileVault protects a powered-off or locked volume; it does not isolate processes running as the logged-in user. Do not claim that filesystem permissions alone protect against malware or other processes running under the same account.

## Unattended operation is mandatory

Once the OS account/volume is accessible and the operator has authorized the dataset and local workload, extraction, decoding, feature storage, local inference, indexing, replay, consolidation, experimental training, checkpoint writing and recovery must work unattended. No Keychain query, Touch ID, biometric interaction, review key, repeated consent dialog or remote authorization service may be a required dependency of local computation. Optional storage encryption must provide an unattended access path or remain outside the processing path. Do not promise operation across a reboot before the OS volume has been unlocked.

Local runtime adapters may access authorized media, tensors, embeddings, model-generated observations, checkpoints and indexes directly. Use process-local file access and explicit paths rather than a mandatory encryption/decryption service. Avoid needless copies and serialization. Persistent caches are encouraged when they improve throughput and reproducibility. User-configurable resource limits, resumable jobs and deletion/invalidation are operational requirements.

The machine may be online for software/model provisioning and ordinary use. Actual private-data processing must stay on the machine or an explicitly authorized local host, with no external inference, telemetry or automatic upload. Configure local models for offline operation and disable external telemetry; test network behavior independently. Network isolation must not require disconnecting the entire computer. Development agents and cloud CI receive synthetic fixtures, public source and non-identifying aggregate metrics only.

## Shared GPUs

Other programs may use the same GPUs and model server. When `PROJECT_N_COMPUTE_COORDINATOR=resource-leased` is set, take a lease through `compute.lease` before any GPU work, including each request to a shared model server, with `use` set to the exact model preset. The default, `none`, is for a dedicated host.

- Lease one bounded unit of work, release it, and check `lost` during long work. Unattended jobs use low priority. A busy resource is a delay, not a failed job.
- If a configured coordinator is unreachable, start no GPU work. CPU extraction, the diary and review continue.
- Leases are cooperative and forgotten when the daemon restarts, so they do not replace memory limits. Owner and use labels are visible to other local programs and must contain no personal content.
- Leasing a shared model server does not make it private. The listening address and content-logging rules still apply.

## Incremental implementation

- First deliver a local file/CLI batch path, persistent artifacts, deterministic lineage and recovery, without an HTTP service or Keychain. Do not delay this path for a mobile app, mTLS, app-level encryption or multiuser authorization.
- A local-only UI/daemon can use the same private root and OS account with explicit loopback binding. Keep existing ephemeral server as a synthetic demo until it has durable storage and safe local access. This is a data-loss/implementation limitation, not a requirement for a hardened vault.
- Remote/LAN clients are a separate optional capability. Require authenticated encrypted transport, ownership and consent before making private media accessible to network clients. Their absence must not block local jobs.
- Hardened multiuser or shared institutional deployment is a future optional profile. Application-level encryption, Keychain, separate keys, granular roles and audit systems may be useful there but are not mandatory for personal research.

## Scientific boundary

Authorized local experiments may run autonomously, including experimental candidate training and shadow inference on real observations. Store experimental results separately and label them unvalidated. No legacy candidate activation, unsupported clinical claims, inferred speech attributed to the individual or automatic intervention recommendation. Scientific deployment gates apply to accepting a model for caregiver-facing use, not to running experiments. No private data belongs in Git or external development prompts.

## Initial offline command

The first local audio extraction path reads a selected 48 kHz WAV/FLAC file, emits complete five-second feature windows independently for each channel, and records discarded tail samples and source digest. It does not upload, use the server, access Keychain, perform classification, or claim source attribution. It is a DSP research baseline (`audio_dsp_v2`), not the full multimodal pipeline. Use a private directory that is not synchronized to the cloud:

```bash
uv run python -m extraction.local_audio /path/to/authorized.wav --data-root ~/.project-n-research
```

The initial path loads only the audio dependencies, not video, model or GPU libraries. A local model server that receives private media must listen on loopback, not on the LAN. Support for arbitrary input rates, video, resumable scheduling and general model adapters belongs to the next work package. Do not place private input files in the source checkout.
