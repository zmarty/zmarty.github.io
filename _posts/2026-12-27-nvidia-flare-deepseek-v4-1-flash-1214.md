---
layout: post
title: "Running DeepSeek-V4.1-Flash 1214 at 457 tokens/sec with NVIDIA Flare"
date: 2026-12-27 11:00:00 -0800
categories: [AI]
tags: [llm, local-inference, deepseek, flare, nvidia, rtx-pro-6000]
description: "A week using DeepSeek-V4.1-Flash 1214 for DevOps and coding, and how fast it runs on four RTX PRO 6000s with NVIDIA Flare."
---

DeepSeek released a new checkpoint of V4.1-Flash this month, and for the work I do it's firmly in frontier model territory. I've used it exclusively for the past week. The difference from the smaller models I've run locally is impressive: I can use it in place of a commercial model for DevOps, terminal work, and most coding tasks. In [DeepSeek's own tests](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#introduction), 1214 went from 39.2 to 61.1 on Terminal-Bench 4.1, just behind GPT 6.2 Sol at 61.5.

I'd been serving DeepSeek with vLLM on [the four-RTX PRO 6000 machine I built for it]({% post_url 2026-11-18-four-gpus-on-am5 %}). I switched to NVIDIA Flare for speed. On the same machine and the same benchmark prompts, Flare 1214 processed uncached 32K prompts at **71,937 input tokens/sec (+366%)** and generated **457 output tokens/sec on one stream (+85%)** or **1,412 across eight streams (+146%)**. On a 32K prompt I went from waiting 2.12 seconds for the first token to 0.46 seconds. My vLLM baseline was the previous 1017 checkpoint; I also ran 1017 on Flare to see how much of the difference showed up without changing checkpoints.

## How fast it runs on my machine

| Measurement | vLLM 1017 | Flare 1017 | Flare 1214 | Flare 1214 vs. vLLM 1017 |
|---|---:|---:|---:|---:|
| Uncached 32K prefill (input tokens/sec) | 15,424 | 53,297 | 71,937 | +366% |
| Median 32K time to first token (sec) | 2.119 | 0.615 | 0.456 | 78% less time |
| Single-stream output (tokens/sec) | 246.9 | 421.5 | 457.1 | +85% |
| Eight-stream aggregate output (tokens/sec) | 573.0 | 1,053.3 | 1,411.8 | +146% |

The 1017 comparison is why I switched. With the checkpoint held constant, my Flare setup processed prompts **3.46× as fast** and generated **1.71× as many tokens per second** on one stream as my vLLM setup. Then 1214 added another 35% on prefill and 34% across eight streams. That second step changed both the core and the Flare version, so I can't attribute the gain to the new weights alone. I didn't benchmark 1214 on vLLM.

I replayed the same raw token IDs through the streaming API in all three setups. There was one warmup and three measured runs for each case: an uncached 32,768-token prompt, one short prompt generating 1,024 tokens, and eight of those decode requests at once. Prefill is input tokens divided by time to first token as seen by the client. The eight-stream number is total output across the batch, not what any individual stream gets. These were short runs, not a sustained load test.

## How 1214 compares

These are [DeepSeek's published scores](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#introduction), not tests I ran. I kept the older checkpoint and two proprietary models in the table because they show both where 1214 caught up and where it still trails.

| Benchmark | DeepSeek 1017 | DeepSeek 1214 | GPT 6.2 Sol | Claude Opus 5.5 |
|---|---:|---:|---:|---:|
| Terminal-Bench 4.1 | 39.2 | **61.1** | 61.5 | 66.4 |
| Terminal-Bench Science 0.1 | 11.3 | **46.5** | 67.1 | 63.3 |
| SWE-sweep | 4.9 | **13.1** | 11.6 | 10.1 |
| OSWorld V2.1 (offline subset) | 74.9 | **83.3** | 75.5 | 87.2 |
| THU-ResearchMath (private benchmark) | 42.7 | **65.7** | 86.2 | 81.3 |

DeepSeek used Claude Code for its 1214 coding-agent tests. It also published a [chart of task scores versus time to finish](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/assets/dsv41_pareto.png). The newer checkpoint can call tools in parallel, so it can spend less time waiting even when it generates about the same number of tokens.

## What I use it for

One of the main things I use it for is keeping my home network up to date. I keep a `~/agents` folder with inventories and runbooks for the network, storage, media setup, and the machines where I run [Pi and Paseo]({% post_url 2026-08-27-my-personal-llm-toolchain %}). When I start a session or schedule a job, I can point the agent at those notes instead of explaining which software and hardware I run every time.

I have two recurring jobs in Paseo:

- **Every day, check for Pi and Paseo updates.** The agent checks what's installed against upstream releases and tells me what's new. It doesn't install the update. When I do upgrade, I can have it check things like whether the custom models I configured in Pi still show up in Paseo.
- **Every week, check my network and servers for CVEs and updates.** The agent uses the inventory to look for advisories that apply to the versions I actually run, including UniFi firmware and the software on my Linux machines. I want to know whether I'm affected, what version fixes it, and what I should patch first. A CVE for a service I don't run isn't useful to me. The agent reports what it finds; I decide what to upgrade.

I use the same setup for one-off work. When video started buffering over WireGuard, I had it compare SMB and NFS reads and put together a test build with different read-ahead settings. For coding, I had it fix stale metadata and duplicate events in a Python service, add regression tests, and run them before committing. The scheduled jobs keep me from forgetting to check; the interactive sessions are where I work through the findings.

## Getting it running on Flare

[NVIDIA Flare](https://github.com/NVIDIA/flare-local-inference) doesn't load the same model shards as vLLM. It runs a prepared package called a *core*, which bundles the weights, tuned kernels, and captured CUDA graphs for specific GPUs. [Local Inference Lab published a signed 1214 core](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE/blob/gb202/README.md) for three or four RTX PRO 6000s. I built Flare v0.7.8 from NVIDIA's Dockerfile and selected the four-GPU deployment (`gb202-tp4`). I didn't have to convert the model myself.

I kept the same OpenAI-compatible endpoint when I switched. One thing I did have to change in Pi: Flare rejected `chat_template_kwargs.thinking`, so I switched the key to `enable_thinking`. I checked that turning thinking off actually produced zero reasoning tokens, not just a successful HTTP response.

## Setup instructions

<details markdown="1">
<summary markdown="span">Build Flare and serve the 1214 core on four RTX PRO 6000s</summary>

This is the `gb202-tp4` deployment with the Engram table on NVMe. You'll need Linux, Docker with the NVIDIA Container Toolkit, four RTX PRO 6000 Blackwell cards, and about **481 GiB** for the pinned model download, plus space for the Docker build. Stop any server already using these GPUs or port 8000 before launching.

**1. Build the runtime.** I used NVIDIA's unmodified Dockerfile at `v0.7.8`:

```bash
git clone --depth 1 --branch v0.7.8 \
  https://github.com/NVIDIA/flare-local-inference.git
cd flare-local-inference
docker build -t flare-local:v0.7.8 .
```

**2. Download the prepared core.** Use the Hugging Face `hf` CLI. This is the Local Inference Lab package, not the native DeepSeek weights used by vLLM:

```bash
CORE="$PWD/flare-1214-gb202"
hf download local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE \
  --revision 78f843312713e659ad02c9ba429dca93b663a373 \
  --local-dir "$CORE" --max-workers 4
```

**3. Start Flare.** This runs in the foreground and binds the unauthenticated API to loopback. On first launch, review the publisher key and license before accepting; the named volume keeps that decision for later runs. Leave signature verification on.

```bash
docker run --rm -it --init \
  --gpus '"device=0,1,2,3"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$CORE,target=/model,readonly" \
  -v flare-1214-home:/home/flare \
  flare-local:v0.7.8 run /model/model.safetensors --offline \
  --publisher-keys /model/publisher.json \
  --deployment gb202-tp4 --gpus 0,1,2,3 \
  --max-concurrency 32 --mtp-draft-tokens 7 --scheduler-policy balanced \
  --embedding-table-storage disk --embedding-table-cache-size 32G \
  --prefix-cache-memory 16G --kv-cache-limit memory --memory-limit=-2G \
  --host 0.0.0.0 --port 8000
```

Disk-backed Engram uses `io_uring`, which is why this example relaxes the container's seccomp profile. This command leaves the stock Flare preflight on. My host needed a reviewed performance-check override; if yours stops there, check `flare doctor` and the [publisher's prerequisites](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE/blob/gb202/README.md#hardware--host-prerequisites) rather than copying a host-specific override.

**4. Check readiness** in another terminal:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
```

The model ID is `DeepSeek-V4.1-Flash`; the OpenAI-compatible base URL is `http://127.0.0.1:8000/v1`.

</details>
