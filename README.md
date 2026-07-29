# DGX Spark LAN Cluster — Running vLLM over Gigabit Ethernet

> **TL;DR:** We successfully ran a 4-node vLLM inference cluster on NVIDIA DGX Spark machines connected via a regular Gigabit Ethernet switch. The path was not straightforward — this document describes what we tried, what failed, why it failed, and what finally worked.

---

## Results Summary

| Configuration | Status | Single request | 4 parallel requests |
|---|---|---|---|
| 2-node, `-tp 2` (102+103) | ✅ Works | 9.9s / ~10 t/s | 25.7s / ~16 t/s agg. |
| 4-node, `-tp 4` | ❌ Impossible | — | — |
| 3-node, `-tp 3` | ❌ Impossible | — | — |
| 2-node, `-tp 2` (103+100) | ✅ Works | 22.9s / ~4.4 t/s | 6.45s / ~62 t/s agg. |
| **4-node, `-tp 1 -pp 4`** | ✅ **Works** | **1.4s / ~71 t/s** | **2.0s / ~200 t/s agg.** |

The 4-node pipeline-parallel setup delivers **7x better single-request throughput** and **10x better aggregate throughput** compared to the 2-node tensor-parallel baseline — over a plain gigabit switch.

---

## Hardware Setup

| Node | Hostname | IP | Role |
|---|---|---|---|
| DGX Spark | spark-2d57 | 172.16.0.102 | Head node (Test 1) / Worker (Test 4) |
| DGX Spark | spark-a2d5 | 172.16.0.103 | Worker (Test 1) / Head node (Tests 3–4) |
| DGX Spark | spark-ab7a | 172.16.0.100 | Worker |
| DGX Spark | spark-3713 | 172.16.0.101 | Worker |

- **Switch:** TP-Link Gigabit Ethernet (all 4 nodes share one fabric)
- **Network interface:** `enP7s7` (1 Gbps) on all nodes
- **No QSFP / InfiniBand** connection between nodes
- **Driver:** 580.159.03 — important: 590.x has a CUDAGraph deadlock bug on GB10
- **CUDA:** 13.0
- **vLLM:** 0.23.1rc1.dev1551+g61aca5d75.d20260727
- **Model:** [QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ](https://huggingface.co/QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ) (~18 GB)

---

## Why This Matters

NVIDIA's official multi-node DGX Spark documentation assumes a direct QSFP connection between nodes. This guide demonstrates that distributed vLLM inference also works over a plain Gigabit Ethernet switch — useful when QSFP ports are occupied, cables are unavailable, or you simply want to test with what you have.

Key differences from the official setup:

| Parameter | Official (QSFP) | This guide (LAN) |
|---|---|---|
| Connection | QSFP direct cable | Ethernet via TP-Link switch |
| Network interface | `enp1s0f1np1` (ConnectX-7) | `enP7s7` (1 GbE) |
| NCCL transport | RDMA/RoCE (~200 Gbps) | TCP (~1 Gbps) |
| IB interface | `rocep1s0f1` | None (disabled) |
| Extra NCCL flags | Not needed | `NCCL_IB_DISABLE=1`, `NCCL_SOCKET_IFNAME=enP7s7` |
| Cluster autodiscovery | Works automatically | Does NOT work — `.env` must be created manually |

---

## What We Tried — The Full Journey

### Test 1 — 2-node, `-tp 2` ✅
**Nodes:** 102 (head) + 103 (worker)

The starting point. We adapted the official NVIDIA playbook for LAN by disabling IB, setting the correct interface, and creating `.env` manually (autodiscovery fails without IB interfaces). It worked. Single request: **9.9s / ~10 t/s**.

This gave us a working baseline and confirmed the LAN approach is viable.

---

### Test 2 — 4-node, `-tp 4` ❌
**Nodes:** 102 (head) + 103 + 100 + 101 (workers)

The natural next step. The cluster kept crashing with NCCL timeout errors:

```
socketProgress: Connection closed by remote peer 172.16.0.101:34250
NCCL error: remote process exited or there was a network error
```

Initial diagnosis pointed at the 1 Gbps network being too slow to synchronize 4 nodes. We tried increasing timeouts, reducing `--gpu-memory-utilization`, reducing `--max-model-len`. Nothing helped. Node 172.16.0.100 appeared to crash most often, raising suspicion about its health.

All of those were wrong diagnoses. The real cause was discovered later (see below).

---

### Test 3 — 2-node, `-tp 2`, different pair ✅
**Nodes:** 103 (head) + 100 (worker)

To isolate whether node 100 was faulty, we ran a fresh 2-node cluster using the two most frequently involved nodes from the failed 4-node test — with 103 promoted to head node.

This required cloning the repository fresh on 103 (it had only been a worker before) and fixing SSH key distribution manually. Both nodes came up healthy. Single request: **22.9s / ~4.4 t/s** (slower than Test 1 due to `--gpu-memory-utilization 0.40`). 4 parallel: **6.45s / ~62 t/s aggregate**.

Node 100 was fine. The problem was elsewhere.

---

### Root Cause Analysis — Why `-tp 4` Is Mathematically Impossible

After reviewing the model config and vLLM internals, we found the actual cause:

The model has `moe_intermediate_size = 768` and AWQ quantization with `group_size = 128`. Tensor parallelism splits MoE weights along `moe_intermediate_size`, and the split size must be divisible by `group_size`:

| TP | 768 / TP | Divisible by 128? |
|---|---|---|
| 2 | 384 | ✅ 384 / 128 = 3 |
| **4** | **192** | ❌ 192 / 128 = 1.5 |

**`-tp 4` cannot work with this model regardless of network speed or hardware.** This is a hard mathematical constraint of the AWQ quantization format.

The NCCL errors seen in Test 2 were a symptom, not the cause. One rank crashed with a Python exception during weight creation; the other ranks saw a closed socket and reported a network error. The actual exception was in the logs of the node that crashed first — and those logs were on the worker nodes, not visible on the head node terminal.

Additional constraints of this model:
- `num_attention_heads = 32` — TP must be a divisor of 32: valid values are 1, 2, 4, 8
- `num_key_value_heads = 4` — at TP=4 each node gets exactly 1 KV head, which is the hard limit; TP=8 is impossible
- TP=3 is impossible for any common model architecture

> *Root cause analysis assisted by LLM-based code review.*

---

### Test 4a — 3-node, `-tp 3` ❌
**Nodes:** 103 (head) + 100 + 102 (workers)

A quick attempt to try an intermediate step before going back to 4-node. Failed immediately before model loading:

```
Total number of attention heads (32) must be divisible by tensor parallel size (3)
```

TP=3 is impossible for this model. No path forward with 3 nodes.

---

### Test 4b — 4-node, `-tp 1 -pp 4` — First Attempt ❌
**Nodes:** 103 (head) + 100 + 101 + 102 (workers)

Pipeline parallelism distributes layers across nodes instead of splitting individual weight tensors. With 48 layers and 4 nodes, each node holds 12 layers. No divisibility constraint. Inter-node traffic is activations only — much lighter than TP all-reduce on every layer.

The cluster started successfully. All 4 nodes found each other over gigabit in **12 seconds**. NCCL initialized cleanly. But then:

```
pydantic ValidationError: 1 validation error for VllmConfig
  Value error, No model architectures are specified
```

The crash happened in `qwen3_vl_moe.py` when constructing the language model sub-config. vLLM calls `with_hf_config(config.text_config)` without passing an explicit `architectures` argument, relying on a fallback that looks up `text_config.model_type` in transformers' internal table. The model type `qwen3_vl_moe_text` was not present in transformers 5.14.1 (the version inside the Docker image), and `text_config.architectures` was `None` in the cached config file.

**This confirmed that the network was never the problem.** The 4-node NCCL rendezvous completed in 12 seconds over gigabit. Node 100 was never faulty.

> *Root cause analysis assisted by LLM-based code review.*

**Diagnosis:**

```bash
docker run --rm \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm-node python3 -c "
import vllm, transformers
from transformers import AutoConfig
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as M
print('vllm', vllm.__version__, '| transformers', transformers.__version__)
c = AutoConfig.from_pretrained('QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ')
t = c.text_config
print('text model_type:', t.model_type)
print('text architectures:', getattr(t, 'architectures', 'NOT SET'))
print('in CausalLM table:', t.model_type in M)
"
```

Output:
```
vllm 0.23.1rc1.dev1551+g61aca5d75.d20260727 | transformers 5.14.1
text model_type: qwen3_vl_moe_text
text architectures: None
in CausalLM table: False
```

**Fix:** patch `config.json` in the local model cache to add the missing `architectures` field:

```bash
python3 -c "
import json, glob
files = glob.glob(
    '/home/user/.cache/huggingface/hub/models--QuantTrio--Qwen3-VL-30B-A3B-Instruct-AWQ/snapshots/*/config.json'
)
for f in files:
    with open(f) as fp:
        cfg = json.load(fp)
    tc = cfg.get('text_config', {})
    if not tc.get('architectures'):
        tc['architectures'] = ['Qwen3VLMoeForCausalLM']
        cfg['text_config'] = tc
        with open(f, 'w') as fp:
            json.dump(cfg, fp, indent=2)
        print('Patched:', f)
    else:
        print('Already set:', f)
"
```

Apply on all nodes:

```bash
for h in 172.16.0.100 172.16.0.101 172.16.0.102; do
  echo "Patching $h..."
  ssh $h "python3 -c \"
import json, glob
files = glob.glob('/home/user/.cache/huggingface/hub/models--QuantTrio--Qwen3-VL-30B-A3B-Instruct-AWQ/snapshots/*/config.json')
for f in files:
    with open(f) as fp:
        cfg = json.load(fp)
    tc = cfg.get('text_config', {})
    if not tc.get('architectures'):
        tc['architectures'] = ['Qwen3VLMoeForCausalLM']
        cfg['text_config'] = tc
        with open(f, 'w') as fp:
            json.dump(cfg, fp, indent=2)
        print('Patched:', f)
    else:
        print('Already set:', f)
\""
done
```

---

### Test 4b — 4-node, `-tp 1 -pp 4` — Second Attempt ✅
**Nodes:** 103 (head) + 100 + 101 + 102 (workers)

After patching the config on all 4 nodes, the cluster started successfully.

- **Startup time:** ~182 minutes (model loading + torch.compile on 4 nodes)
- **First request:** 72s — cold start, CUDA graph warmup
- **After warmup:** ~1.4s / **~71 t/s** per single request
- **4 parallel requests:** ~2.0s / **~200 t/s aggregate**

The `system_fingerprint` in the response confirms pipeline parallelism is active:
```
vllm-0.23.1rc1.dev1551+g61aca5d75.d20260727-pp4-2a527c7a
```

---

## Why Pipeline Parallel Works Better Than Tensor Parallel on 1 GbE

With **tensor parallelism**, every transformer layer requires an all-reduce collective across all nodes — approximately `num_layers × 2 = 96` all-reduce operations per generated token, each passing through the gigabit switch. All nodes communicate simultaneously, and all traffic converges on the head node port.

With **pipeline parallelism**, each node holds a slice of layers and passes activations to the next node in sequence. The activation tensor at each pipeline stage is `hidden_size × batch_tokens × 2 bytes = 2048 × tokens × 2` bytes — orders of magnitude less traffic than TP all-reduce, and it flows linearly rather than converging on one port.

For a 1 Gbps switch shared by 4 nodes, PP is the correct parallelism strategy.

---

## Step-by-Step Guide

### Prerequisites

- 2–4 DGX Spark nodes connected to the same Gigabit Ethernet switch
- Driver 580.x on all nodes (590.x has a CUDAGraph deadlock bug on GB10)
- Same Docker image on all nodes
- Model downloaded to `~/.cache/huggingface` on all nodes

---

### Step 1: Verify Network Connectivity

```bash
ping -c 4 <other_node_ip>
ip addr show | grep 172.16
nvidia-smi --query-gpu=driver_version --format=csv,noheader
nvcc --version
```

Expected: zero packet loss, interface `enP7s7`, driver `580.159.03`, CUDA 13.0.

---

### Step 2: Setup Passwordless SSH

From the head node to each worker:

```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519   # skip if key exists — answer 'n'
ssh-copy-id user@<worker_ip>
ssh user@<worker_ip> "echo OK && hostname"
```

**Known Issue 1:** `ssh-copy-id` fails silently if `authorized_keys` does not exist on the worker. Fix manually on the worker:

```bash
mkdir -p ~/.ssh
echo "<your_public_key>" >> ~/.ssh/authorized_keys
chmod 700 ~/.ssh
chmod 600 ~/.ssh/authorized_keys
```

---

### Step 3: Add User to Docker Group

**Known Issue 2:** Permission denied on Docker socket.

```
permission denied while trying to connect to the Docker daemon socket
```

```bash
su - root
usermod -aG docker user
exit
```

`newgrp docker` does NOT work reliably — reconnect the SSH session after this step.

---

### Step 4: Clone Repository and Configure

> The repository only needs to be cloned on the head node. Workers need the Docker image and the model, not the scripts.

```bash
git clone https://github.com/eugr/spark-vllm-docker.git
cd spark-vllm-docker
```

Install `uv` (required for `hf-download.sh`):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

Create `.env` manually — autodiscovery fails without IB interfaces:

```bash
cat > .env << 'EOF'
CLUSTER_NODES=172.16.0.103,172.16.0.100,172.16.0.101,172.16.0.102
COPY_HOSTS=172.16.0.100,172.16.0.101,172.16.0.102
LOCAL_IP=172.16.0.103
ETH_IF=enP7s7
IB_IF=
EOF
```

---

### Step 5: Prepare Docker Image

```bash
./build-and-copy.sh                              # build on head node
./build-and-copy.sh --no-build -c --copy-parallel   # copy to workers
```

Image size: ~22 GB. Copy speed over 1 GbE: ~33 minutes.

Verify on all nodes:

```bash
docker images --format "table {{.Repository}}\t{{.Tag}}\t{{.ID}}\t{{.CreatedAt}}\t{{.Size}}" | grep vllm
for h in 172.16.0.100 172.16.0.101 172.16.0.102; do
  echo -n "$h: "; ssh $h "docker images --format '{{.ID}} {{.CreatedAt}}' vllm-node"
done
```

> Always use `--no-build` when distributing an existing image. Without it, `build-and-copy.sh` pulls the latest nightly tag which may introduce incompatibilities.

---

### Step 6: Download Model

```bash
export HF_TOKEN=hf_yourtoken
./hf-download.sh QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ
```

Copy to workers after download (~94 MB/s over LAN, ~30 min per node):

```bash
./hf-download.sh QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ \
  -c 172.16.0.100,172.16.0.101,172.16.0.102 --copy-parallel
```

**Known Issue 3:** Permission denied on HuggingFace cache.
Fix: `sudo chown -R user:user ~/.cache/huggingface`

**Known Issue 4:** ASCII encoding error during download (non-ASCII characters pasted with the token).
Fix: `export LANG=en_US.UTF-8` before setting `HF_TOKEN`.

---

### Step 7: Patch Model Config

**Known Issue 9:** `No model architectures are specified` when running with `-pp`.

The cached `config.json` has `text_config.architectures = null`. vLLM cannot find `qwen3_vl_moe_text` in transformers 5.14.1's internal table and crashes. Apply this patch on **all nodes** before launching:

```bash
python3 -c "
import json, glob
files = glob.glob(
    '/home/user/.cache/huggingface/hub/models--QuantTrio--Qwen3-VL-30B-A3B-Instruct-AWQ/snapshots/*/config.json'
)
for f in files:
    with open(f) as fp:
        cfg = json.load(fp)
    tc = cfg.get('text_config', {})
    if not tc.get('architectures'):
        tc['architectures'] = ['Qwen3VLMoeForCausalLM']
        cfg['text_config'] = tc
        with open(f, 'w') as fp:
            json.dump(cfg, fp, indent=2)
        print('Patched:', f)
    else:
        print('Already set:', f)
"
```

---

### Step 8: Stop Any Running Containers

**Known Issue 5:** Old containers with `--restart always` keep restarting.

```bash
docker ps
for h in 172.16.0.100 172.16.0.101 172.16.0.102; do
  ssh $h "docker update --restart=no \$(docker ps -q) 2>/dev/null; docker stop \$(docker ps -q) 2>/dev/null"
  ssh $h "docker ps"
done
```

---

### Step 9: Launch the Cluster

**Known Issue 6:** `Error: No active IB interfaces found` — always pass `--ib-if` explicitly even though it is just a placeholder for LAN setups.

#### 2-node (tensor parallel):

```bash
./launch-cluster.sh --no-ray \
  --nodes 172.16.0.103,172.16.0.100 \
  --eth-if enP7s7 --ib-if enP7s7 \
  -e NCCL_IB_DISABLE=1 -e NCCL_SOCKET_IFNAME=enP7s7 \
  exec vllm serve QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ \
  --port 8000 --host 0.0.0.0 \
  --gpu-memory-utilization 0.8 \
  -tp 2 --load-format fastsafetensors
```

#### 4-node (pipeline parallel — recommended for 1 GbE):

```bash
./launch-cluster.sh --no-ray \
  --nodes 172.16.0.103,172.16.0.100,172.16.0.101,172.16.0.102 \
  --eth-if enP7s7 --ib-if enP7s7 \
  -e NCCL_IB_DISABLE=1 -e NCCL_SOCKET_IFNAME=enP7s7 \
  exec vllm serve QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ \
  --port 8000 --host 0.0.0.0 \
  --gpu-memory-utilization 0.4 \
  --max-model-len 8192 \
  -tp 1 -pp 4 --load-format fastsafetensors
```

About `--no-ray`: default since July 2026 in this repo. Native PyTorch distributed is faster and uses less memory than Ray.

**Startup time (4-node):** ~182 minutes total (model loading + torch.compile + CUDA graph capture on all nodes).

**Normal messages that look scary but are not errors:**

```
"No available shared memory broadcast block found in 60 seconds."
→ Head node waiting for workers to finish compilation. Wait 10–15 min.

"SymmMemCommunicator: Device capability 12.1 not supported"
→ Expected on GB10.

"Layer X is not supported by AutoAWQMoEMarlin. Falling back to Moe WNA16 kernels."
→ Expected for AWQ MoE models.
```

---

### Step 10: Test the API

Wait for: `Uvicorn running on http://0.0.0.0:8000`

The first request after startup will be slow (~72s) due to CUDA graph warmup. Subsequent requests are fast.

```bash
# Single request
time curl -s http://172.16.0.103:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ",
    "messages": [{"role": "user", "content": "Explain quantum computing in 100 words"}],
    "max_tokens": 100,
    "stream": false
  }'

# 4 parallel requests
for i in 1 2 3 4; do
  time curl -s http://172.16.0.103:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
      "model": "QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ",
      "messages": [{"role": "user", "content": "Explain quantum computing in 100 words"}],
      "max_tokens": 100,
      "stream": false
    }' > /dev/null &
done
wait
```

---

## Performance Results

### 2-Node Cluster, `-tp 2` (Test 1: nodes 102+103)

| Test | Time | Tokens/sec |
|---|---|---|
| Single request (100 tokens) | 9.9s | ~10 t/s |
| 4 parallel requests | 25.7s total | ~16 t/s aggregate |

### 2-Node Cluster, `-tp 2`, `gpu_util=0.40` (Test 3: nodes 103+100)

| Test | Time | Tokens/sec |
|---|---|---|
| Single request (100 tokens) | 22.9s | ~4.4 t/s |
| 4 parallel requests | 6.45s each | ~62 t/s aggregate |

### 4-Node Cluster, `-tp 1 -pp 4` (Test 4b: nodes 103+100+101+102)

| Test | Time | Tokens/sec |
|---|---|---|
| First request (cold, CUDA warmup) | 72.7s | ~1.4 t/s |
| Single request (after warmup) | **1.4s** | **~71 t/s** |
| 4 parallel requests | **2.0s each** | **~200 t/s aggregate** |

### vs QSFP Reference

| Metric | QSFP | 2-node LAN | 4-node LAN (PP) |
|---|---|---|---|
| Single request | ~30–40 t/s | ~10 t/s | ~71 t/s |

> Note: the QSFP reference uses tensor parallelism. The 4-node LAN result uses pipeline parallelism — a different distribution strategy that trades latency characteristics differently.

---

## Known Issues

| # | Issue | Cause | Fix |
|---|---|---|---|
| 1 | `ssh-copy-id` fails silently | `authorized_keys` missing on worker | `mkdir -p ~/.ssh` + add key manually + `chmod 700 ~/.ssh && chmod 600 ~/.ssh/authorized_keys` |
| 2 | Permission denied on Docker socket | User not in docker group | `usermod -aG docker user` + reconnect SSH |
| 3 | Permission denied on HuggingFace cache | Cache owned by root | `chown -R user:user ~/.cache/huggingface` |
| 4 | ASCII encoding error during download | Non-ASCII chars pasted with token | `export LANG=en_US.UTF-8` before setting `HF_TOKEN` |
| 5 | Old containers keep restarting | `--restart always` policy | `docker update --restart=no` + `docker stop` |
| 6 | `No active IB interfaces found` | Script requires IB param | Always pass `--ib-if enP7s7` as placeholder |
| 7 | `-tp 4` crashes with NCCL errors | `moe_intermediate_size 768 / 4 = 192` not divisible by AWQ `group_size 128` | Use `-tp 1 -pp 4` instead |
| 8 | Repository missing on worker promoted to head | Repo only cloned on original head | `git clone` fresh on new head; recreate `.env` with new `LOCAL_IP` |
| 9 | `No model architectures are specified` with `-pp` | `text_config.architectures = null` in cached config; `qwen3_vl_moe_text` not in transformers 5.14.1 table | Patch `config.json` in HF cache on all nodes (see Step 7) |

---

## References

- [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) — scripts and Docker image used throughout
- [NVIDIA: Connect Two Sparks](https://build.nvidia.com/spark/connect-two-sparks/stacked-sparks) — official 2-node playbook
- [NVIDIA: Connect Three Sparks](https://build.nvidia.com/spark/connect-three-sparks) — official 3-node playbook
- [QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ](https://huggingface.co/QuantTrio/Qwen3-VL-30B-A3B-Instruct-AWQ) — model used
- [vLLM issue #41511](https://github.com/vllm-project/vllm/issues/41511) — compressed-tensors W4A16 MoE weight sharding under TP
- [Understanding Parallelisms in vLLM: Qwen3-30B-A3B case study](https://medium.com/@justinduy/understanding-parallelisms-in-vllm-case-study-with-qwen3-30b-a3b-thinking-2507-on-a10g-gpus-59821cb20c6e)

---

*Author: Ivan Artemev ([ivan-artemev-dev](https://github.com/ivan-artemev-dev))*  
*Date: July 29, 2026*
