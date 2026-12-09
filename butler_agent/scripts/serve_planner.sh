#!/usr/bin/env bash
# Planner model server on workstation: Qwen3-VL-8B (FP8) behind vLLM's OpenAI-compatible API, with tool calling.
#   butler_agent/scripts/serve_planner.sh            # http://127.0.0.1:8000/v1, model name qwen3-vl-8b
#   PLANNER_HOST=0.0.0.0 ... serve_planner.sh        # reachable from Jetson (planner running on robot)
# Env: conda env "agent" (vllm 0.35, Python 3.12). Half the 5090 (~16 GB), so policy serving and twin runs still fit.
# Qwen3 tool calls: hermes parser (Qwen's vLLM recipe).
set -euo pipefail
MODEL=${PLANNER_HF_MODEL:-Qwen/Qwen3-VL-8B-Instruct-FP8}
exec ~/anaconda3/envs/agent/bin/vllm serve "$MODEL" \
  --served-model-name "${PLANNER_MODEL:-qwen3-vl-8b}" \
  --host "${PLANNER_HOST:-127.0.0.1}" --port "${PLANNER_PORT:-8000}" \
  --max-model-len 16384 \
  --gpu-memory-utilization "${PLANNER_GPU_FRACTION:-0.5}" \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --limit-mm-per-prompt '{"image": 2, "video": 0}'
