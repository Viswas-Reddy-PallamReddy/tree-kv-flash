"""Paths and settings shared by every script. Defaults are for the DGX Spark; environment variables override them
(the Kaggle notebook sets QWQ_MODEL_PATH=Qwen/QwQ-32B-AWQ, QWQ_DTYPE=float16, QWQ_TP=2, QWQ_MAX_LEN=16384)."""
import os
from pathlib import Path

# Machine-specific paths (DGX Spark, see ../environment_setup.md)
MODEL_PATH = os.environ.get("QWQ_MODEL_PATH", "/home/viswas/Desktop/Viswas/models/QwQ-32B")
DTYPE = os.environ.get("QWQ_DTYPE", "bfloat16")          # T4/P100 GPUs have no bfloat16: use float16 there
TENSOR_PARALLEL = int(os.environ.get("QWQ_TP", "1"))
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"        # downloaded datasets and generated traces
OUT_DIR = ROOT / "outputs"      # method outputs, causal labels, evaluation reports
REASONINGFLOW_DIR = DATA_DIR / "reasoningflow"   # git clone of github.com/jinulee-v/reasoningflow

# Generation settings (QwQ-32B model card recommendations)
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=40)
MAX_TOKENS_MATH = 32768
MAX_TOKENS_COUNTDOWN = 8192
TOP_LOGPROBS = 20               # kept per generated token, used for approximate entropy (method M6)
SEED = 1234

# vLLM engine limits on 119 GiB unified memory with 65.5 GB of BF16 weights
VLLM_MAX_MODEL_LEN = int(os.environ.get("QWQ_MAX_LEN", "40960"))
VLLM_GPU_MEM_UTIL = float(os.environ.get("QWQ_GPU_MEM", "0.85"))
VLLM_KW = dict(model=MODEL_PATH, dtype=DTYPE, tensor_parallel_size=TENSOR_PARALLEL,
               max_model_len=VLLM_MAX_MODEL_LEN, gpu_memory_utilization=VLLM_GPU_MEM_UTIL)

# Hidden-state method (M5): Topology of Reasoning found ~90% depth best; QwQ-32B has 64 layers
M5_LAYER = 58
M5_KMEANS_K = 200

# Causal retraction-target test (V4): how many earlier attempts to test per verdict
V4_MAX_CANDIDATES = 6

# Branch-point stability test (V5), following arXiv 2604.02113
V5_SAMPLES = 10
V5_NEW_TOKENS = 128

for d in (DATA_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)
