import os
import subprocess

import modal

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
PORT = 8000
MINUTES = 60

image = (
    modal.Image.from_registry("vllm/vllm-openai:qwen4", add_python="3.12")
    .entrypoint([])
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_USE_RUST_FRONTEND": "1",
            "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
        }
    )
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("outbreak-vllm")


@app.server(
    image=image,
    gpu="H100",
    memory=65536,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name(os.environ.get("OUTBREAK_VLLM_SECRET", "outbreak-vllm"))],
    port=PORT,
    startup_timeout=60 * MINUTES,
    scaledown_window=3 * MINUTES,
    target_concurrency=32,
    unauthenticated=True,
)
class VLLM:
    @modal.enter()
    def start(self):
        self.proc = subprocess.Popen(
            [
                "vllm", "serve", MODEL,
                "--served-model-name", MODEL,
                "--host", "0.0.0.0", "--port", str(PORT),
                "--trust-remote-code",
                "--language-model-only",
                "--enable-prefix-caching",
                "--tensor-parallel-size", "1",
                "--max-model-len", "auto",
                "--disable-flashinfer-autotune",
                "--kv-cache-dtype", "nvfp4",
                "--attention-config.indexer_kv_dtype", "fp8",
                "--reasoning-parser", "qwen4",
                "--speculative-config",
                '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
            ]
        )

    @modal.exit()
    def stop(self):
        self.proc.terminate()
