import subprocess

import modal

MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
PORT = 8000
MINUTES = 60

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("outbreak-vllm")


@app.server(
    image=image,
    gpu="A100-80GB",
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("oncall-vllm")],
    port=PORT,
    startup_timeout=40 * MINUTES,
    scaledown_window=3 * MINUTES,
    target_concurrency=8,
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
                "--max-model-len", "65536",
                "--enable-prefix-caching",
            ]
        )

    @modal.exit()
    def stop(self):
        self.proc.terminate()
