import glob
import json
import os
import subprocess

import modal

MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
URL = "https://kartikcodes137--outbreak-vllm-vllm.us-east.modal.direct"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    .uv_pip_install("verifiers==0.5.1")
    .add_local_file("pyproject.toml", "/opt/outbreak/pyproject.toml", copy=True)
    .add_local_dir("src", "/opt/outbreak/src", copy=True)
    .run_commands("uv pip install --system --no-deps -e /opt/outbreak")
)
runs = modal.Volume.from_name("outbreak-runs", create_if_missing=True)
app = modal.App("outbreak-eval")


def summarise(run_dir: str) -> str:
    lines = ["game | level | status | reward | turns | replies | declined | malformed | invalid | rejected | inspections | in_tokens | out_tokens"]
    wins = 0
    games = 0
    for path in glob.glob(f"{run_dir}/**/traces.jsonl", recursive=True):
        for raw in open(path):
            episode = json.loads(raw)
            games += 1
            if not episode.get("traces"):
                lines.append(f"{games} | episode failed: {episode.get('errors')}")
                continue
            trace = episode["traces"][0]
            metrics = trace.get("metrics") or {}
            info = (trace.get("info") or {}).get("outbreak") or {}
            wins += int(metrics.get("won", 0))
            lines.append(
                " | ".join(
                    str(x)
                    for x in (
                        games, info.get("level"), info.get("status"), round(trace.get("reward") or 0.0, 3),
                        int(metrics.get("turns", 0)), int(metrics.get("replies", 0)),
                        int(metrics.get("declined_replies", 0)), int(metrics.get("malformed_replies", 0)),
                        int(metrics.get("invalid_calls", 0)), int(metrics.get("rejected_purchases", 0)),
                        int(metrics.get("inspections", 0)), trace.get("num_input_tokens"), trace.get("num_output_tokens"),
                    )
                )
            )
    lines.append(f"wins {wins}/{games}")
    return "\n".join(lines)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("oncall-vllm")],
    volumes={"/runs": runs},
    timeout=90 * 60,
    cpu=4,
    memory=4096,
)
def evaluate(tag: str, levels: str = "0", n_tasks: int = 6, concurrency: int = 3, mode: str = "tools", max_replies: int = 150) -> str:
    out = f"/runs/llm/{tag}"
    subprocess.run(
        [
            "sh", "-c",
            f'for i in $(seq 1 240); do [ "$(curl -s -o /dev/null -w %{{http_code}} '
            f'-H "Authorization: Bearer $VLLM_API_KEY" {URL}/v1/models)" = 200 ] && exit 0; sleep 10; done; exit 1',
        ],
        check=True,
    )
    command = [
        "vf-run", "outbreak-pathogen", "-m", MODEL, "-n", str(n_tasks), "-r", "1", "-c", str(concurrency),
        "--client.base-url", f"{URL}/v1", "--client.api-key-var", "VLLM_API_KEY",
        "--env.player.harness.id", "null", "--env.player.runtime.type", "subprocess",
        "--env.taskset.split", "eval", "--env.taskset.mode", mode,
        "--env.taskset.max-replies", str(max_replies),
        "--env.taskset.levels", *levels.split(","),
        "--sampling.max-tokens", "1024", "--sampling.temperature", "0.6",
        "-o", out,
    ]
    result = subprocess.run(command, cwd="/tmp", env=os.environ, capture_output=True, text=True)
    summary = summarise(out)
    runs.commit()
    tail = (result.stdout + result.stderr)[-1500:]
    return f"exit {result.returncode}\n{summary}\n--- vf-run output tail ---\n{tail}"


@app.local_entrypoint()
def main(tag: str = "test", levels: str = "0", n_tasks: int = 6, concurrency: int = 3, mode: str = "tools", max_replies: int = 150):
    print(evaluate.remote(tag, levels, n_tasks, concurrency, mode, max_replies))
