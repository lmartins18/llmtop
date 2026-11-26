# llmtop

A btop-style terminal monitor for a machine that runs a local LLM. It shows the model's generation speed, slots and settings next to the machine's CPU, memory, GPU, temperatures and fans.

The model panel has two charts. The top one shows tokens per second over time, so you can see when the model is busy. The bottom one has a bar for each request at the speed it generated, counted from its first token, so the prompt and the idle time between requests are left out. The request in progress is the last bar and shows its speed live. That keeps the speed readable when an agent spends most of its time on tool calls.

llmtop runs on your own computer. It reads the watched machine's hardware over your `ssh`, and the model numbers from the inference server's HTTP API. Nothing gets installed on the watched machine, and nothing is left running there when you quit.

## Build

You need a stable Rust toolchain.

```sh
cargo build --release
cp target/release/llmtop ~/.local/bin/
```

The binary is under 1 MB and needs no other libraries.

## Use

```sh
llmtop gpu-box --llama http://gpu-box:8080
```

`gpu-box` is anything `ssh` accepts, such as an alias from `~/.ssh/config` or `user@host`. Your keys, agent and ssh settings all apply. If ssh needs a password or a host-key confirmation, it asks before the screen opens. On Linux you can leave the host out to watch the machine llmtop runs on.

| Option | Meaning |
| --- | --- |
| `--llama URL` | The inference server. Defaults to port 8080 on the watched machine. Plain HTTP only for now. |
| `--api-key KEY` | Sent as a Bearer token. `LLMTOP_API_KEY` works too and keeps the key out of your shell history. |
| `--proc PATTERN` | Regex for the server's process, whose launch flags show under settings. Defaults to `llama-server\|ollama\|vllm\|sglang\|koboldcpp`. |
| `--interval SECS` | Seconds between readings, 0.2 to 60. Defaults to 1. |

Keys: `s` switches the model panel between the graph and the settings, `q` quits.

## What it reads

On the watched machine, one shell loop reads these files every interval. It only needs `sh`, `grep`, `cat` and `tr`.

- CPU, memory, load and uptime from `/proc`.
- Temperatures, fans and power from `/sys/class/hwmon`. On Dell desktops the fans only show up after `modprobe dell-smm-hwmon`.
- AMD GPUs from amdgpu's files in `/sys/class/drm`: busy %, VRAM, clocks, plus temperature, fan and power from the card's hwmon.
- NVIDIA GPUs from `nvidia-smi`, when it's installed.
- The inference server's command line, for the launch flags under settings. On a Proxmox host this also finds servers running inside LXC containers.

From the inference server, llama.cpp's endpoints:

- `/slots` for live generation speed and which slots are busy.
- `/metrics` for each finished request's prompt and generation speed, token totals, queued requests and KV cache use. llama-server only serves it when started with `--metrics`.
- `/props` and `/health` for the model name, context size and default sampling settings.

Servers that offer only some of these still show what they can.
