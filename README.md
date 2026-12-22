# llmtop

A btop-style terminal monitor for a machine that runs a local LLM. It shows the model's generation speed, slots and settings next to the machine's CPU, memory, GPU, temperatures and fans.

![llmtop watching a box with an AMD card](docs/screenshot.svg)

llmtop runs on your own computer. It reads the watched machine's hardware over your `ssh`, and the model numbers from the inference server's HTTP API. Nothing gets installed on the watched machine, and nothing is left running there when you quit.

> **A note from the author.** I don't know Rust. This program was 100% vibe coded: I described what I wanted and an AI wrote it. I will need to take time to understand what is going on in here, and at first glance it looks OK. Until I have read it properly, treat it as a tool that works for me rather than code I can vouch for. The "Where to look" section below is the map I'm using to read it myself.

## What you see

The model panel has two charts. The top one shows tokens per second over time, so you can see when the model is busy. The bottom one has a bar for each request at the speed it generated, counted from its first token, so the prompt and the idle time between requests are left out. The request in progress is the last bar and shows its speed live. That keeps the speed readable when an agent spends most of its time on tool calls.

On the right of the model panel: what the model is doing now (reading the prompt, generating, idle), the slots, the context size, the last reply and prompt with their speeds, the averages, request counts and the KV cache fill.

Below it: CPU with a graph, per-core meters, load and package temperature; each GPU with busy %, VRAM, temperature, fan, power and clocks; memory and swap; and every sensor the kernel exposes.

## Build

Builds for macOS and Linux are on the [releases page](https://github.com/lmartins18/llmtop/releases). To build it yourself you need a stable Rust toolchain.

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

## Servers it understands

**llama.cpp** (`llama-server`) is the reference. Start it with `--metrics` or the per-request chart stays empty; the live speed works either way.

**Strata** works too. Its `/slots` has no token count and its `/metrics` answers JSON, so llmtop reads the JSON: the running request's token count feeds the live speed, and the totals feed the per-request chart. Pass the server's API key with `LLMTOP_API_KEY` and point `--proc` at `strata`.

Any other server that speaks llama.cpp's endpoints should show what it can. Servers with vLLM-style metric names are not mapped yet.

## What it reads

On the watched machine, one shell loop reads these files every interval. It only needs `sh`, `grep`, `cat` and `tr`.

- CPU, memory, load and uptime from `/proc`.
- Temperatures, fans and power from `/sys/class/hwmon`. On Dell desktops the fans only show up after `modprobe dell-smm-hwmon`.
- AMD GPUs from amdgpu's files in `/sys/class/drm`: busy %, VRAM, clocks, plus temperature, fan and power from the card's hwmon.
- NVIDIA GPUs from `nvidia-smi`, when it's installed.
- The inference server's command line, for the launch flags under settings. On a Proxmox host this also finds servers running inside LXC containers.

From the inference server:

- `/slots` for live generation speed and which slots are busy.
- `/metrics` for each finished request's prompt and generation speed, token totals, queued requests and KV cache use.
- `/props` and `/health` for the model name, context size and default sampling settings.

Servers that offer only some of these still show what they can.

A thing to know about VRAM: an inference server reserves its weights and the whole KV cache at load, so the VRAM figure sits flat while the model generates. The busy % and power are the numbers that move.

## Where to look

Six files, about 2,300 lines. In the order data flows:

| File | What it does |
| --- | --- |
| `src/main.rs` | Parses the command line, opens the terminal, and runs the loop: wait for a reading or a key, update, redraw. |
| `src/collect.rs` | The hardware side. Builds the small `sh` script, runs it through `ssh`, and parses each `@section` it prints into a `Sample`. The script itself is a string near the top, so you can read what runs on the box. |
| `src/http.rs` | A hand-written HTTP GET, enough for a server on the local network. No TLS, no crate. |
| `src/model.rs` | The model side. Polls the server's endpoints on a thread and turns the answers into a `Snapshot`. The Strata JSON mapping lives here. |
| `src/app.rs` | The state behind the screen: the latest readings, the histories for the graphs, and the rates worked out between readings, such as tokens per second per request. |
| `src/ui.rs` | Drawing with ratatui: boxes, braille graphs, meters and the colour palette. The sample screen used for the screenshot is in its tests. |

Each file starts with a comment that says what it is for, and most functions have one too.

## Tests

```sh
cargo test                                   # unit tests, no network, no ssh
cargo test preview -- --ignored --nocapture  # prints the sample screen as text
cargo test screenshot -- --ignored           # writes docs/screenshot.svg from the sample data
```

The screenshot above is drawn from the sample data in the tests, so the machine and model on it are made up.

## Still to do

- Build the release binaries in CI. For now I build them by hand.
- HTTPS for servers behind a tunnel.
- vLLM and Ollama metric names.

## Licence

MIT, see [LICENSE](LICENSE).
