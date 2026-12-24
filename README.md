# Autonomous Inference Lab

Benchmark, profile and tune local LLM inference with llama.cpp. Give the runner a model, a target context length and limits on time and GPU memory. It chooses settings to test, changes one at a time and repeats promising comparisons. It never replaces your preset.

**Experimental.** The dashboard works without a GPU. Real benchmarks target Linux and a single NVIDIA GPU. Some WSL drivers hide active GPU processes, which stops the runner before timing. See [requirements and limitations](#before-running-a-model).

![Simulated six-thread candidate with synchronized GPU activity, CPU usage and power traces](docs/dashboard.png)

*Simulated data. The six-thread candidate generated 55 tokens/s, slower than both eight-thread controls at 60 and 61 tokens/s. The runner kept the original settings.*

## Start with your coding agent

Open this repository in a coding agent with local shell access. For example:

> Read AGENTS.md. Plan a search for faster local inference using my configured model. Preserve the context window and memory limits. Show me the model, workload, trial count and time budget before running anything. After approval, monitor the run and report what improved, what failed and what remains untested. Do not change my preset.

The agent supervises the job. The runner chooses and measures candidates. [Agent instructions](AGENTS.md#operating-the-lab-for-a-user) cover the JSON plan and status commands. No MCP server is needed. If you have no [model profile](examples/settings.toml) yet, try the demo first.

## Try the dashboard

From the repository root on Linux with Python 3.12:

```bash
python3 -B -m autonomous_inference_lab.lab --demo
```

Open [127.0.0.1:8766](http://127.0.0.1:8766/). Pin **Control**, select **Candidate**, then compare the settings and replay the timeline. Press Ctrl+C in the terminal to stop the demo. No dependencies, account, model or GPU are needed beyond Python and a browser. The demo does not read local settings or run history.

## What the runner does

1. **Measure a baseline.** It fills the requested context with synthetic records, checks retrieval and times six follow-up replies. It measures prompt processing, time to first token, generation speed and memory headroom separately.
2. **Test a change.** Depending on the model and measurements, it can adjust CPU expert placement, draft depth, value-cache precision, microbatch size or CPU threads.
3. **Check the result.** A candidate must beat both adjacent controls by more than 3% in decode speed, pass latency and memory checks, then repeat the win. A faster setting is provisional, not proof of equivalent answer quality.
4. **Inspect the evidence.** Replay saved experiments, compare two panels, or collect an optional CPU and GPU trace. The runner checks request and token totals and flags gaps in monitoring. Profiled results stay out of speed rankings.

For repeat searches, `--history` can prioritize promising settings from comparable local runs. It still measures every comparison from scratch. [How evidence and history work](docs/guide.md#experiment-integrity).

## Before running a model

- Use a compatible local `llama-server` build, a trusted GGUF model with a chat template, Linux process counters and exactly one GPU visible to `nvidia-smi`. The runner needs numeric memory, utilization, SM clock and power-limit readings. Not every llama.cpp build or cache combination works.
- The GPU monitor must report the server's process ID. If the driver returns an empty list during inference, the runner stops rather than assuming exclusive access. This has been observed on WSL. The demo and saved-run viewer do not require process visibility.
- Choose limits for your hardware. The watchdog samples usage; it cannot reserve memory or guarantee stability. Keep run folders private. They may contain model paths, generated replies and profiler data.

Start with [the example configuration](examples/settings.toml) and the [dry-run instructions](docs/guide.md#local-configuration). Only `--execute` starts a benchmark. To explore the options:

```bash
python3 -B -m autonomous_inference_lab.run --help
```

## Documentation

- [Setup and operation](docs/guide.md#local-configuration) · [Read-only dashboard](docs/guide.md#dashboard)
- [Interpreting results](docs/guide.md#interpreting-results) · [Monitoring overhead](docs/guide.md#measure-monitoring-overhead)
- [Controlled offload sweep](docs/guide.md#controlled-offload-sweep) · [Deep profiling](docs/guide.md#deep-profiling)
- [Offline tests and development checks](docs/guide.md#development-checks) · [External software](docs/guide.md#external-software)

## License

[MIT](LICENSE). Model weights and external tools are not included.
