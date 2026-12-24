# Autonomous Inference Lab guide

Run commands from the repository root. Start with the [GPU-free demo](../README.md#try-the-dashboard) or [configure a local model](#local-configuration). Read the [hardware requirements](../README.md#before-running-a-model) before using `--execute`. Seeing the server in the process list is necessary but does not prove that the driver reports every competing process.

## External software

The demo uses Python's standard library. Real runs use a separately installed llama.cpp server and NVIDIA driver utilities. Nsight Systems and Linux perf are optional for deep profiling. Plotting uses Pillow and Open Sans. These tools, fonts, model weights and their licenses are not bundled in the source tree. Check the terms for the software and weights you use.

## Development checks

`make test` needs only Python 3.12 on Linux. It includes a real loopback server process, authenticated streaming requests, a control–candidate–control comparison, shutdown, saved reports and dashboard replay data. A second scenario interrupts a reply. The tests simulate hardware and use temporary directories. They do not measure real performance or establish compatibility with a specific llama.cpp build.

For the full development checks, install the tools once:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m playwright install chromium
make verify
make test-ui
```

`make verify` runs the offline suite, generated comparison and memory cases, Ruff formatting and lint checks, mypy and Git whitespace checks. Run `.venv/bin/python -m ruff format .` to apply the 100-column formatting policy. Mypy checks all production modules, including untyped function bodies. Configuration and comparison rules also use strict mode. Architecture checks restrict imports in `decisions.py` and ensure loading the dashboard does not load the execution stack. `make test-ui` checks candidate selection and replay in Chromium. CI runs both commands after installing dependencies.

## Dashboard

Run `python3 -B -m autonomous_inference_lab.lab` and open http://127.0.0.1:8765/. The server only listens on loopback. It reads `auto-YYYYMMDD-HHMMSS` runs under `~/.local/share/autonomous-inference-lab/runs/` by default, not prompts or answers. It has no controls for the optimizer.

The sidebar lists all runs newest first, with their experiments already expanded. Select any experiment to load its run and view its timeline. On narrow screens, open **Runs & experiments**. Experiments show their local start date and time. For older logs, `≈` marks an estimate of the first GPU sample from the log’s last write time and sample span. Copying or editing those logs can change the estimate.

The page waits two seconds after each refresh before polling again. It queues the latest selection if a request is still in flight. Pin a panel, then select another panel or run to compare them. The dashboard hides relative changes for mismatched models, windows, input lengths or GPUs, and for incomplete, invalid or diagnostic data. Matching labels alone do not prove equal workloads. Select a past run or an experiment to inspect a point on the timeline. Replay moves the cursor at 4× speed over recorded samples. Phase bands show the actual boundaries when available. Older runs have only GPU samples. A stale heartbeat is not evidence that the benchmark is still running. Stopping the web app does not stop inference.

## Observability

The monitor shows the current phase, progress, server CPU cores, GPU activity and memory activity, clocks, power, temperature, free VRAM, PCIe traffic and power/thermal flags. The live hypothesis uses up to ten samples of the current phase. The completed panel summary uses all samples for that phase. Run `python3 -B -m autonomous_inference_lab.report "$out"` for the whole trace summary, not just the last panel.

- `phases.jsonl` marks server load, input preparation, warmup, uncached prompt, retrieval reply, each follow-up prompt and each decode interval. First streamed content is the boundary, not a kernel timestamp. CPU cores are process CPU seconds divided by wall seconds over those intervals. CPU time can include spinning. The live CPU figure is an interval estimate.
- `gpu.jsonl` uses the same monotonic clock. GPU values are device-wide samples, not process counters. Samples that cross software phases are excluded from phase medians. Short phases may have no readings. GPU busy is time with at least one active kernel, not fraction of theoretical throughput. Memory busy is activity, not percentage of peak bandwidth. NVML PCIe readings are sampled rates, not total traffic. Missing counters appear as dashes. Power and heat flags count samples, not seconds. `panel.jsonl` includes the server's own prompt and decode timings where available.
- The search tests a CPU thread change first if decode is below 75% GPU activity with CPU experts and at least one CPU core of server time. Low memory headroom or frequent memory activity prioritizes a smaller value cache. A sampled decode clock limit pauses further proposals. These are diagnostic hypotheses, not proof of what hardware is stalled. The comparison still needs both controls and repeat testing. Check any clock flags and collect a kernel timeline before claiming a particular synchronization, transfer or bandwidth bottleneck.

## Measurement levels

1. **Every active panel.** No idle poller. The existing GPU watchdog also samples memory clock and Linux guest CPU counters, server thread activity, resident memory, available guest RAM, major/minor faults and process I/O. The first interval has no rate. I/O is what the kernel charged to this process, not device throughput. Reused or vanished worker IDs do not contribute across lifetimes. CPU frequencies and package temperature may be unavailable under WSL. Host probe duration covers only the additional Linux reads, not the existing GPU probes or total slowdown.
2. **Targeted diagnostics.** Add `--diagnose` to request a separate repeat only when the final control shows mixed CPU/GPU activity without a sampled decode clock limit. The `diagnostic` panel collects `/proc/PID/task/TID/schedstat` deltas across surviving threads. Aggregate run-queue wait is in thread-ms per second, not elapsed time lost. The third counter (`switches_s` in the samples) counts scheduled timeslices. Missing data stays unknown. This panel is labelled `profiled`, never used to rank settings. VRAM headroom remains an independent constraint; diagnostic runs keep the same guard.
3. **Quality screen.** A provisional change at or above 95% window use earns an isolated screen. `--quality` also requests this on an unchanged control. The `quality` panel uses a fresh process, retrieval at half and near-full context, exact instructions, arithmetic, a Python trace question and a simulated tool round-trip. No generated code is executed. Failures are recorded separately from measurement errors. The test only checks short questions after retrieval, not reasoning under a full context. Every result remains `qualified=false` pending broader tests, including actual coding tasks and a soak. Use `--trials 0 --lengths 130000 --diagnose --quality` to inspect a single 128K control without searching.

`requests.jsonl` omits text. The web app uses it for current metrics, never `panel.jsonl` or the private synthetic `answers.jsonl`. Chunk gaps are wall intervals between nonempty text events, not kernel time per token. Percentiles use nearest rank over the six follow-ups. Draft acceptance and prefix reuse are pooled by token counts. GPU energy integrates sampled board watts over decode intervals only, excluding first-token latency. Divide by the tokens after the first in each reply. Less than 95% time coverage suppresses the estimate. It includes other GPU activity and excludes CPU and system power. Old runs without these counters show missing data.

The terminal monitor and web timeline read the same files. In the web app, select **RAM & disk**, **PCIe & VRAM** or **Faults & waits** to inspect aligned traces, and expand **CPU activity at cursor** for virtual cores and panel-local thread numbers. Clock, power and thermal flags are sampled, not definitive evidence of a bottleneck.

## Measure monitoring overhead

Add `--overhead --trials 0 --lengths 130000` to a 128K profile for three fresh servers: baseline, monitored, baseline. Choose a length that fits the profile. Keep the desktop workload and dashboard activity constant. The same lock, GPU watchdog, process CPU sampling, streaming client, phase markers, retrieval checks and recording run throughout. Only monitored panels add detailed host counters and NVML PCIe sampling. Add `--monitored-first` to reverse the order. The runner rejects comparisons if replies, token counts, draft counts or cache reuse differ. This measures their incremental cost, not the cost of the entire harness. Dashboard and deep profiling are separate experiments. No settings are ranked or installed.

The report compares monitored and baseline decode rates, averaging the two outer panel medians. Outer-panel spread is their absolute difference divided by that mean. A single bracket is a pilot, not evidence that overhead stays below 1%. Check for drift, unequal outputs and clock limits before interpreting it.

`runner.json` covers prompt preparation, warmup, retrieval and the six replies, excluding server startup and shutdown. It records Python process CPU time, CPU time of child processes reaped in the interval (normally GPU probes), elapsed seconds, the runner’s lifetime peak RSS in KiB and Linux write bytes charged to the runner. These exclude the running inference server and dashboard. Writes are not physical disk traffic. Child attribution is not reliable for profiler runs.

The watchdog targets one sample start every 500 ms, including probe time. If a probe overruns, the next cycle starts immediately without replaying missed polls. To measure query cost separately, run `python3 -B -m autonomous_inference_lab.probe_cost --execute --repetitions 30` outside an experiment. The result is CPU time and wall latency per command, not model slowdown.

For six independent blocks, run `python3 -B -m autonomous_inference_lab.overhead_report BATCH_LEDGER`. This is a separate JSONL file with one row per block, for example `{"folder":"run-1","order":"BMB","rates":[54.2,53.8,54.1]}`. Use unrounded client medians in execution order, three BMB and three MBM blocks (B = baseline, M = monitored). Positive slowdown means slower monitored decode. The two one-sided limits are not a two-sided 95% interval. The report does not verify that separate blocks used the same workload or qualify a result.

## Experiment integrity

Each completed timing panel must contain one uncached retrieval and six cached follow-ups of 256 tokens each. The audit excludes warmup. It checks prompt and cache balances, timings, draft counts and the ordered phase boundaries. Invalid evidence stops the panel before comparison. The report lists total input, processed and cached tokens. Of the 1,536 follow-up tokens, 1,530 count toward decode after excluding the first token of each reply.

`sampled_replies` counts replies with at least one aligned decode sample, not the percentage of elapsed time covered. A short reply can fall between polls. A missed short reply produces a warning. A gap longer than 1.5 seconds within any decode, including either edge, invalidates the panel. This matches the maximum sampling gap used for energy estimates. Absent GPU activity data still fails the watchdog checks. A valid timing panel is not proof of answer quality.

The local `config.json` includes a workload version and a comparison key derived from the runtime, kernel, CPU architecture and logical count, GPU and driver report, power limit, engine version, effective library search directories (including inherited `LD_LIBRARY_PATH` when not overridden) and input file stamps. Split GGUF files are checked by shard. File stamps use paths, sizes and modification times, not content hashes. Touching a file can prevent a match; preserving those attributes can hide changed bytes. The key does not identify a physical machine or verify the loaded libraries. Keep the whole configuration private.

Add `--history` to both the plan and execution of a new search with a positive trial count. The runner examines the 20 newest sibling `auto-YYYYMMDD-HHMMSS` directories. It checks the comparison key, workload version, initial settings, input lengths, memory limits, window and embedding mode. It ignores incompatible, incomplete, resumed, profiled and failed searches, offload sweeps and overhead comparisons. A smoke failure disqualifies the run from history.

The runner rechecks recorded decisions. For the same starting settings, a repeat-confirmed win gets priority. Two rejections without a win move an option later. Ties keep the existing order. History can only reorder eligible choices, not add one, skip safety checks or replace fresh measurements. The private configuration records the signals used. Without `--history` the runner does not scan past runs.

## Interpreting results

- Search skips GPU placement, larger microbatches and increased drafting depth when either configured memory guard has less than 128 MiB of headroom. This screens for variation, not the actual cost of a new allocation. The watchdog stays active.
- The arithmetic check still requires the exact answer. Reports distinguish recognized formatting or extra-text errors from incorrect numbers, truncation and ambiguous replies. The report does not include the answer text.
- New deep traces compare the share of CPU dot-product samples inside late device-to-host then host-to-device gaps with the share elsewhere. The report requires a majority of long-gap time and at least ten samples per group for this descriptive comparison. It does not infer a cause or estimate recoverable time.

## Controlled offload sweep

For a model with CPU experts, supply `--offload-mib` with the measured size of one layer in MiB, one input length and a positive trial count. Check the actual expert tensor sizes first. This is a fresh single-length mode, separate from `--deep` and resume. The trial count bounds the number of one-layer steps, not control or confirmation runs.

1. Measure the original Q8 K/V configuration. Only attempt to move one layer at a time when the preceding control has at least 1,200 MiB free and the measured layer cost plus 128 MiB of variation fits under both memory guards.
2. If the original is too tight, measure a separate control with Q8 keys and Q4 values, still at the original CPU layer count. This is a potentially lossy trade, not a result eligible for automatic installation.
3. Test the next layer against controls using **identical cache settings**. Require a repeated win and enough room before descending again. Stop on a failed check or insufficient headroom. Remeasure the original configuration after a cache change. A local win must also beat the original setup in repeated bracketed comparisons before going to the quality screen. A stopped sweep does not find the absolute minimum CPU layer count.

For an independent follow-up use `--value-cache q4_0 --cpu 11 --lengths 130000 --trials 0 --quality` without `--offload-mib`. Add `--deep` to investigate transfers. Confirm the selected GPU backend supports the cache pair. A missing Q8/Q4 vector kernel can trigger conversion to FP16 on that path. Do not extrapolate timings to a different build.

## Deep profiling

For a 128K profile, try `--deep --lengths 130000 --trials 1 --minutes 17`. As usual, only `--execute` starts work. This is opt-in. It requires `nsys`, process-tree CPU profiling, `perf`, a compatible NVIDIA driver and the Linux PID file descriptor API. The same process visibility checks apply on WSL. It does not require system-wide access. Do not start another profiler at the same time.

1. A separate guarded process under Nsight runs the same panel. Only follow-up 3 is traced. Process-scoped perf counts cover that request including its prompt and a short attachment interval. The SQLite analysis uses only the first-content-to-completion interval. No profiled rates enter speed comparisons.
2. The analyzer verifies the monotonic session mapping, process and device. It merges kernel, copy and memset intervals across streams before counting gaps. Boundary gaps are separate. A missing CPU timeline, unsupported clocks, detected lost records or unexpected profiler errors invalidate the trace. Known CUDA graph-ID errors are counted and shown: do not infer graph topology. The event intervals are only what the profiler recorded.
3. In the dashboard select **View trace**. Hover over 120 matched time bins. The top strip shows the fraction of time covered by this process's GPU activities, not device utilization. The bottom shows average scheduled server threads, including spin waits. Select one of the twelve largest gaps to locate its start. The pairs are adjacent operations across streams, not proof of a dependency. A late submission means the next recorded runtime API started after the previous GPU operation finished. CPU samples inside the late device-to-host then host-to-device gaps longer than 100 µs are counted separately from the rest of decode. They are samples, not elapsed time.
4. If that pattern accounts for over half the time in long gaps and CPU experts are enabled, the runner first tests moving one layer to the GPU if the clean control left at least 1,200 MiB free. Otherwise it tests adding two CPU threads if available. Ordinary controls, guardrails and quality rules still apply. The trace only guides the first proposal. If that proposal loses, do not treat the profile as proof it should have won.

Files `inference.nsys-rep`, `inference.sqlite`, `cpu-gaps.json` and `perf.txt` stay under the private local trace run directory. These can contain machine paths and other environment data. Never publish raw trace files. `--diagnose` remains a separate lightweight scheduler probe without Nsight.

## Local configuration

Copy [the example settings](../examples/settings.toml) to `~/.config/autonomous-inference-lab/settings.toml` if no file exists there. Replace the sample paths, model assumptions and memory limits. Use only trusted absolute paths or `~/` paths. The settings file can select executables and shared libraries. `XDG_CONFIG_HOME` and `XDG_DATA_HOME` override the default base directories. Set `runs` to use an existing history.

The server must support the [launch flags](../autonomous_inference_lab/server.py) and the native llama.cpp tokenization, template and streaming completion endpoints, including per-request timings. Earlier measurements used llama.cpp revision `0a06981`. This is a reference, not a guarantee of compatibility with the current process guard.

Choose a fresh `auto-YYYYMMDD-HHMMSS` folder under your configured run root. The following example uses the default root. Run these commands in the same shell:

```bash
out="${XDG_DATA_HOME:-$HOME/.local/share}/autonomous-inference-lab/runs/auto-$(date +%Y%m%d-%H%M%S)"
python3 -B -m autonomous_inference_lab.run --profile example --trials 0 --out "$out"
```

This prints a plan. Review the model, window and memory limits before starting the baseline:

```bash
python3 -B -m autonomous_inference_lab.run --profile example --trials 0 --out "$out" --execute
```

To allow tuning, choose a new output directory and use a positive trial count in both commands. Only `--execute` starts work. Alternatively supply `--server`, `--model`, `--theory` and `--vram-limit-mib` without a profile. The cap covers total device use and cannot exceed the configured limit. The default free reserve is 1,024 MiB. Use a compatible MTP head for `--draft` and enable `--engram` only for models that need that override. If you omit `--out`, each invocation generates its own path. Use the actual execution directory for reports and stop requests.

`--lengths 65536 130000` requests a shorter curve, not a smaller window. The final length is the optimization target. `--trials 0` measures the curve only. All runs use one slot and the same six questions on a synthetic log with three retrieval codes. Prompts are tokenized locally. Each panel starts a new server, warms it, then measures uncached retrieval followed by six cached 256-token replies. `panel.jsonl` contains synthetic answers; the per-panel checker uses server timings. Search decisions use the median client streaming rate, `(output tokens − 1) / seconds after first content`. Small differences between these rates are normal.

## Agent interface

Use the same explicit output directory for planning, execution and status. From the repository root, with the example profile configured:

```bash
python3 -B -m autonomous_inference_lab.run --profile example --out "$out" --trials 0 --json
```

This returns a version 1 `plan` object. Check the input lengths, memory limits, model and server filenames, optional modes, and `input_issues`. An empty list means the local file checks passed, not that the hardware is ready or the build is compatible. The plan does not lock files or authorize execution. Confirm the workload with the user and keep settings unchanged. Replace `--json` with `--execute` only after approval. The two flags cannot be combined.

```bash
python3 -B -m autonomous_inference_lab.progress "$out" --once --json
```

A version 1 `status` object reports `starting`, `running`, `stale`, `invalid` or `finished`. Exit code 0 means the query succeeded. Exit code 2 means invalid arguments or unreadable status. Wait for the run configuration to appear before the first query. Check the runner's exit code separately. `stale` means no recent heartbeat, not confirmed termination. `stop_requested` only records a request. Never automatically retry a failed or stale run. Invalid panels provide a `failure` code and fixed `advice` instead of raw exception text. If shutdown takes more than five seconds, the monitor reports `phase: shutdown` while waiting. The measurement budget does not force termination: graceful shutdown can take up to 120 additional seconds, and profiler cleanup can add time.

`measurements` excludes diagnostic timings. `incumbent` is provisional and `smoke_passed` can be null. A completed search is never a quality qualification. Inspect the local summary for comparison reasons. The interface omits full paths, private notes and raw replies, but filenames and performance measurements may still be sensitive.

## Operation

Run `python3 -B -m autonomous_inference_lab.progress` in another terminal. It follows the newest run selected at startup. Pass a run directory explicitly for another model. The display refreshes every two seconds and exits on completion, failure or a stale heartbeat (20 seconds without updates). Closing the monitor does not stop the optimizer. This display is read-only.

- `python3 -B -m autonomous_inference_lab.report "$out"` reports progress from complete ledger records. `summary.md` is written on normal exit or a handled panel error. No raw text is included in the summary.
- `python3 -B -m autonomous_inference_lab.plot "$out" 'Model and GPU name' "$out/curve.png"` creates a chart if all curve panels in that directory share the same control. Requires Pillow and Open Sans. Use measured model and hardware names. It does not combine partial curves across restarts.
- `touch "$out/STOP"` requests graceful cancellation. The watchdog samples GPU memory, power limit and competing compute processes about twice a second. Limits are sampled, not hard reservations. It sends SIGINT only to the server it started. If graceful shutdown times out, inspect the process before retrying. Do not force-kill it during a batch.
- To resume after an interruption, investigate the cause and use the same arguments with `--resume-from OLD_DIRECTORY` and a **new** `--out`. The time and trial budgets apply anew. Completed shorter lengths and judged candidates are skipped. The target control and any unfinished comparison are rerun from scratch. Use the same model files and runtime. Resume requires the same workload version and environment record. Older unversioned runs can be inspected but require a new search. Never resume from an untrusted ledger.
- The phase hypothesis prioritizes a trial before the fallback sequence of expert placement, MTP depth, V cache precision, microbatch or thread count in `proposals.py`. A candidate must exceed **both** adjacent controls by more than 3% in decode, keep prefill and follow-up latency within 3% of the stronger controls and preserve memory headroom up to 1 GiB. Repeat wins between controls before retaining them. Stop after three misses, exhausted choices or the budget. This is a local search, not an exhaustive optimum. A Q4 V-cache trial is a lossy hypothesis, not a quality-equivalent result.
- Review utilization below 60% on mixed CPU/GPU runs. A CPU expert bottleneck can leave the GPU waiting. Inspect sustained clocks, memory and outputs. No load-time memory cap can guarantee stability between samples. Invalid panels do not establish an improvement.
- `python3 -B -m autonomous_inference_lab.inference_panel PATH_TO_PANEL_JSONL --window 131072` checks a single panel and prints aggregate measurements. Do not pass the run-level ledger here.
- Before adopting a configuration, repeat the comparison, verify half-full and near-full retrieval, run real task tests and check sustained stability. The search does not certify task quality or install a winning configuration.
