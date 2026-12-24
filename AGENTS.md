# Autonomous Inference Lab

Read `README.md` for supported hardware and `docs/guide.md` for the measurement protocol. Work from the repository root. Run `make verify` for offline verification. For dashboard changes also run `make test-ui`. See README.md for development dependencies. Do not start a GPU job just to test a code edit.

Keep measurement and interpretation separate. Pass observations and limits into pure decision functions. Keep process, filesystem, HTTP and hardware access in the runner and adapters. The dashboard displays results; it must not decide winners. Prefer integration and end-to-end scenarios. Exercise the real workflow, replacing hardware and external services at their boundaries. Use focused tests for invariants, edge cases and failures that are difficult to trigger through a workflow. Reproduce each bug before fixing it.

Keep the dashboard read-only and bound to loopback. Keep models, run directories, prompts, answers, tokens and raw profiler captures outside Git. Expose only selected metrics in the dashboard. Use synthetic fixtures for tests.

Run only authorized workloads. Keep the hardware lock, memory limits and graceful shutdown. Separate profiler timings from comparison controls. A speed improvement is not a quality qualification or permission to replace a preset.

Do not add a remote, publish results or push changes without explicit approval.
