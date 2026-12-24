# Autonomous Inference Lab

Read `README.md` for supported hardware and `docs/guide.md` for the measurement protocol. Work from the repository root. Run `make verify` for offline verification. For dashboard changes also run `make test-ui`. See README.md for development dependencies. Do not start a GPU job just to test a code edit.

## Operating the lab for a user

1. Confirm the model, workload, context window, memory limits and time budget. Use a trusted local profile. Choose one fresh output directory outside this checkout and keep its absolute path for this job.
2. Plan first: `python3 -B -m autonomous_inference_lab.run --profile NAME --lengths TOKENS --trials 0 --out "$out" --json`. Use a positive trial budget only for a requested search. Include the same optional modes in the plan as in the actual run. Use `--history` only for an authorized search in a trusted, dedicated run directory. Prior results affect ordering, never eligibility or confirmation.
3. Check `input_issues` and show the resolved workload to the user. An empty list is not hardware readiness. A near-full search may also trigger a separate quality check. Get approval for the specific workload. If anything changes, plan again.
4. Only after approval, replace `--json` with the literal `--execute`. Keep all other arguments and the output directory identical. Monitor that directory with `python3 -B -m autonomous_inference_lab.progress "$out" --once --json`, not the newest run. A successful status query does not mean the experiment succeeded. To request cancellation, create `STOP` inside the active run directory and verify shutdown. A stale heartbeat does not confirm that a job stopped.
5. Check `failure` and `advice` on invalid runs. Report the comparison, accounting warnings, uncertainty, quality failures and evidence location. Treat improvements as provisional. Do not retry, resume, install settings, publish or push without authorization.

## Changing the code

Aim for 30 lines per function. `make verify` enforces 40 nonblank, non-comment lines per production Python function, 300 lines per module and the import directions in `tests/test_boundaries.py`. Classify each new module. Run `.venv/bin/python -m ruff format .` before verification. The pure core (`decisions`, `phases`, `proposals`, `observations`, `accounting`, `history`, `failures`) takes explicit inputs. The dashboard and reports must not import hardware adapters or runners. Use frozen dataclasses for resolved inputs and keep mutable session data local to the runner.

Keep measurement and interpretation separate. Pass observations and limits into pure decision functions. Keep process, filesystem, HTTP and hardware access in the runner and adapters. The dashboard displays results; it must not decide winners. Prefer integration and end-to-end scenarios. Exercise the real workflow, replacing hardware and external services at their boundaries. Use focused tests for invariants, edge cases and failures that are difficult to trigger through a workflow. Reproduce each bug before fixing it.

Keep the dashboard read-only and bound to loopback. Keep models, run directories, prompts, answers, tokens and raw profiler captures outside Git. Expose only selected metrics in the dashboard. Use synthetic fixtures for tests.

Run only authorized workloads. Keep the hardware lock, memory limits and graceful shutdown. Separate profiler timings from comparison controls. A speed improvement is not a quality qualification or permission to replace a preset.

Do not add a remote, publish results or push changes without explicit approval.
