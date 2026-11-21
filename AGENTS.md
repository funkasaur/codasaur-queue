# Agent instructions for codasaur-queue

## Scope

A Python job queue for background work on a single-slot llama-swap inference server.

## Repository layout

- `codasaur_queue.py` contains the CLI, SQLite queue and worker.
- `systemd/` contains the user service.
- `env.example` documents the worker and client environment.
- `examples/` includes a log digest client and operations examples.
- `tests/` has offline tests using temporary databases and fake streams and slots.

## Run and test

- The README's install steps expose the CLI as `cdq` and install the systemd user service.
- Run `python3 -B -m unittest discover -s tests -t . -v` from the root.
- The live worker needs llama-swap's `/running` endpoint and the backend `/slots`
  passthrough. Keep slot monitoring enabled.
- Set `CDQ_MODEL` and use the same `CDQ_DB` for the worker, client and metrics job.

## Queue behavior

- Run one job at a time and start only when the inference slot is idle. Background work uses the configured main model
  without evicting another model.
- Preserve priority ordering, wait deadlines and the rolling generation budget.
- Preserve bounded retries and the terminal `capped` outcome for a per-attempt runtime cap.
- GPU and UPS holds can prevent new starts and, at configured thresholds, return active jobs
  to the queue.
- Keep SQLite state and finished results usable across worker restarts.

## Deployment

- Follow the README to link the CLI, install the environment and enable the user service.
- The optional node-exporter textfile job uses the same database and needs write access to
  the collector directory.

## Operational checks

- Keep runtime caps modest because running jobs are not preempted by higher-priority queue
  entries.
- The metrics exporter and queue worker should refer to the same SQLite state.
- Check the configured UPS source and the GPU temperature input when diagnosing holds.
