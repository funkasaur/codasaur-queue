---
name: install-queue-worker
description: Install and verify the codasaur-queue systemd user worker.
---

# Install and verify the codasaur-queue systemd user worker

1. Follow the README to link `codasaur_queue.py` as `codasaur-queue` and `cdq`.
2. Install the sample environment and configure the main model and queue database. Check the router's running endpoint and backend slot passthrough.
3. Install `systemd/codasaur-queue.service`, reload the user service manager and enable the worker using the commands in the README.
4. Check the worker journal and use the README's client commands. Use the same database for clients and any metrics timer.
