#!/usr/bin/env python3
"""digest: hand a big text (logs, scan output, docs) to the local model and get back the lines that matter.

    python3 examples/digest.py -q "why did the container restart?" app.log
    docker logs x 2>&1 | python3 examples/digest.py -q "errors after 04:00"
    python3 examples/digest.py big.md                 # default question: what's wrong / notable

Runs through codasaur-queue (priority 2; never loads a model: waits while the main model is unloaded or busy).
The model comes from CDQ_MODEL (or --model). Input is numbered and capped at --max-chars (default 600k chars,
roughly 170k tokens); larger input keeps its tail unless --head is given, and says so in the output.
It is a triage aid, never proof: read the cited lines yourself before acting on them.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import codasaur_queue as cdq  # noqa: E402

SYSTEM = """You read a large text for an engineer who will not read it all. The text is numbered "L<n>: ".
Answer the question using only the text.
Output, plain text:
1. SUMMARY: 2-5 sentences answering the question.
2. LINES: up to 25 of the most relevant lines, each copied exactly as "L<n>: <text>" (cut long lines at 300 chars).
   Group repeats: one example line plus "(xN similar, L<a>-L<b>)".
3. GAPS: what the text does not show that the question needs, if anything.
Never invent lines, numbers, or causes. If nothing relevant is there, say so."""
DEFAULT_Q = "What is wrong, failing, or unusual here? Ignore routine noise."


def number(texts, max_chars, head=False):
    """Number lines across inputs; return (body, line count, truncation note)."""
    parts = []
    for name, text in texts:
        if len(texts) > 1:
            parts.append(f"===== {name} =====")
        parts.extend(text.splitlines())
    lines = [f"L{i}: {line}" for i, line in enumerate(parts, 1)]
    body, note = "\n".join(lines), ""
    if len(body) > max_chars:
        body = body[:max_chars] if head else body[-max_chars:]
        note = f"(input was {len(lines)} lines; only the {'first' if head else 'last'} {max_chars:,} chars were read)"
    return body, len(lines), note


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", help="files to read (default: stdin)")
    ap.add_argument("-q", "--question", default=DEFAULT_Q)
    ap.add_argument("--model", default=os.environ.get("CDQ_MODEL"), help="llama-swap model name (default: CDQ_MODEL)")
    ap.add_argument("--max-chars", type=int, default=600_000)
    ap.add_argument("--head", action="store_true", help="keep the start of over-long input instead of the end")
    ap.add_argument("--effort", help="reasoning_effort passed through chat_template_kwargs, if your model's template uses it")
    ap.add_argument("--max-tokens", type=int, default=6000, help="reply budget incl. reasoning")
    ap.add_argument("--timeout-min", type=float, default=20, help="how long the job may wait in the queue")
    ap.add_argument("--max-run-min", type=float, default=20, help="run cap for the job")
    a = ap.parse_args()
    if not a.model:
        sys.exit("digest: set CDQ_MODEL or pass --model")

    texts = [(f, sys.stdin.read() if f == "-" else open(f, errors="replace").read()) for f in a.files or ["-"]]
    body, count, note = number(texts, a.max_chars, a.head)
    extra = {"chat_template_kwargs": {"reasoning_effort": a.effort}} if a.effort else {}
    t0 = time.time()
    max_run_s = a.max_run_min * 60
    jid = cdq.submit([{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"QUESTION: {a.question}\n\nTEXT:\n{body}"}],
                     kind="digest", priority=2, deadline_s=a.timeout_min * 60, max_run_s=max_run_s,
                     max_tokens=a.max_tokens, max_attempts=1, model=a.model, temperature=0.2, **extra)
    job = cdq.wait(jid, timeout=a.timeout_min * 60 + max_run_s + 60)
    if not job or job["status"] != "done":
        print(f"digest: job {jid} {job['status'] if job else 'missing'}: {(job or {}).get('error')}", file=sys.stderr)
        sys.exit(1)
    if note:
        print(note)
    print(job["content"].strip())
    print(f"[digest {jid}: {count} lines, {time.time() - t0:.0f}s incl. queue]", file=sys.stderr)


if __name__ == "__main__":
    main()
