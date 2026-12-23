"""Run isolated, warm native OCR replicas with bounded worker supervision."""

import multiprocessing as mp
import sys
import time
from multiprocessing.connection import wait
from pathlib import Path


def use_checkpoint_decoder(processor, repo):
    """Decode generated IDs with the tokenizer shipped with native IndicOCR."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(repo) / "weights/ocr/tokenizer.json"))

    def batch_decode(ids, *, skip_special_tokens):
        return tokenizer.decode_batch(
            ids.tolist(), skip_special_tokens=skip_special_tokens
        )

    processor.batch_decode = batch_decode


def worker(
    number,
    repo,
    kwargs,
    jobs,
    warmup,
    events,
    go,
    profile_stages,
    crop_batch_size,
    checkpoint_decoder,
):
    try:
        sys.path.insert(0, repo)
        from indic_ocr import IndicOCR

        parser = IndicOCR.from_pretrained(repo, **kwargs)
        if checkpoint_decoder:
            use_checkpoint_decoder(parser.recognizer.backend.processor, repo)
        if crop_batch_size is not None:
            backend = parser.recognizer.backend
            if not hasattr(backend, "batch_size"):
                raise ValueError("parser does not expose a recognizer crop batch size")
            backend.batch_size = crop_batch_size
        parser.parse(warmup)
        metadata = {}
        if profile_stages:
            import torch

            backend = parser.recognizer.backend
            metadata = {
                "torch": torch.__version__,
                "crop_batch_size": backend.batch_size,
                "max_new_tokens": backend.config.max_tokens,
                "recognizer_parameter_dtypes": sorted(
                    {str(p.dtype) for p in backend.model.parameters()}
                ),
            }
        events.send(("ready", number, metadata))
        go.wait()
        for index, page in jobs:
            events.send(("started", number, index))
            issued = time.time()
            start = time.perf_counter()
            try:
                stages = {}
                if profile_stages:
                    layout = parser.layout.detect(page.path)
                    split = time.perf_counter()
                    parsed = parser.recognizer.run(page.path, layout)
                    recognized = time.perf_counter()
                    output = {**parsed.as_record(), "markdown": parsed.markdown}
                    stages = {
                        "layout_s": split - start,
                        "recognition_s": recognized - split,
                    }
                else:
                    output = parser.parse(page.path)
                latency = time.perf_counter() - start
                if not output.get("markdown", "").strip():
                    raise ValueError("empty Markdown output")
                row = {"ok": True, "prediction": output, "latency_s": latency, **stages}
            except Exception as exc:  # noqa: BLE001 -- record page-level parser failures
                row = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "latency_s": time.perf_counter() - start,
                }
            row["t_start"] = issued
            events.send(("result", number, (index, row)))
        events.send(("done", number, None))
    except Exception as exc:  # noqa: BLE001 -- report child initialization failure
        events.send(("failed", number, f"{type(exc).__name__}: {exc}"))


def run_level(
    repo,
    kwargs,
    jobs,
    workers,
    timeout,
    warmup,
    profile_stages=False,
    crop_batch_size=None,
    checkpoint_decoder=False,
):
    ctx = mp.get_context("spawn")
    go = ctx.Event()
    readers = {}
    procs = []
    ready, done, issued = set(), set(), set()
    deadlines = {}
    records = {}
    runtimes = {}
    start = None
    reason = "page_limit"
    try:
        for n in range(workers):
            reader, sender = ctx.Pipe(duplex=False)
            readers[reader] = n
            proc = ctx.Process(
                target=worker,
                args=(
                    n,
                    repo,
                    kwargs,
                    jobs[n::workers],
                    warmup,
                    sender,
                    go,
                    profile_stages,
                    crop_batch_size,
                    checkpoint_decoder,
                ),
            )
            proc.start()
            sender.close()
            procs.append(proc)
            deadlines[n] = time.monotonic() + timeout
        while len(done) < workers:
            expired = [
                n for n, deadline in deadlines.items() if time.monotonic() > deadline
            ]
            if expired:
                reason = f"worker timeout {expired}"
                break
            available = wait(readers, timeout=0.25)
            if not available:
                continue
            reader = available[0]
            try:
                event, n, data = reader.recv()
            except (EOFError, OSError):
                reason = f"worker exit {readers[reader]}"
                break
            deadlines[n] = time.monotonic() + timeout
            if event == "failed":
                reason = f"worker {n}: {data}"
                break
            if event == "ready":
                ready.add(n)
                runtimes[n] = data
                if len(ready) == workers:
                    start = time.time()
                    deadlines = dict.fromkeys(
                        range(workers), time.monotonic() + timeout
                    )
                    go.set()
            elif event == "started":
                issued.add(data)
            elif event == "result":
                index, row = data
                records[index] = row
            elif event == "done":
                done.add(n)
                deadlines.pop(n)
                del readers[reader]
                reader.close()
    finally:
        end = time.time()
        for proc in procs:
            if len(done) != workers and proc.is_alive():
                proc.terminate()
        for proc in procs:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.kill()
                proc.join()
        for reader in readers:
            reader.close()
    for index in issued - records.keys():
        records[index] = {"ok": False, "error": reason, "latency_s": None}
    return records, start or end, end, reason, runtimes
