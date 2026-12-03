"""Coalesce concurrent HTTP uploads for one Indic-Transcribe generation call."""

import asyncio
import tempfile
import time
from contextlib import ExitStack
from dataclasses import dataclass


@dataclass
class Upload:
    data: bytes
    language: str
    queued: float
    reply: asyncio.Future


def decode_batch(wrapper, paths, languages):
    """Preserve each clip's native-mode prompt, feature extraction and mask."""
    import torch
    from indic_transcribe import MODES
    from torch.nn.functional import pad

    itn, romanized = MODES["native"]
    prompts = [
        wrapper.tokenizer.encode_prompt(language, itn=itn, romanized=romanized)
        for language in languages
    ]
    with torch.inference_mode():
        features = [wrapper._features(wrapper._load(path)) for path in paths]
        width = max(feat.shape[-1] for feat, _ in features)
        inputs = torch.cat(
            [pad(feat, (0, width - feat.shape[-1])) for feat, _ in features]
        )
        masks = torch.cat(
            [pad(mask, (0, width - mask.shape[-1])) for _, mask in features]
        )
        tokens = wrapper.model.generate(
            input_features=inputs,
            attention_mask=masks,
            decoder_input_ids=torch.tensor(prompts, device=wrapper.device),
            max_new_tokens=512,
        )
        return [
            wrapper.tokenizer.decode(
                wrapper.tokenizer.strip_prompt_and_trim(row.tolist(), prompt)
            )
            for row, prompt in zip(tokens, prompts, strict=True)
        ]


class SpeechBatcher:
    def __init__(self, backend, executor, wait_ms, max_batch=2):
        self.max_batch = max_batch
        self.backend = backend
        self.executor = executor
        self.wait_s = wait_ms / 1000
        self.waiting = []
        self.timer = None

    async def transcribe(self, data, language, queued):
        loop = asyncio.get_running_loop()
        upload = Upload(data, language, queued, loop.create_future())
        self.waiting.append(upload)
        if len(self.waiting) == self.max_batch:
            self.timer.cancel()
            self.dispatch()
        elif len(self.waiting) == 1:
            self.timer = loop.call_later(self.wait_s, self.dispatch)
        return await asyncio.shield(upload.reply)

    def dispatch(self):
        batch, self.waiting = self.waiting, []
        loop = asyncio.get_running_loop()
        task = loop.run_in_executor(self.executor, self.infer, batch)

        def finish(done):
            error = done.exception()
            if error is not None:
                for item in batch:
                    item.reply.set_exception(error)
            else:
                for item, result in zip(batch, done.result(), strict=True):
                    item.reply.set_result(result)

        task.add_done_callback(finish)

    def infer(self, batch):
        start = time.perf_counter()
        with ExitStack() as files:
            paths = []
            for item in batch:
                upload = files.enter_context(tempfile.NamedTemporaryFile(suffix=".wav"))
                upload.write(item.data)
                upload.flush()
                paths.append(upload.name)
            if len(batch) == 1:
                texts = self.backend.transcribe(paths, batch[0].language, 1)
            else:
                texts = decode_batch(
                    self.backend.model, paths, [item.language for item in batch]
                )
        elapsed = time.perf_counter() - start
        return [
            {
                "text": text,
                "batch_size": len(batch),
                "service_s": elapsed,
                "queue_s": start - item.queued,
            }
            for item, text in zip(batch, texts, strict=True)
        ]
