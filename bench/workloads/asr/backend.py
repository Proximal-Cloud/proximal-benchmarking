"""Load and call the optional NeMo or Hugging Face transcription runtime."""
import sys

from bench.core.config import resolve_model_dir


class Backend:
    def __init__(self, kind: str, model_dir: str, device: str, dtype=None):
        model_dir = resolve_model_dir(model_dir)
        self.kind, self.model_dir = kind, model_dir
        if kind == "nemo":
            if dtype is not None:
                raise ValueError("explicit parameter dtype requires the HF backend")
            sys.path.insert(0, f"{model_dir}/nemo")
            from load_nemo import load_nemo_model  # ships inside the model repo
            self.model = load_nemo_model(model_dir)
            self.model.to(device).eval()
        else:
            sys.path.insert(0, model_dir)
            from indic_transcribe import IndicTranscribe  # ships inside the model repo
            loader_options = {"device": device}
            if dtype is not None:
                loader_options["dtype"] = dtype
            self.model = IndicTranscribe.from_pretrained(model_dir, **loader_options)

    def transcribe(self, paths: list[str], lang: str, batch_size: int) -> list[str]:
        if self.kind == "nemo":
            kw = dict(source_lang=lang, target_lang=lang, pnc="yes", batch_size=batch_size)
            try:
                hyps = self.model.transcribe(paths, verbose=False, **kw)
            except TypeError:  # older NeMo: no `verbose`
                hyps = self.model.transcribe(paths, **kw)
            if isinstance(hyps, tuple):
                hyps = hyps[0]
            return [getattr(h, "text", h) for h in hyps]
        return [self.model(p, lang=lang) for p in paths]
