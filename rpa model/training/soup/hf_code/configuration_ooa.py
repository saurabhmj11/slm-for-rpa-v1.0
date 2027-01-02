"""Config of the local Hugging Face folder convert.py writes (loaded with trust_remote_code=True)."""
from transformers import PretrainedConfig


class OOAConfig(PretrainedConfig):
    model_type = "ooa_nanochat"

    def __init__(self, arch="ooa-v6", nano_config=None, code_dirs=(), **kwargs):
        self.arch = arch                          # "ooa-v7" (GPTv7) or "ooa-v6" (nanochat GPT)
        self.nano_config = dict(nano_config or {})  # the checkpoint's v7_config / model_config
        self.code_dirs = list(code_dirs)          # [nanochat folder, "rpa model"/training] on this machine
        kwargs.setdefault("tie_word_embeddings", bool(self.nano_config.get("tie", False)))
        super().__init__(**kwargs)
