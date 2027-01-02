"""Our tokenizer (tokenizer.pkl, plus action_tokens.json for v7) behind the transformers tokenizer interface.
encode / decode call the trainer's own tokenizer class, so the ids are the same; token names are their ids."""
import json
import os
import shutil
import sys
import types
from importlib import import_module

from transformers import PreTrainedTokenizer

SPECIALS = ("<|bos|>", "<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>",
            "<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>")


def load_ours(folder, code_dirs=()):
    """The trainer's tokenizer object of a folder that holds tokenizer.pkl (and, for v7, action_tokens.json)."""
    for d in [os.environ.get("OOA_NANOCHAT_DIR"), os.environ.get("OOA_TRAINING_DIR"), *code_dirs]:
        if d and d not in sys.path:
            sys.path.append(d)
    try:
        import rustbpe  # noqa: F401  (nanochat imports it at the top; only tokenizer TRAINING uses it)
    except ImportError:
        sys.modules["rustbpe"] = types.ModuleType("rustbpe")
    if os.path.isfile(os.path.join(folder, "action_tokens.json")):
        return import_module("v7.tokenizer").V7Tokenizer.from_directory(folder)
    return import_module("nanochat.tokenizer").RustBPETokenizer.from_directory(folder)


class OOATokenizer(PreTrainedTokenizer):
    vocab_files_names = {"pkl_file": "tokenizer.pkl", "paths_file": "ooa_paths.json"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, pkl_file=None, paths_file=None, **kwargs):
        with open(paths_file, encoding="utf-8") as f:
            self.code_dirs = json.load(f)
        self.folder = os.path.dirname(os.path.abspath(pkl_file))
        self.ours = load_ours(self.folder, self.code_dirs)
        self._names = {self.ours.encode_special(s): s for s in SPECIALS}
        for k, v in (("bos_token", "<|bos|>"), ("pad_token", "<|bos|>"), ("eos_token", "<|assistant_end|>")):
            kwargs.setdefault(k, v)
        super().__init__(**kwargs)

    @property
    def vocab_size(self):
        return self.ours.get_vocab_size()

    def get_vocab(self):
        return {self._convert_id_to_token(i): i for i in range(self.vocab_size)}

    def _convert_id_to_token(self, index):
        return self._names.get(index, f"<{index}>")

    def _convert_token_to_id(self, token):
        if token in SPECIALS:
            return self.ours.encode_special(token)
        return int(token[1:-1])

    def _tokenize(self, text):
        return [self._convert_id_to_token(i) for i in self.ours.encode(text)]

    def encode(self, text, add_special_tokens=False, **kwargs):
        return self.ours.encode(text)            # as nanochat: no special tokens are parsed or added

    def decode(self, token_ids, skip_special_tokens=False, **kwargs):
        ids = [token_ids] if isinstance(token_ids, int) else [int(i) for i in token_ids]
        if skip_special_tokens:
            ids = [i for i in ids if i not in self._names]
        return self.ours.decode(ids)

    def save_vocabulary(self, save_directory, filename_prefix=None):
        out = []
        for name in ("tokenizer.pkl", "action_tokens.json", "ooa_paths.json"):
            src, dst = os.path.join(self.folder, name), os.path.join(save_directory, name)
            if os.path.isfile(src):
                if os.path.abspath(src) != os.path.abspath(dst):
                    shutil.copy2(src, dst)
                out.append(dst)
        return tuple(out)
