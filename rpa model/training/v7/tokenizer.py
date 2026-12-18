"""V7Tokenizer: nanochat's RustBPETokenizer over the unchanged v6 BPE, plus one token per registry string (catalog
action ids and the structure strings). The text format does not change: encode swaps every registry string in the text
for its token (ids only where they stand alone, measure_tokens.py's pattern; structure strings literally) and
BPE-encodes the rest; decode writes the exact string back, so decode(encode(x)) == x. Text with no registry string
encodes exactly as v6.

The extra tokens are registered with tiktoken as special tokens at their slot ids, so decode, id_to_token and
decode_single_token_bytes work unchanged; get_vocab_size is the registry's (unassigned slots included).
A tokenizer folder is v7 when it holds action_tokens.json next to tokenizer.pkl.
"""
import os
import pickle
import re

from v7 import registry as R

from nanochat.tokenizer import RustBPETokenizer


def split_pattern(structure):
    st = "|".join(re.escape(s) for s in sorted(structure, key=len, reverse=True))
    return re.compile(f"(?P<s>{st})|{R.ID_RE.pattern}")


class V7Tokenizer(RustBPETokenizer):
    def __init__(self, enc, registry, bos_token="<|bos|>"):
        import tiktoken
        if enc.n_vocab != registry["base_vocab"]:
            raise ValueError(f"base tokenizer has {enc.n_vocab} ids, the registry expects {registry['base_vocab']}")
        self.registry = registry
        self.base_enc = enc
        self.struct = {s: int(i) for i, s in registry["structure"].items()}
        self.actions = dict(registry["actions"])
        self.slot_of = {**self.struct, **self.actions}
        self.action_of_token = {t: a for a, t in self.actions.items()}
        self.string_of = {t: s for s, t in self.slot_of.items()}
        if len(self.string_of) != len(self.slot_of):
            raise ValueError("two registry strings share a token id")
        if any(t < registry["base_vocab"] or t >= registry["vocab_size"] for t in self.string_of):
            raise ValueError("a registry token id is outside the v7 slots")
        self.retired = set(registry.get("retired", []))
        sp = dict(enc._special_tokens)
        sp.update(self.slot_of)
        ext = tiktoken.Encoding(name="ooa-v7", pat_str=enc._pat_str, mergeable_ranks=enc._mergeable_ranks,
                                special_tokens=sp)
        self._split = split_pattern(list(self.struct))
        super().__init__(ext, bos_token)

    @classmethod
    def from_directory(cls, tokenizer_dir, registry=None):
        """tokenizer.pkl of the folder + its action_tokens.json (or `registry`: a dict or a path)."""
        with open(os.path.join(tokenizer_dir, "tokenizer.pkl"), "rb") as f:
            enc = pickle.load(f)
        if registry is None:
            registry = os.path.join(tokenizer_dir, R.FILE_NAME)
        if not isinstance(registry, dict):
            registry = R.load(registry)
        return cls(enc, registry)

    @staticmethod
    def is_v7_dir(tokenizer_dir):
        return os.path.isfile(os.path.join(tokenizer_dir, R.FILE_NAME))

    def get_vocab_size(self):
        return self.registry["vocab_size"]

    def get_special_tokens(self):
        """nanochat's specials only (<|bos|> ...): registry strings are text, not chat-template tokens."""
        return self.base_enc.special_tokens_set

    def structure_strings(self):
        return sorted(self.struct, key=self.struct.get)

    def is_assigned(self, token_id):
        return token_id < self.registry["base_vocab"] or token_id in self.string_of

    def id_to_token(self, id):
        return "" if not self.is_assigned(id) else self.enc.decode([id])

    def decode_single_token_bytes(self, token_id):
        """Unassigned slots decode to b"" (the model masks them, so they only show up in a full-vocab sweep such as
        constrained.token_strings)."""
        return b"" if not self.is_assigned(token_id) else self.enc.decode_single_token_bytes(token_id)

    def pieces(self, text):
        """[(str, token id or None)]: registry strings with their token, the text between them with None."""
        out, pos = [], 0
        for m in self._split.finditer(text):
            s = m.group("s")
            if s is not None:
                tid = self.struct[s]
            else:
                tid = self.actions.get(m.group(2))          # group 1 is the structure alternative
                if tid is None:
                    continue                                   # id-like but not in the registry: plain text
            if m.start() > pos:
                out.append((text[pos:m.start()], None))
            out.append((m.group(0), tid))
            pos = m.end()
        if pos < len(text):
            out.append((text[pos:], None))
        return out

    def _encode_one(self, text):
        ids = []
        for s, tid in self.pieces(text):
            if tid is None:
                ids.extend(self.enc.encode_ordinary(s))
            else:
                ids.append(tid)
        return ids

    def encode(self, text, prepend=None, append=None, num_threads=8):
        if prepend is not None:
            prepend_id = prepend if isinstance(prepend, int) else self.encode_special(prepend)
        if append is not None:
            append_id = append if isinstance(append, int) else self.encode_special(append)
        if isinstance(text, str):
            rows = [self._encode_one(text)]
        elif isinstance(text, list):
            # fast path: texts without any registry string (most web text) go through BPE as one batch
            plain = [i for i, t in enumerate(text) if not self._split.search(t)]
            rows = [None] * len(text)
            if plain:
                for i, r in zip(plain, self.enc.encode_ordinary_batch([text[i] for i in plain],
                                                                      num_threads=num_threads)):
                    rows[i] = r
            for i, t in enumerate(text):
                if rows[i] is None:
                    rows[i] = self._encode_one(t)
        else:
            raise ValueError(f"Invalid input type: {type(text)}")
        for r in rows:
            if prepend is not None:
                r.insert(0, prepend_id)
            if append is not None:
                r.append(append_id)
        return rows[0] if isinstance(text, str) else rows

    def token_bytes(self, base_token_bytes):
        """nanochat's token_bytes (bytes per token for bpb; 0 = not counted) extended to the v7 vocabulary: a
        registry token counts the UTF-8 bytes of its string, so bpb stays comparable with v6; unassigned slots 0."""
        import torch
        tb = torch.zeros(self.get_vocab_size(), dtype=base_token_bytes.dtype, device=base_token_bytes.device)
        tb[:base_token_bytes.numel()] = base_token_bytes
        for s, t in self.slot_of.items():
            tb[t] = len(s.encode("utf-8"))
        return tb

    def action_token_ids(self, ids=None):
        """Token ids of the given action ids (default: all live, i.e. not retired, registry actions)."""
        if ids is None:
            return sorted(t for a, t in self.actions.items() if a not in self.retired)
        return sorted(self.actions[a] for a in ids if a in self.actions and a not in self.retired)


def load_token_bytes(tokenizer_dir, device="cpu"):
    """token_bytes.pt of the folder, extended when the folder is v7."""
    import torch
    with open(os.path.join(tokenizer_dir, "token_bytes.pt"), "rb") as f:
        tb = torch.load(f, map_location=device)
    if V7Tokenizer.is_v7_dir(tokenizer_dir):
        tb = V7Tokenizer.from_directory(tokenizer_dir).token_bytes(tb)
    return tb
