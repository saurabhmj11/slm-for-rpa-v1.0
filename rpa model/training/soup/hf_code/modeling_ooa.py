"""The nanochat GPT / our GPTv7 as a transformers causal LM. No model code is copied: the forward is the same class
the trainer and the server run (nanochat/gpt.py, training/v7/model.py), so logits and loss are theirs."""
import os
import sys
from importlib import import_module

import torch
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .configuration_ooa import OOAConfig

SOFTCAP = 15.0


def _add_code_dirs(dirs):
    env = [os.environ.get("OOA_NANOCHAT_DIR"), os.environ.get("OOA_TRAINING_DIR")]   # a moved folder
    for d in [e for e in env if e] + list(dirs):
        if d not in sys.path:
            sys.path.append(d)


class OOAForCausalLM(PreTrainedModel):
    config_class = OOAConfig

    def __init__(self, config):
        super().__init__(config)
        _add_code_dirs(config.code_dirs)
        if config.arch == "ooa-v7":
            # import_module: transformers refuses a file with an import statement of a package it cannot find
            cfg = import_module("v7.config").V7Config.from_meta(config.nano_config)
            self.gpt = import_module("v7.model").GPTv7(cfg)
        else:
            nano = import_module("nanochat.gpt")
            self.gpt = nano.GPT(nano.GPTConfig(**config.nano_config))
        self._tied_weights_keys = ({"gpt.lm_head.weight": "gpt.transformer.wte.weight"}
                                   if config.tie_word_embeddings else {})
        self._ready = None
        self.post_init()

    def _init_weights(self, module):
        pass                                     # weights always come from the converted checkpoint

    def get_input_embeddings(self):
        return self.gpt.transformer.wte

    def _build_buffers(self):
        """rotary tables (and v7's slot mask) are not in the state dict: (re)build them on the weights' device."""
        g = self.gpt
        dev = g.transformer.wte.weight.device
        if self._ready == dev:
            return
        head = g.config.n_embd // g.config.n_head
        g.cos, g.sin = g._precompute_rotary_embeddings(g.rotary_seq_len, head, device=dev)
        if self.config.arch == "ooa-v7":
            g.slot_mask = g._slot_mask(dev)
        self._ready = dev

    def forward(self, input_ids, labels=None, attention_mask=None, use_cache=None):
        """Rows are best-fit packed like our trainer's, never padded for attention: attention_mask is not used.
        With labels, the loss is nanochat's own on (input_ids[:, :-1], labels[:, 1:]), v7's z-loss and MTP included."""
        self._build_buffers()
        with torch.autocast(device_type=input_ids.device.type, enabled=False):   # nanochat sets its own dtypes
            if labels is None:
                return CausalLMOutput(logits=self.gpt(input_ids))
            targets = labels[:, 1:].long()
            targets = torch.where(targets == -100, torch.full_like(targets, -1), targets)
            seen = []
            hook = self.gpt.lm_head.register_forward_hook(lambda m, i, o: seen.append(o.detach()) if not seen else None)
            try:
                loss = self.gpt(input_ids[:, :-1], targets=targets)
            finally:
                hook.remove()
        # TRL reads logits for an entropy metric: the same softcapped logits, masked slots at -1e9 (not -inf: nan)
        # one float copy, changed in place (window x vocabulary is large on a small GPU)
        out = seen.pop()[..., : self.gpt.config.vocab_size]
        logits = torch.cat([out, out[:, -1:]], dim=1).float()   # one per input token (the last one is never scored)
        del out
        logits.div_(SOFTCAP).tanh_().mul_(SOFTCAP)
        if self.config.arch == "ooa-v7":
            logits.masked_fill_(~self.gpt.slot_mask, -1e9)
        return CausalLMOutput(loss=loss, logits=logits)
