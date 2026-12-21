"""Connect the benchmark runners to model checkpoints and scripted test replies.

Model dependencies load on demand. Some adapters execute code supplied by
the checkpoint. Use an isolated environment for model runs.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from spanbench.runners.base import Generation

# Approximate token counts for scripted responses only.
_CHARS_PER_TOKEN = 4


def pick_device(explicit: str | None = None) -> str:
    """Prefer an explicit device or SPANBENCH_DEVICE, then CUDA, MPS and CPU."""
    if explicit:
        return explicit
    env = os.environ.get("SPANBENCH_DEVICE")
    if env:
        return env
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str, explicit=None):
    """Use the requested dtype or SPANBENCH_DTYPE if set.

    Default to bfloat16 or float16 on CUDA and float32 on other devices.
    """
    import torch

    if explicit is not None:
        return explicit
    env = os.environ.get("SPANBENCH_DTYPE")
    if env:
        return getattr(torch, env)
    if str(device).startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_pretrained(cls, model_id: str, *, dtype, **kwargs):
    """Try the dtype argument, then torch_dtype for older loaders."""
    try:
        return cls.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError:
        return cls.from_pretrained(model_id, torch_dtype=dtype, **kwargs)


class ForwardCounter:
    """Count calls to the model's forward method, including variable-length sampling."""

    def __init__(self, module):
        self.n = 0
        self._handle = module.register_forward_pre_hook(self._hit)

    def _hit(self, *_args, **_kwargs):
        self.n += 1

    def reset(self) -> None:
        self.n = 0

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def _mask_runs(ids, mask_id) -> int:
    """How many separate blocks of mask tokens are in a sequence."""
    runs, prev = 0, False
    for t in ids.tolist():
        cur = t == mask_id
        if cur and not prev:
            runs += 1
        prev = cur
    return runs


@dataclass
class ScriptedModel:
    """Return one saved reply per call and repeat the last reply when exhausted."""

    responses: list[str]
    name: str = "scripted"
    nfe_per_call: int | None = None  # None -> derive from output length
    _i: int = field(default=0, repr=False)

    def generate(self, prompt: str, *, max_new_tokens: int = 256) -> Generation:
        if not self.responses:
            raise ValueError("ScriptedModel needs at least one response")
        text = self.responses[min(self._i, len(self.responses) - 1)]
        self._i += 1
        new_tokens = max(1, len(text) // _CHARS_PER_TOKEN)
        # Estimate one initial pass plus one pass per token in the test adapter.
        nfe = self.nfe_per_call if self.nfe_per_call is not None else 1 + new_tokens
        return Generation(
            text=text,
            nfe=nfe,
            new_tokens=new_tokens,
            prompt_tokens=max(1, len(prompt) // _CHARS_PER_TOKEN),
        )


@dataclass
class HFCausalLM:
    """Generate autoregressive completions and count forward passes with a hook."""

    model_id: str
    device: str | None = None
    temperature: float = 0.0
    dtype: object = None
    # Apply the chat template only when requested.
    chat: bool = False
    name: str = ""

    def __post_init__(self):
        import torch  # Keep model dependencies optional.
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Separate chat-template runs from raw prompts in reports.
        self.name = self.name or (f"{self.model_id}[chat]" if self.chat else self.model_id)
        self.device = pick_device(self.device)
        self.dtype = pick_dtype(self.device, self.dtype)
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self._model = (
            load_pretrained(
                AutoModelForCausalLM,
                self.model_id,
                dtype=self.dtype,
                trust_remote_code=True,
            )
            .to(self.device)
            .eval()
        )
        self._counter = ForwardCounter(self._model)

    def count_tokens(self, text: str) -> int:
        return len(self._tok(text, add_special_tokens=False).input_ids)

    def generate(self, prompt: str, *, max_new_tokens: int = 256) -> Generation:
        torch = self._torch
        if self.chat:
            enc = self._tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_tensors="pt",
            )
            # Some tokenizers return a tensor and others return a mapping with input_ids.
            if not torch.is_tensor(enc):
                enc = enc["input_ids"]
            ids = {"input_ids": enc.to(self.device)}
        else:
            ids = self._tok(prompt, return_tensors="pt").to(self.device)
        n_prompt = int(ids["input_ids"].shape[-1])
        self._counter.reset()
        with torch.no_grad():
            out = self._model.generate(
                **ids,
                max_new_tokens=max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature or None,
                pad_token_id=self._tok.eos_token_id,
            )
        new_ids = out[0, n_prompt:]
        text = self._tok.decode(new_ids, skip_special_tokens=True)
        n_new = int(new_ids.shape[-1])
        realized = self._counter.n
        return Generation(
            text=text,
            nfe=max(1, realized),
            new_tokens=n_new,
            prompt_tokens=n_prompt,
            meta={"realized_nfe": realized, "modelled_nfe": 1 + n_new},
        )


# Reject model families that lack infilling in the tested dLLM adapter.
_NO_INFILL_SUBSTRINGS = ("llada2", "llada-2", "llada2.0", "llada2.1")


@dataclass
class DllmInfiller:
    """Fill a masked prompt using the optional dLLM sampler.

    This adapter reports one forward pass per denoising step. See
    docs/dllm_llada2_infilling.md for the supported interface.
    """

    model_id: str
    steps: int = 32
    block_size: int = 32
    temperature: float = 0.0
    device: str | None = None
    dtype: object = None
    # Preserve unfinished masks when decoding. Remove only the surrounding special tokens.
    keep_special_tokens: bool = True
    name: str = ""

    def __post_init__(self):
        low = self.model_id.lower().replace("_", "")
        if any(s.replace("_", "") in low for s in _NO_INFILL_SUBSTRINGS):
            raise NotImplementedError(
                f"{self.model_id} is a LLaDA-2.x block-diffusion model; dllm's "
                f"LLaDA2/LLaDA2.1 samplers raise NotImplementedError on "
                f"`infill` and their block-causal attention gives an infilling "
                f"hole no right context past its own block. Evaluating it on "
                f"SpanBench requires a custom full-visibility sampler; see the "
                f"module docstring and docs/dllm_llada2_infilling.md."
            )
        import torch
        import dllm  # noqa: F401  - fail here if the lib is absent

        self.name = self.name or self.model_id
        self.device = pick_device(self.device)
        self.dtype = pick_dtype(self.device, self.dtype)
        self._torch = torch
        from transformers import AutoModel, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        # The Dream checkpoint exposes its sampler through AutoModel.
        self._model = (
            load_pretrained(
                AutoModel,
                self.model_id,
                dtype=self.dtype,
                trust_remote_code=True,
            )
            .to(self.device)
            .eval()
        )
        self._sampler = dllm.core.samplers.MDLMSampler(model=self._model, tokenizer=self._tok)
        self._config = dllm.core.samplers.MDLMSamplerConfig(
            steps=self.steps, block_size=self.block_size, temperature=self.temperature
        )

    @property
    def mask_token(self) -> str:
        return self._tok.mask_token

    def generate(self, prompt: str, *, max_new_tokens: int = 256) -> Generation:
        """Fill a prompt that already contains the model's mask tokens."""
        ids = self._tok(prompt, return_tensors="pt").input_ids.to(self.device)
        n_masks = int((ids == self._tok.mask_token_id).sum())
        if n_masks == 0:
            raise ValueError("DllmInfiller got a prompt with no mask tokens")

        out = self._sampler.infill([ids[0]], self._config, return_dict=True)
        seq = out.sequences[0] if hasattr(out, "sequences") else out[0]

        text = self._tok.decode(seq, skip_special_tokens=not self.keep_special_tokens)
        if self.keep_special_tokens:
            text = self._strip_wrappers(text)

        # A remaining mask means sampling did not finish.
        n_left = text.count(self.mask_token)
        if n_left:
            text = text.replace(self.mask_token, "")

        # Count one forward pass per denoising step.
        return Generation(
            text=text,
            nfe=self.steps,
            new_tokens=n_masks,
            prompt_tokens=int(ids.shape[-1]),
            meta={"n_masks": n_masks, "n_masks_unfilled": n_left},
        )

    def _strip_wrappers(self, text: str) -> str:
        """Remove BOS/EOS/pad that decoding kept, leaving the document."""
        for attr in ("bos_token", "eos_token", "pad_token"):
            tokstr = getattr(self._tok, attr, None)
            if tokstr:
                text = text.replace(tokstr, "")
        return text

    def count_tokens(self, text: str) -> int:
        return len(self._tok(text, add_special_tokens=False).input_ids)


@dataclass
class ScriptedInfiller:
    """Return scripted full documents to test mask insertion and fill recovery."""

    responses: list[str]
    mask_token: str = "<M>"
    steps: int = 32
    name: str = "scripted_infiller"
    _i: int = field(default=0, repr=False)

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // _CHARS_PER_TOKEN)

    def generate(self, prompt: str, *, max_new_tokens: int = 256) -> Generation:
        if not self.responses:
            raise ValueError("ScriptedInfiller needs at least one response")
        text = self.responses[min(self._i, len(self.responses) - 1)]
        self._i += 1
        return Generation(
            text=text,
            nfe=self.steps,
            new_tokens=max(1, len(text) // _CHARS_PER_TOKEN),
            prompt_tokens=max(1, len(prompt) // _CHARS_PER_TOKEN),
            meta={"steps": self.steps},
        )


@dataclass
class DllmPrompted:
    """Generate a response by appending masks to an instruction prompt.

    This adapter generates text at the end of the prompt. Use an infilling
    adapter to place masks inside the original document.
    """

    model_id: str
    steps: int = 64
    block_size: int = 32
    temperature: float = 0.0
    device: str | None = None
    dtype: object = None
    answer_tokens: int = 96
    name: str = ""

    def __post_init__(self):
        import torch
        import dllm  # noqa: F401

        self.name = self.name or f"{self.model_id}[prompted]"
        self.device = pick_device(self.device)
        self.dtype = pick_dtype(self.device, self.dtype)
        self._torch = torch
        from transformers import AutoModel, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self._model = (
            load_pretrained(
                AutoModel,
                self.model_id,
                dtype=self.dtype,
                trust_remote_code=True,
            )
            .to(self.device)
            .eval()
        )
        self._sampler = dllm.core.samplers.MDLMSampler(model=self._model, tokenizer=self._tok)
        self._config = dllm.core.samplers.MDLMSamplerConfig(
            steps=self.steps, block_size=self.block_size, temperature=self.temperature
        )

    @property
    def mask_token(self) -> str:
        return self._tok.mask_token

    def count_tokens(self, text: str) -> int:
        return len(self._tok(text, add_special_tokens=False).input_ids)

    def generate(self, prompt: str, *, max_new_tokens: int = 256) -> Generation:
        n = min(max_new_tokens, self.answer_tokens)
        canvas = prompt + self.mask_token * n
        ids = self._tok(canvas, return_tensors="pt").input_ids.to(self.device)
        out = self._sampler.infill([ids[0]], self._config, return_dict=True)
        seq = out.sequences[0] if hasattr(out, "sequences") else out[0]
        full = self._tok.decode(seq, skip_special_tokens=True)
        # Decoding can change token boundaries. Match the prompt text before trimming it.
        head = self._tok.decode(ids[0], skip_special_tokens=True)
        head = head.replace(self.mask_token, "")
        text = full[len(head) :] if full.startswith(head) else full
        return Generation(
            text=text,
            nfe=self.steps,
            new_tokens=n,
            prompt_tokens=int(ids.shape[-1]),
            meta={"prompted": True},
        )


@dataclass
class DreamOnInfiller:
    """Fill one continuous gap with DreamOn, allowing the output length to change.

    The sampler derives its window from the first mask and the total number
    of masks. Reject disjoint gaps. Process one example at a time and use a
    forward hook to count passes as the sequence changes length.
    """

    model_id: str = "Dream-org/DreamOn-v0-7B"
    steps: int = 128  # Count actual passes separately.
    temperature: float = 0.2
    top_p: float = 0.9
    alg: str = "entropy"
    device: str | None = None
    dtype: object = None
    name: str = ""

    def __post_init__(self):
        import torch

        self.name = self.name or self.model_id
        self.device = pick_device(self.device)
        self.dtype = pick_dtype(self.device, self.dtype)
        self._torch = torch
        from transformers import AutoModel, AutoTokenizer

        # The checkpoint exposes its sampler through AutoModel.
        self._tok = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self._model = (
            load_pretrained(
                AutoModel,
                self.model_id,
                dtype=self.dtype,
                trust_remote_code=True,
            )
            .to(self.device)
            .eval()
        )
        self._counter = ForwardCounter(self._model)

    @property
    def mask_token(self) -> str:
        return self._tok.mask_token

    def count_tokens(self, text: str) -> int:
        return len(self._tok(text, add_special_tokens=False).input_ids)

    def generate(self, prompt: str, *, max_new_tokens: int = 256) -> Generation:
        torch = self._torch
        ids = self._tok(prompt, return_tensors="pt").input_ids.to(self.device)
        if ids.shape[0] != 1:
            raise ValueError("DreamOn supports batch size 1 only")

        mask_id = self._tok.mask_token_id
        n_masks = int((ids == mask_id).sum())
        if n_masks == 0:
            raise ValueError("DreamOnInfiller got a prompt with no mask tokens")

        runs = _mask_runs(ids[0], mask_id)
        if runs != 1:
            raise ValueError(
                f"DreamOn's sampler derives its window from the first mask "
                f"position and the total mask count, which describes a single "
                f"contiguous gap; this prompt has {runs}. Restrict DreamOn to "
                f"k=1 instances (see docs/dreamon_variable_length.md)."
            )

        self._counter.reset()
        with torch.no_grad():
            out = self._model.diffusion_generate(
                ids,
                max_new_tokens=max(max_new_tokens, n_masks),
                temperature=self.temperature,
                top_p=self.top_p,
                alg=self.alg,
                alg_temp=0.0,
                number_transfer_tokens=1,
                output_history=False,
                return_dict_in_generate=True,
            )
        seq = out.sequences[0] if hasattr(out, "sequences") else out[0]
        text = self._tok.decode(seq, skip_special_tokens=True)

        realized = self._counter.n
        final_len = int(seq.shape[-1])
        return Generation(
            text=text,
            # Record the measured number of passes after expansion or deletion.
            nfe=max(1, realized),
            new_tokens=n_masks,
            prompt_tokens=int(ids.shape[-1]),
            meta={
                "n_masks_in": n_masks,
                "realized_nfe": realized,
                "final_length": final_len,
                "length_delta": final_len - int(ids.shape[-1]),
            },
        )


@dataclass
class DreamInfiller:
    """Fill fixed-length gaps with the sampler supplied by the Dream checkpoint.

    Use at least the configured number of steps and increase it with the
    number of masks. The sampler adds a position after the input. Remove
    that position before decoding and check for unfinished masks.
    """

    model_id: str = "Dream-org/Dream-Coder-v0-Base-7B"
    # Minimum number of denoising steps.
    steps: int = 64
    # The step count can grow for longer edit windows.
    steps_per_mask: float = 1.0
    temperature: float = 0.2
    top_p: float = 0.95
    alg: str = "entropy"
    alg_temp: float = 0.0
    device: str | None = None
    dtype: object = None
    name: str = ""

    def __post_init__(self):
        import torch

        self.name = self.name or self.model_id
        self.device = pick_device(self.device)
        self.dtype = pick_dtype(self.device, self.dtype)
        self._torch = torch
        from transformers import AutoModel, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self._model = (
            load_pretrained(
                AutoModel,
                self.model_id,
                dtype=self.dtype,
                trust_remote_code=True,
            )
            .to(self.device)
            .eval()
        )
        self._counter = ForwardCounter(self._model)
        if self._tok.mask_token_id is None:
            raise ValueError(
                f"{self.model_id} has no mask token; a fixed-canvas adapter "
                f"cannot build a canvas without one"
            )

    @property
    def mask_token(self) -> str:
        return self._tok.mask_token

    def count_tokens(self, text: str) -> int:
        return len(self._tok(text, add_special_tokens=False).input_ids)

    def generate(self, prompt: str, *, max_new_tokens: int = 256) -> Generation:
        torch = self._torch
        ids = self._tok(prompt, return_tensors="pt").input_ids.to(self.device)
        n_in = int(ids.shape[-1])
        n_masks = int((ids == self._tok.mask_token_id).sum())
        if n_masks == 0:
            raise ValueError("DreamInfiller got a prompt with no mask tokens")

        steps = max(self.steps, math.ceil(n_masks * self.steps_per_mask))

        self._counter.reset()
        with torch.no_grad():
            out = self._model.diffusion_generate(
                ids,
                # The sampler requires a positive length extension. Trim the extra position
                # below.
                max_new_tokens=1,
                steps=steps,
                temperature=self.temperature,
                top_p=self.top_p,
                alg=self.alg,
                alg_temp=self.alg_temp,
                output_history=False,
                return_dict_in_generate=True,
            )
        seq = out.sequences[0] if hasattr(out, "sequences") else out[0]
        seq = seq[:n_in]  # drop the padded trailing mask

        text = self._tok.decode(seq, skip_special_tokens=False)
        for attr in ("bos_token", "eos_token", "pad_token"):
            tokstr = getattr(self._tok, attr, None)
            if tokstr:
                text = text.replace(tokstr, "")

        # Unfilled masks indicate incomplete generation.
        n_left = text.count(self.mask_token)
        if n_left:
            text = text.replace(self.mask_token, "")

        realized = self._counter.n
        return Generation(
            text=text,
            nfe=max(1, realized),
            new_tokens=n_masks,
            prompt_tokens=n_in,
            meta={
                "n_masks": n_masks,
                "n_masks_unfilled": n_left,
                "realized_nfe": realized,
                "steps_used": steps,
                "steps_floor": self.steps,
            },
        )
