"""GPU inference for the fine-tuned StudyMate model: Qwen3-1.7B in 4-bit NF4 + the trained LoRA adapter.

Settings match training (NF4, double quantization, fp16 compute on T4 / bf16 on Ampere+). The model is only
loaded when STUDYMATE_ENABLE_MODEL=1 and a CUDA GPU is present, so it never loads on the local CPU laptop.
torch/transformers/peft are imported lazily (they are not installed locally).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3-1.7B"
ENABLE_ENV = "STUDYMATE_ENABLE_MODEL"
EXPECTED_LORA_PARAMS = 17_432_576
MAX_NEW_TOKENS = 768
MAX_PROMPT_TOKENS = 2048
REQUIRED_FILES = ("adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "tokenizer_config.json")


def availability(adapter_dir: Path) -> tuple[bool, str]:
    """Cheap check (does not load the model)."""
    if os.environ.get(ENABLE_ENV) != "1":
        return False, "The model backend is disabled on this machine (it runs on the Kaggle GPU)."
    missing = [f for f in REQUIRED_FILES if not (Path(adapter_dir) / f).is_file()]
    if missing:
        return False, f"Adapter files missing in {adapter_dir}: {missing}"
    try:
        import torch
    except ImportError:
        return False, "torch is not installed."
    if not torch.cuda.is_available():
        return False, "No CUDA GPU is available."
    return True, "ready"


class StudyMateModel:
    _instance: "StudyMateModel | None" = None
    _load_lock = threading.Lock()

    def __init__(self, adapter_dir: Path):
        self.adapter_dir = Path(adapter_dir)
        self._gen_lock = threading.Lock()
        self.info: dict = {}

    @classmethod
    def get(cls, adapter_dir: Path) -> "StudyMateModel":
        with cls._load_lock:
            if cls._instance is None:
                inst = cls(adapter_dir)
                inst._load()
                cls._instance = inst
            return cls._instance

    def _load(self) -> None:
        import torch
        import transformers
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        t0 = time.time()
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=dtype)
        dtype_kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        self.tok = AutoTokenizer.from_pretrained(str(self.adapter_dir))
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.end_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map={"": 0},
                                                    **{dtype_kw: dtype})
        self.model = PeftModel.from_pretrained(base, str(self.adapter_dir), is_trainable=False)
        self.model.eval()
        self.model.config.use_cache = True
        n = sum(p.numel() for name, p in self.model.named_parameters() if "lora_" in name)
        if n != EXPECTED_LORA_PARAMS:
            raise RuntimeError(f"loaded LoRA parameters {n:,} != expected {EXPECTED_LORA_PARAMS:,}")
        self.info = dict(gpu=torch.cuda.get_device_name(0), dtype=str(dtype), lora_params=n,
                         load_seconds=round(time.time() - t0, 1))

    def chat_prompt(self, user_text: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def generate(self, user_text: str, max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
        import torch

        ids = self.tok(self.chat_prompt(user_text), return_tensors="pt", add_special_tokens=False).to(0)
        n_in = int(ids["input_ids"].shape[1])
        if n_in > MAX_PROMPT_TOKENS:
            raise ValueError(f"prompt is {n_in} tokens (limit {MAX_PROMPT_TOKENS}); use a shorter text")
        with self._gen_lock, torch.no_grad():
            t0 = time.time()
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                      eos_token_id=self.end_id, pad_token_id=self.tok.pad_token_id)
            secs = time.time() - t0
        new = out[0][n_in:]
        return dict(text=self.tok.decode(new, skip_special_tokens=True).strip(), prompt_tokens=n_in,
                    new_tokens=int(new.shape[0]), seconds=round(secs, 1),
                    finished=bool((new == self.end_id).any().item()))
