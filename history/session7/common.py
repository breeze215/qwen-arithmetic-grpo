"""Model loading and LoRA presets shared by train.py and predict.py."""
import os

MODEL = os.environ.get("P2_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")  # override only for CPU smoke tests
CAP = 1_000_000

TARGETS = {
    "qv": ["q_proj", "v_proj"],
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def device_and_dtype(allow_cpu=False):
    import torch
    if torch.cuda.is_available():
        # T4/V100 have no native BF16; A100/L4/H100 do.
        bf16 = torch.cuda.get_device_capability()[0] >= 8
        return "cuda", (torch.bfloat16 if bf16 else torch.float16), bf16
    if allow_cpu or os.environ.get("P2_ALLOW_CPU"):
        return "cpu", torch.float32, False
    raise RuntimeError("No CUDA GPU found. Select a GPU accelerator.")


def load_base(allow_cpu=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device, dtype, bf16 = device_and_dtype(allow_cpu)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation="sdpa").to(device)
    return model, tok, device, bf16


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
