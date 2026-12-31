"""Profile the AST forward+backward to find the speed bottleneck."""
from __future__ import annotations

import time

import torch
import torch.nn as nn
from transformers import ASTForAudioClassification

PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"


def bench(batch: int, dtype: str = "fp16", n_steps: int = 30, compile_model: bool = False):
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    print(f"\n--- batch={batch} dtype={dtype} compile={compile_model} ---")

    model = ASTForAudioClassification.from_pretrained(
        PRETRAINED, num_labels=50, ignore_mismatched_sizes=True
    ).to(device)
    if compile_model:
        model = torch.compile(model)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-5)
    loss_fn = nn.CrossEntropyLoss()

    use_amp = dtype == "fp16"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    amp_dtype = torch.float16 if use_amp else torch.float32

    # Synthetic batch matching AST input shape
    x = torch.randn(batch, 1024, 128, device=device)
    y = torch.randint(0, 50, (batch,), device=device)

    # warmup
    model.train()
    for _ in range(3):
        optim.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(input_values=x).logits
                loss = loss_fn(out, y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            out = model(input_values=x).logits
            loss = loss_fn(out, y)
            loss.backward()
            optim.step()
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(n_steps):
        optim.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(input_values=x).logits
                loss = loss_fn(out, y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            out = model(input_values=x).logits
            loss = loss_fn(out, y)
            loss.backward()
            optim.step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n_steps
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"  {dt*1000:.0f} ms/step, peak VRAM {peak:.2f} GB, {batch/dt:.1f} samples/s")


def main():
    print("GPU:", torch.cuda.get_device_name(0))
    print("torch:", torch.__version__)
    print("matmul precision:", torch.get_float32_matmul_precision())
    bench(batch=8, dtype="fp16")
    bench(batch=16, dtype="fp16")
    bench(batch=8, dtype="fp32")


if __name__ == "__main__":
    main()
