"""TinyWiny GPT: standalone checkpoint inference and evaluation.

Install: pip install torch numpy tiktoken
Run:     python scripts/inference.py
         python scripts/inference.py --prompt "Technology has changed the way we live"
         python scripts/inference.py --eval-text training_data/val.txt

Use the same GPT-2 tokenizer as pretraining. This script never trains,
downloads model weights, or modifies the checkpoint.
"""
import argparse
import math
import re
import time
from pathlib import Path

import numpy as np
import tiktoken
import torch
from torch import nn
from torch.nn import functional as F


class Head(nn.Module):
    def __init__(self, n_embed, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        t = x.size(1)
        k, q, v = self.key(x), self.query(x), self.value(x)
        weights = (q @ k.transpose(-2, -1)) * k.size(-1) ** -0.5
        weights = weights.masked_fill(self.tril[:t, :t] == 0, float("-inf"))
        weights = self.dropout(F.softmax(weights, dim=-1))
        return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embed, n_heads, head_size, block_size):
        super().__init__()
        # Names match the original checkpoint (head, not heads).
        self.head = nn.ModuleList(
            [Head(n_embed, head_size, block_size) for _ in range(n_heads)]
        )
        self.proj = nn.Linear(head_size * n_heads, n_embed)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        return self.dropout(self.proj(torch.cat([h(x) for h in self.head], dim=-1)))


class FeedForward(nn.Module):
    def __init__(self, n_embed, ff_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, ff_size),
            nn.ReLU(),  # Original notebook uses ReLU, not GELU.
            nn.Linear(ff_size, n_embed),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embed, n_heads, head_size, block_size, ff_size):
        super().__init__()
        self.sa = MultiHeadAttention(n_embed, n_heads, head_size, block_size)
        self.ff = FeedForward(n_embed, ff_size)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        return x + self.ff(self.ln2(x))


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, n_embed, block_size, n_heads,
                 n_layers, head_size, ff_size):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(*[
            Block(n_embed, n_heads, head_size, block_size, ff_size)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None, last_only=False):
        t = idx.size(1)
        x = self.token_embedding_table(idx)
        x = x + self.position_embedding_table(torch.arange(t, device=idx.device))
        x = self.ln_f(self.blocks(x))
        # During generation only the final position needs vocabulary logits.
        logits = self.lm_head(x[:, -1:, :] if last_only else x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                   targets.reshape(-1))
        return logits, loss


def load_model(path, device):
    # Safe loading; no arbitrary pickle objects are needed.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    step = checkpoint.get("iteration", "unknown")
    raw_state = checkpoint.get("model", checkpoint)
    state = {k.removeprefix("module."): v for k, v in raw_state.items()}
    vocab_size, n_embed = state["token_embedding_table.weight"].shape
    block_size = state["position_embedding_table.weight"].size(0)
    layers = {int(m.group(1)) for k in state
              if (m := re.match(r"blocks\.(\d+)\.", k))}
    heads = {int(m.group(1)) for k in state
             if (m := re.match(r"blocks\.0\.sa\.head\.(\d+)\.", k))}
    if not layers or not heads:
        raise ValueError("Checkpoint does not match the original GPT architecture.")
    if layers != set(range(len(layers))) or heads != set(range(len(heads))):
        raise ValueError("Checkpoint has non-contiguous layer/head indices.")
    config = dict(
        vocab_size=vocab_size, n_embed=n_embed, block_size=block_size,
        n_heads=len(heads), n_layers=len(layers),
        head_size=state["blocks.0.sa.head.0.key.weight"].size(0),
        ff_size=state["blocks.0.ff.net.0.weight"].size(0),
    )
    model = GPTLanguageModel(**config)
    # Strict loading rejects missing or incompatible weights.
    model.load_state_dict(state, strict=True)
    del checkpoint, raw_state, state
    model.to(device).eval()
    print(f"Checkpoint: {path.name}")
    print(f"Saved iteration: {step}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Context: {block_size} | Embedding: {n_embed} | "
          f"Layers: {len(layers)} | Heads: {len(heads)}")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(device)})"
                                  if device.type == "cuda" else ""))
    return model


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def generate_text(model, tokenizer, prompt, max_new_tokens=100,
                  temperature=0.7, top_k=40, repetition_penalty=1.1):
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode_ordinary(prompt)
    if not prompt_ids:
        raise ValueError("Enter a non-empty prompt.")
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = []
    stop_reason = "token limit"
    sync(device)
    start = time.perf_counter()
    for _ in range(max_new_tokens):
        context = idx[:, -model.block_size:]
        logits, _ = model(context, last_only=True)
        logits = logits[:, -1, :].float()
        # Vectorized repetition penalty, without per-token GPU synchronization.
        seen = context[0].unique()
        scores = logits[:, seen]
        logits[:, seen] = torch.where(scores < 0, scores * repetition_penalty,
                                      scores / repetition_penalty)
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k > 0:
                values = logits.topk(min(top_k, logits.size(-1))).values
                logits = logits.masked_fill(logits < values[:, -1:], float("-inf"))
            next_id = torch.multinomial(logits.softmax(dim=-1), 1)
        token = next_id.item()
        if token == tokenizer.eot_token:
            stop_reason = "end-of-text"
            break
        generated.append(token)
        idx = torch.cat((idx, next_id), dim=1)
    sync(device)
    elapsed = time.perf_counter() - start
    # Decode together to handle multi-byte characters and prompt boundaries.
    output = tokenizer.decode(prompt_ids + generated)
    print("\n" + output)
    print(f"\nGenerated tokens: {len(generated)} | Time: {elapsed:.2f} s | "
          f"Speed: {len(generated) / max(elapsed, 1e-9):.2f} tokens/s "
          f"| Stopped: {stop_reason}")
    return output


@torch.inference_mode()
def predict_next_token(model, tokenizer, prompt, k=5):
    device = next(model.parameters()).device
    ids = tokenizer.encode_ordinary(prompt)[-model.block_size:]
    if not ids:
        return
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits, _ = model(x, last_only=True)
    probs = logits[0, -1].float().softmax(dim=-1)
    values, indices = probs.topk(min(k, probs.numel()))
    print("\nNext-token probabilities (unfiltered):")
    for p, token in zip(values.tolist(), indices.tolist()):
        print(f"  {tokenizer.decode([token])!r:24} {p * 100:7.3f}%")


@torch.inference_mode()
def evaluate_binary(model, path, batches=8, batch_size=2, seed=42):
    """Estimate next-token cross-entropy on uint16 GPT-2 token data."""
    data = np.memmap(path, dtype=np.uint16, mode="r")
    t = model.block_size
    if len(data) <= t:
        raise ValueError(f"{path} must contain more than {t} tokens.")
    rng = np.random.default_rng(seed)
    device = next(model.parameters()).device
    total_loss, count = 0.0, 0
    for _ in range(batches):
        starts = rng.integers(0, len(data) - t, size=batch_size)
        windows = np.stack([data[i:i+t+1] for i in starts]).astype(np.int64)
        x = torch.from_numpy(windows[:, :-1].copy()).to(device)
        y = torch.from_numpy(windows[:, 1:].copy()).to(device)
        logits, _ = model(x)
        total_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                      y.reshape(-1), reduction="sum").item()
        count += y.numel()
    return total_loss / count, count


@torch.inference_mode()
def evaluate_text(model, tokenizer, text):
    """Score provided text using shifted targets; not a validation benchmark."""
    ids = tokenizer.encode_ordinary(text)
    if len(ids) < 2:
        raise ValueError("Evaluation text must contain at least two tokens.")
    device = next(model.parameters()).device
    t = model.block_size
    total_loss, count = 0.0, 0
    for start in range(0, len(ids) - 1, t):
        chunk = ids[start:start+t+1]
        x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
        logits, _ = model(x)
        total_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                      y.reshape(-1), reduction="sum").item()
        count += y.numel()
    return total_loss / count, count


def show_loss(label, loss, count):
    ppl = math.exp(loss) if loss < 709 else float("inf")
    print(f"{label}: loss {loss:.4f} | perplexity {ppl:.2f} | {count:,} targets")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent.parent / "gpt_153M_201500.pth")
    parser.add_argument("--prompt", help="Generate once instead of interactive mode.")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7, help="0 = greedy decoding")
    parser.add_argument("--top-k", type=int, default=40, help="0 = no top-k filter")
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--train-bin", type=Path)
    parser.add_argument("--val-bin", type=Path, action="append", default=[],
                        help="Repeat for multiple validation files.")
    parser.add_argument("--eval-text", type=Path, help="Optional reference text file.")
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-top", type=int, default=5, help="0 disables next-token probabilities")
    args = parser.parse_args()
    if (args.max_new_tokens <= 0 or args.temperature < 0 or args.top_k < 0
        or args.repetition_penalty <= 0 or args.eval_batches <= 0
        or args.eval_batch_size <= 0 or args.show_top < 0
        or not math.isfinite(args.temperature) or not math.isfinite(args.repetition_penalty)):
        parser.error("Invalid generation or evaluation settings.")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    for path in [args.train_bin, *args.val_bin, args.eval_text]:
        if path is not None and not path.is_file():
            parser.error(f"Evaluation file not found: {path}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable.")
    device = torch.device("cuda:0" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    tokenizer = tiktoken.get_encoding("gpt2")
    model = load_model(args.checkpoint, device)
    if model.token_embedding_table.num_embeddings != tokenizer.n_vocab:
        raise ValueError("Checkpoint vocabulary does not match GPT-2 BPE.")
    print("\nEvaluation (lower loss/perplexity is better):")
    if args.train_bin:
        loss, count = evaluate_binary(model, args.train_bin, args.eval_batches,
                                      args.eval_batch_size, args.seed)
        show_loss("Training sample", loss, count)
    if args.val_bin:
        results = []
        for path in args.val_bin:
            loss, count = evaluate_binary(model, path, args.eval_batches,
                                          args.eval_batch_size, args.seed)
            show_loss(f"Validation ({path.name})", loss, count)
            results.append((loss, count))
        if len(results) > 1:
            # Equal domain weights, as used in the training notebook.
            show_loss("Validation (equal file weights)",
                      sum(loss for loss, _ in results) / len(results),
                      sum(count for _, count in results))
    if args.eval_text or not (args.train_bin or args.val_bin):
        sample = (args.eval_text.read_text(encoding="utf-8") if args.eval_text else
                  "Learning is a continuous process. People develop new skills by "
                  "practising, asking questions, and reflecting on their experiences. "
                  "A computer can help people organize information and solve problems.")
        loss, count = evaluate_text(model, tokenizer, sample)
        show_loss("Reference text (not train/validation loss)", loss, count)
    if not args.val_bin:
        print("No held-out validation file supplied; validation loss not measured.")

    def run(prompt):
        if args.show_top:
            predict_next_token(model, tokenizer, prompt, args.show_top)
        generate_text(model, tokenizer, prompt, args.max_new_tokens,
                      args.temperature, args.top_k, args.repetition_penalty)

    if args.prompt is not None:
        run(args.prompt)
    else:
        print("\nText completion mode. Type exit to quit (not a chatbot).")
        while True:
            try:
                prompt = input("\nPrompt: ")
                if prompt.strip().lower() == "exit":
                    break
                if prompt.strip():
                    run(prompt)
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                break


if __name__ == "__main__":
    main()
