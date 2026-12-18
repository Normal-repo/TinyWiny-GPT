
from pathlib import Path

import torch
import tiktoken
import torch.nn as nn
import torch.nn.functional as F

batch_size = 64 # how many independent sequences will we process in parallel?
block_size = 32# what is the maximum context length for predictions?
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200



with open(Path(__file__).resolve().parent.parent / "training_data" / "train.txt",
          "r", encoding="utf-8") as f:
    text= f.read()



tokenizer = tiktoken.get_encoding("gpt2")
encode = tokenizer.encode
decode = tokenizer.decode
vocab_size = tokenizer.n_vocab

data=torch.tensor(encode(text),dtype=torch.long)
n=int(0.9 * len(data)) #first 90% will be train rest is validation
train=data[:n]
val=data[n:]


device = "cuda" if torch.cuda.is_available() else "cpu"

def get_batch(s):

    if s.lower() == "train":
        data = train
    else:
        data = val
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])

    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        n_dim = 2

        self.token_embedding_table = nn.Embedding(vocab_size, n_dim)
        self.position_embedding_table = nn.Embedding(block_size, n_dim)

        self.lm_head = nn.Linear(n_dim, vocab_size)

    def forward(self, idx, target=None):
        B, T = idx.shape

        token_embeddings = self.token_embedding_table(idx)

        position_embeddings = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )

        x = token_embeddings + position_embeddings

        logits = self.lm_head(x)

        if target is None:
            loss = None
        else:
            B, T, C = logits.shape

            logits = logits.view(B * T, C)
            target = target.view(B * T)

            loss = F.cross_entropy(logits, target)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -block_size:]

            logits, _ = self(idx_cond)

            logits = logits[:, -1, :]

            probs = F.softmax(logits, dim=-1)

            idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, idx_next), dim=1)

        return idx



model = BigramLanguageModel(vocab_size)
m = model.to(device)

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))