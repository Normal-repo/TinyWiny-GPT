# TinyWiny GPT — 153M Parameters

A decoder-only Transformer language model implemented and pretrained from scratch in PyTorch. The project explores the complete base-model development workflow: tokenization, causal self-attention, language modelling, multi-GPU training, checkpoint recovery, context-window extension, and autoregressive inference.

**Project status:** Pretraining experiment completed. This is a text-completion model, not an instruction-tuned chatbot.

## Project Highlights

- Approximately **153 million trainable parameters**, initialized from scratch rather than loaded from a pretrained model.
- **201,500 recorded training iterations** in the final checkpoint across local and Kaggle training sessions.
- **871,374,586 tokens** in the final educational training corpus.
- Dual NVIDIA Tesla T4 training with PyTorch DataParallel and FP16 mixed precision.
- Extended the context window from **128 to 256 tokens** while preserving the existing learned weights.
- Standalone inference and evaluation script with configurable sampling, next-token probabilities, cross-entropy loss, perplexity, and generation throughput.

## Model Architecture

| Specification | Value |
| --- | --- |
| Architecture | GPT-style decoder-only Transformer |
| Parameters | ~153M |
| Transformer blocks | 13 |
| Attention heads | 10 |
| Embedding dimension | 720 |
| Head dimension | 72 |
| Feed-forward hidden dimension | 2,880 |
| Context length | 256 tokens (originally 128) |
| Vocabulary size | 50,257 |
| Tokenizer | GPT-2 BPE (tiktoken) |
| Activation | ReLU |
| Normalization | Pre-layer normalization |
| Training objective | Autoregressive next-token prediction |

```mermaid
flowchart TD
    A["Input token IDs (B, T)"] --> B["Token embeddings"]
    A --> C["Learned positional embeddings"]
    B --> D["Add embeddings (B, T, 720)"]
    C --> D
    D --> E["13 Transformer blocks"]
    E --> F["Final layer normalization"]
    F --> G["Language modelling head"]
    G --> H["Next-token logits (B, T, 50,257)"]
    H --> I["Sampling or cross-entropy loss"]
```

Each Transformer block uses causal multi-head self-attention, a feed-forward network, layer normalization, and residual connections. The model predicts the next token using only the preceding context.

## Training Data

The project initially used a local text corpus and later moved to Hugging Face streaming datasets on Kaggle.

| Dataset | Role |
| --- | --- |
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | Early language and storytelling pretraining |
| [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) | Encyclopedic text |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | Educational and general web text |

TinyStories was excluded from the final continued-pretraining phase to focus on general-domain language modelling.

Final dataset sizes reported by the training pipeline:

| Split | Tokens |
| --- | ---: |
| Training corpus | 871,374,586 |
| WikiText validation | 249,750 |
| Held-out FineWeb-Edu validation | 2,000,000 |
| TinyStories validation (separate retention benchmark) | 2,000,000 |

Preprocessing used streaming, batched BPE encoding, end-of-text separators, and memory-mapped `uint16` binary files. Training batches were randomly sampled from these files instead of loading the entire corpus as a PyTorch tensor.

The final corpus size is the number of available token IDs, not a claim that every token was seen during training. The iteration counter was also corrected after interrupted training runs; it is a recorded step count rather than an independently audited count of successful optimizer updates.

## Training and Evaluation

- AdamW optimizer
- Cosine learning-rate annealing
- FP16 automatic mixed precision and gradient scaling
- Gradient clipping
- Single-GPU local development and dual-GPU Kaggle training
- Timestamped, resumable checkpoints

### Selected training results

These values come from recorded training logs, not a new benchmark run. General-domain validation is the equally weighted mean of WikiText and FineWeb-Edu loss.

| Step | Context | Train loss | Validation loss |
| ---: | ---: | ---: | ---: |
| 169,000 | 128 | 4.1495 | 4.0704 |
| 172,000 | 128 | 4.0546 | 3.9823 |
| 176,500 | 256 | 4.2297 | 4.1502 |
| 179,000 | 256 | 3.9065 | 3.8518 |
| 191,500 | 256 | 3.8257 | **3.7468** |
| 197,500 | 256 | 3.8134 | 3.7475 |

The best recorded general-domain validation loss was **3.7468**, corresponding to a perplexity of approximately **42.38**. This is not a confirmed measurement of the final 201,500-step checkpoint. Evaluation used randomly sampled batches; small differences may reflect sampling variability.

### Context-window extension

The original model supported 128-token sequences. To extend it, the learned positional embeddings were copied into the larger table, causal masks were rebuilt, and continued pretraining was performed. A fresh optimizer was initialized because the positional embedding parameter shape had changed.

| Context | Positional embedding initialization | Validation loss |
| ---: | --- | ---: |
| 128 | Original pretrained positions | 3.9563 |
| 512 | Additional positions initialized randomly | 5.7749 |
| 512 | Repeated learned embeddings | 4.5971 |
| 256 | Repeated learned embeddings, before further training | 4.1502 |
| 256 | After 2,500 additional iterations | 3.8518 |

The 512-token experiment was impractical under the available GPU memory budget. A 256-token context provided a more manageable setup. These measurements use different sequence lengths and sampled batches and do not independently establish improved long-distance recall.

## Run Locally

### Requirements

- Python 3.10+
- A compatible PyTorch installation (CUDA-enabled for GPU inference)
- NumPy
- tiktoken

```bash
pip install torch numpy tiktoken
```

### Model checkpoint

Place the final checkpoint, `gpt_153M_201500.pth`, in the project root. The inference script resolves its default checkpoint path relative to the project root. The checkpoint contains the trained model weights and training state; only the model weights are required for inference.

Large checkpoints and datasets should be distributed separately from the Git source code or stored using Git LFS. GitHub rejects regular Git files larger than 100 MB. The local checkpoint (about 1.88 GB) and the two split training files (`training_data/train.part1.txt` and `training_data/train.part2.txt`, about 1.11 GB each) fit within the 2 GB per-file Git LFS limit on Free and Pro plans. The original `training_data/train.txt` is retained locally and ignored by Git. No public checkpoint download is claimed here.

### Interactive text completion

```bash
python scripts/inference.py
```

Enter a prompt and press Enter. Type `exit` to quit.

### Generate a single sample

```bash
python scripts/inference.py --prompt "Artificial intelligence is" --temperature 0.7 --top-k 40 --max-new-tokens 100
```

The script automatically selects CUDA if available, otherwise CPU. It loads the checkpoint strictly, detects the architecture dimensions from the stored tensors, and stops generation at the end-of-text token or the configured token limit.

Use `--device cpu` to force CPU execution or `--temperature 0` for greedy decoding.

### Evaluate the model

To score the available validation text:

```bash
python scripts/inference.py --eval-text training_data/val.txt
```

The script reports:

- Next-token cross-entropy and perplexity
- Top predicted tokens and their probabilities
- Generation time, generated token count, and tokens per second

If no binary datasets are supplied, the script evaluates a short reference passage. That value is explicitly identified as reference-text loss, not training or validation loss.

## Example Output

**Prompt:** Artificial intelligence is

**Generated excerpt from an earlier checkpoint (unedited):**

> Artificial intelligence is the ability to learn and use information from a variety of kinds.

This is an illustrative text-completion sample, not a factual benchmark or a claim about the final checkpoint's output.

## Project Structure

```text
.
├── scripts/
│   ├── bigram.py            # Earlier language modelling implementation
│   └── inference.py         # Standalone generation and evaluation
├── training_data/           # Local text training and validation data
├── Lets_build_GPT.ipynb     # Model development notebook
├── gpt_test.ipynb           # Model experiments
├── attention.svg           # Attention illustration
├── README.md
└── gpt_153M_201500.pth     # Local checkpoint; distribute separately
```

## Limitations

- The model can produce readable sentences and structured prose, but often generates incorrect facts and loses semantic coherence.
- A 256-token context limits long conversations and long-distance recall.
- The model has not undergone supervised instruction fine-tuning or preference alignment.
- Lower language modelling loss does not guarantee factual accuracy or reasoning ability.
- This is an educational research project, not a production-ready AI assistant.

## Lessons Learned

This project involved more than implementing Transformer blocks. It also required managing GPU memory, recovering from accidental dataset overwrites, handling checkpoint serialization and disk-space failures, experimenting with positional embeddings, and optimizing inference to avoid unnecessary GPU synchronization.

The main outcome is hands-on experience building and pretraining a language model end-to-end, understanding the relationship between data, compute, model size, and generation quality.

---

Built by **Normal Singh**.
