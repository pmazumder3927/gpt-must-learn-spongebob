<p align="center">
  <img src="images/lr.png" width="620" alt="learning rate schedule: linear warmup into cosine decay">
  <br>
  <sub>the lr schedule: linear warmup, then cosine decay (plotted from an early 50-step config)</sub>
</p>

# gpt-must-learn-spongebob

gpt 2 from scratch, trained on spongebob transcripts, because stock gpt-2 turned out to know nothing about spongebob.

- **the whole model, by hand**: attention, mlp, blocks, tied embeddings. same shape as gpt-2 small
- **one speedup per commit**: mixed precision, flash attention, fused adamw, ddp. the git log is the changelog
- **exactly one benchmark**: after training it has to finish "spongebob squarepants" five times

## why

what pretrained gpt-2 does with that prompt (saved output in `play.ipynb`):

> spongebob squarepants, pouches, naturals, tuxedos and various other paraphernalia:

my note in the next cell:

> evidently this boy is not very smart when it comes to spongebob squarepants. this must be fixed immediately.

## quickstart

needs a cuda gpu. there is no requirements file; the imports are `torch` and `tiktoken` (plus `transformers` and `matplotlib` for `play.ipynb`).

```bash
mkdir transcripts     # put spongebob transcript .txt files in here (not included)
# run the first cell of data.ipynb  ->  merged_transcripts.txt
python train.py       # 1000 steps, saves model.pth, prints 5 samples
```

for multi-gpu, `train.py` switches to ddp when `RANK` / `LOCAL_RANK` / `WORLD_SIZE` are set in the environment.

status: no trained checkpoint or generated samples are checked in (`*.pth` is gitignored), so you have to train it to find out if it learned.

## what's in here

| file | what |
| --- | --- |
| `blocks.py` | attention, mlp and the transformer block |
| `model.py` | the gpt module, optimizer param groups, and a `from_pretrained` lifted from nanoGPT |
| `config.py` | model size (block 1024, vocab 50304, 12 / 12 / 768) |
| `data.py` | tiktoken-based batch loader over the merged transcripts |
| `train.py` | training loop: grad accumulation, clipping, lr schedule, ddp, then sampling |
| `play.ipynb` | poking at pretrained gpt-2 weights, and the spongebob incident |

## the speedups, as told by the commit log

| commit | change |
| --- | --- |
| `cf32b41` | mixed precision training (bf16) |
| `ef71fdb` | stop using the gelu approximation |
| `6f5ef86` | flash attention ("-100ms") |
| `8c3b510` | vocab size bumped from 50257 to 50304 ("-4ms") |
| `f68cc9f` | gpt-3 training parameters, gradient clipping |
| `16c0b0b` | learning rate scheduling |
| `cfe0eb7` | fused adamw |
| `42c8752` | gradient accumulation |
| `8154122` | ddp |

the quoted timings are straight from the commit messages.

## credit

based on Andrej Karpathy's [video](https://www.youtube.com/watch?v=l8pRSuU81PU) on reproducing GPT-2.
