# gpt-must-learn-spongebob

gpt 2 from scratch, trained on spongebob transcripts. Based on Andrej Karpathy's [video](https://www.youtube.com/watch?v=l8pRSuU81PU) on reproducing GPT-2, with the speedups (bf16, flash attention, fused adamw, grad accumulation, ddp) added one commit at a time.

The motivation, from `play.ipynb`. Pretrained gpt-2 completing "spongebob squarepants":

> spongebob squarepants, pouches, naturals, tuxedos and various other paraphernalia:

> evidently this boy is not very smart when it comes to spongebob squarepants. this must be fixed immediately.

## running it

Needs a CUDA GPU, `torch` and `tiktoken`. The transcripts aren't included.

```bash
mkdir transcripts     # put transcript .txt files here
# run the first cell of data.ipynb to make merged_transcripts.txt
python train.py       # 1000 steps, saves model.pth, prints 5 completions of "spongebob squarepants"
```

`train.py` switches to DDP when `RANK`, `LOCAL_RANK` and `WORLD_SIZE` are set. No trained weights are checked in.

The lr schedule (warmup, then cosine decay):

<img src="images/lr.png" width="500" alt="learning rate schedule">
