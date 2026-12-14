# llm-from-scratch-notes

My notes and code from building a GPT-style language model step by step in
PyTorch, without using any ready-made transformer library.

**Credit:** this follows chapters 2 to 4 of **Sebastian Raschka,
*Build a Large Language Model (From Scratch)*** (Manning, 2024). The order of
the steps and most of the code follow the book's listings. The book's official
code is at [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch).
This repo is my study notebook, not an original design.

## What's inside

One notebook, [`llm_from_scratch.ipynb`](llm_from_scratch.ipynb), that goes:

1. **Text to tokens.** Split a short story into words and punctuation
   (4,690 tokens, 1,130 unique).
2. **Tokens to IDs.** Two hand-written tokenizers; the second one adds
   `<|endoftext|>` and an "unknown word" token.
3. **Byte-pair encoding** with OpenAI's `tiktoken` (the GPT-2 tokenizer).
4. **Data loader.** A sliding window that turns the text into
   (input, next-token target) pairs.
5. **Embeddings.** Token embeddings plus absolute position embeddings.
6. **Attention**, built up in four steps: simple dot-product attention →
   self-attention with trainable weights → causal attention (a token can't
   look ahead) with dropout → multi-head attention.
7. **The GPT model.** Layer norm, GELU, feed-forward block, transformer
   block with shortcut connections, and a GPT-2-sized model (12 layers,
   12 heads, 768-dim embeddings).
8. **Text generation** with greedy decoding.

## Sample output

```
4690                                  <- tokens in the story
1130                                  <- unique tokens (the vocabulary)
[53, 44, 149, 1003, 57, 38, 818, 115, 256, 486, 6, 1002, 115, 500, 435, 392, 6, 908, 585, 1077, 709]
I HAD always thought Jack Gisburn rather a cheap genius -- though a good fellow enough -- so it was no

Parameters: 163,000,320
Hello, I amoyd prone solicit memoir Sven Hatt
```

The last line is the untrained model continuing the prompt "Hello, I am".
Its weights are random, so the output is nonsense. Training comes next in
the book (chapter 5).

## How to run it

Tested with Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab llm_from_scratch.ipynb
```

Then run all cells. The whole notebook takes about 30 seconds on a laptop
CPU. The first run downloads the GPT-2 tokenizer files (a few MB).

`the-verdict.txt` is Edith Wharton's short story *The Verdict* (1908, public
domain), the sample text the book uses.

## Tech stack

Python · PyTorch · tiktoken · Jupyter · matplotlib

## License

[MIT](LICENSE) for my notes. The book's own code is under its own license
(see [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)).
