# Offline KLD between runs or packs

The [quality suite](quality-suite.md) scores a pack against its BF16 reference and the
[wikitext KLD gate](quality.md#wikitext-kld) against a llama.cpp KL-divergence base. Neither needs a
stored base when the question is how far two runs of one build, two flags, or two packs of the same
tokenizer diverge from each other: the engine's `score=N` request writes full-vocabulary log-probs for
teacher-forced rows, and two such files compare directly. `tools/offline_kld.py` produces the rows and
compares them.

## Producing rows

`score=N` with `score_top=0` and `--ppl-out FILE` is the scoring mode of
[`ppl_gate.hpp`](../../include/basalt/program/ppl_gate.hpp): the prompt is the stream up to position
`N`, every later token is teacher-forced through the decode path, and each row from `N` on is written
as `int64 pos`, `int32 target`, then `float32 log-prob` for the whole vocabulary.

```sh
python3 tools/offline_kld.py score bin/basalt --model pack.basalt --chunks chunks.json --out rows.bin \
    -- --max-context 8192 --diag-tier-frozen
```

`chunks.json` is a JSON list of token-id lists. Every chunk is one scored sequence in the manner of a
wikitext chunk: its first `--first` ids (default 256) are the prompt and the later ids are scored, so a
512-token chunk gives 255 rows (positions 256 to 510). Flags after `--` go to the engine. A single long
stream can be scored the same way with a request of its own (`score=N` with `N` small); its rows grow
the context position by position.

## Comparing rows

```sh
python3 tools/offline_kld.py compare ref.rows test.rows --vocab 129280
```

- **KLD** of each direction over the full vocabulary from the fp32 log-softmax, summed in double;
  base terms at log-probability -16 or below are skipped (the wikitext gate's convention). Report both
  directions: KLD is not symmetric.
- **top-1 agreement**: rows whose likeliest id is the same (ties to the lower id).
- **PPL** of each file over the rows' targets (the target text is not sampled from the model, so PPL
  can move in either direction while KLD stays positive), the shift in nats per token, and each file's
  target accuracy (its argmax against the scored target).
- Rows must come from the same token stream in the same order; the tool checks the positions and
  refuses mismatched row counts. `--start` and `--count` select a slice (for example the rows of one
  language).

## Determinism and the expert tier

A row is an argmax-independent distribution, but its rounding depends on where each routed expert ran:
a slot on a card and the CPU's copy of an expert differ in the last bits, and the adaptive VRAM tier's
promotions follow the run's history. Two runs of one build with the adaptive tier can therefore differ
by a mean KLD comparable to a small lossy flag, and neither is "the" placement.

- **Comparing a flag, a quantization step or a build:** pin the tier with `--diag-tier-frozen` (and
  `--diag-tier-vram N` / `--diag-tier-ram N` when the placement must be stated). With the tier frozen an
  identical configuration repeats bit for bit (KLD exactly 0), so a non-zero KLD is the change itself.
  The price is speed: the frozen tier makes no bus fetches or promotions.
- **Comparing two packs at their served configuration:** run both as they are served and say so. The
  drift of the adaptive tier is part of what the comparison contains.
- Frozen and adaptive numbers come from different placements; do not subtract one from the other.

## What a cross-pack KLD contains

Packs with the same tokenizer and architecture still differ in more than precision: different
fine-tunes or weight surgery (an abliteration baked into the weights, a dense override), different
expert quantization schemes, different Engram formats. A cross-pack KLD is the sum of those, and a
runtime edit's cost (for example an output-projection edit) has to be measured on its own by toggling
it on one pack. The KLD between two packs is also not a quality verdict against BF16: both packs sit
somewhere around the BF16 reference, and a pack can be closer to the reference while differing more
from another pack.

## Greedy text on the same prompts

A score-row KLD is a distributional check; the same chunk prefixes can also be continued greedily
through the engine's stdin protocol (`GEN N temperature=0 <ids>`, no drafting, no template). Compare
the first divergence and the token match rate over N tokens, and both streams against the corpus
continuation where one exists. Greedy decoding amplifies small logit changes: a mean KLD far below a
flag's effect can still flip a token early and diverge from there, so report the common-prefix length
and the match rate together, not the first divergence alone.
