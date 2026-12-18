# Qwen4-35B-A3B vs the Fable-5-Coder fine-tune

On 34 agentic Python coding exercises, the base **Qwen4-35B-A3B solved 34/34**. The community LoRA fine-tune [Rumiii/Qwen4-35B-A3B-Fable-5-Coder](https://huggingface.co/Rumiii/Qwen4-35B-A3B-Fable-5-Coder) **solved 17/34**. The fine-tune never solved an exercise the base model missed.

![Base 34/34 vs fine-tune 17/34](chart.png)

| Model | Passed (of 34) | Avg time / exercise | Avg turns | Hit 40-turn limit | Disallowed commands tried |
|---|---|---|---|---|---|
| Qwen4-35B-A3B (base) | **34** | 62 s | 8.7 | 0 | 0 |
| Fable-5-Coder fine-tune | 17 | 88 s | 27.5 | 16 | 31 |

16 of the fine-tune's 17 failures used all 40 turns without converging. The 17th (zebra-puzzle) hit the 20-minute timeout. Per-exercise results are in [`results/`](results/).

## Setup

- **Hardware:** one RTX 5060 Ti 16 GB, 94 GB RAM, inference with the Basalt engine (NVFP4 experts).
- **Fine-tune:** rank-16 LoRA, 1 epoch, on about 12.5k rows of coding-agent traces. Its model card publishes no benchmarks.
- **Same weights except the LoRA:** [`fable_patch.py`](fable_patch.py) re-quantizes only the tensors the LoRA targets and splices them into a copy of the base model's calibrated pack. 312 tensors changed; every other byte, experts included, is identical. The script aborts if any non-target tensor changes.
- **Benchmark:** the Python exercises of [Aider's polyglot benchmark](https://github.com/Aider-AI/polyglot-benchmark), run through Claude Code pointed at the local server ([`claude-qwen4`](claude-qwen4)). The model sees the instructions, stub and tests, may run the tests, and has 40 turns and 20 minutes. Only `Read`, `Edit`, `Write`, `Glob`, `Grep` and `python3`/`ls`/`cat` commands are allowed.
- **Grading:** the original test file is copied back and rerun, so editing tests can't help. The grader was checked first: stubs fail and reference solutions pass.

Rerun: `git clone https://github.com/Aider-AI/polyglot-benchmark && ./run.sh <model-alias>`.

## Caveats

- One run per model at default temperature. A gap of a few exercises would be noise; 17 with one consistent failure mode is not.
- 34/34 suggests the public Exercism exercises may be in the base model's training data. That inflates both scores but doesn't explain the gap.
- The fine-tune ran through the splice above, not cross-checked in a second inference engine.
- One harness (Claude Code), one language (Python).
