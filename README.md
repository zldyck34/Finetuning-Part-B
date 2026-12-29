# Fine-tuning, Part B: Hindi to English speech translation

Training code for a model that listens to Hindi and speaks English while the speaker is still talking. **Team 2259** built it for the Sarvam AI problem statement at Inter IIT Tech Meet 15.0 (Top 10).

This is a cleaned copy of the team's final submission, kept by Naman Goyal, a member of the team. The code is the work of the whole team, not of one person.

**Naman's part:** the dataset, the voice cloning and most of the LoRA fine-tuning, before the reinforcement learning stage.

The data side of the project is in two other repos: [voice cloning](https://github.com/zldyck34/Hindi-Voice-Cloning-System) and the [data pipeline](https://github.com/zldyck34/Dataset-Pipeline-Part-A).

## How the model was trained

1. **Make fair training pairs.** Hindi puts the verb last and English puts it early, so the English audio can say a word before the Hindi speaker has. `data_preparation/` lines up the words and adds silence so that this does not happen.
2. **Fine-tune with LoRA.** `lora_finetuning/` trains small add-on weights (rank 64) on top of Sarvam's Hindi to English version of Kyutai's Hibiki-Zero 3B. Its loss counts numbers and names more heavily.
3. **Scale the add-on weights.** `adapter_scaling/` tests how strongly to apply them. The best setting was 0.65 overall and 0.4 for the audio part, with audio temperature 0.6.
4. **Reinforcement learning.** `reinforcement/` uses a GRPO-style method to make the model speak sooner. Rewards cover translation, names and numbers, negations and delay.
5. **Evaluate.** `evaluation/` scores translation, meaning, names and numbers, delay and audio quality.

## Results

1,998 test clips, all scored with the same pipeline.

| Metric | Better | Base model | After LoRA and scaling | After RL (final) |
|---|---|---|---|---|
| chrF++ (translation) | higher | 62.07 | 65.10 | **65.28** |
| Entity precision (names, numbers) | higher | 0.613 | 0.664 | **0.674** |
| Context lag, seconds | lower | 2.300 | 2.851 | **2.082** |
| Long pauses per minute | lower | 3.753 | 2.293 | **1.551** |
| Intent pass rate | higher | 0.317 | **0.434** | 0.407 |
| Negation flip rate | lower | 0.293 | **0.240** | 0.297 |

RL made the model faster but gave back some of the gains in meaning: intent pass rate dropped a little, and negations went back to about the base level.

## Folders

| Folder | What it does |
|---|---|
| `data_preparation/` | Word timing (Montreal Forced Aligner), silence planning, noise augmentation, dataset splits |
| `lora_finetuning/` | LoRA fine-tuning package, configs and tests |
| `adapter_scaling/` | Experiments on adapter strength and audio temperature |
| `reinforcement/` | Reinforcement learning package, scripts and tests |
| `evaluation/` | The full scoring pipeline |

Each folder except `data_preparation/` has its own guide. Training ran on one NVIDIA H100 (80 GB). The scripts expect a Linux GPU machine and access to the team's private data.

Run the tests on any computer, no GPU needed:

```sh
cd lora_finetuning && uv run pytest
cd reinforcement && python -m pytest tests                      # needs torch, moshi and sacrebleu
cd data_preparation/mfa_alignment && uv run pytest
```

In the notes, `v9` and `v2` are the same fine-tuning run; the team renamed it before submitting.

## What is not here

- Model weights and the dataset. The base model's licence and the competition terms limit sharing them.
- Two RL test files that needed samples of the dataset.
- The first version of the fine-tuning package, which `lora_finetuning/` replaces.

## Licence

No licence has been chosen for this code yet, so ask the team before reusing it. The base model, Hibiki-Zero by Kyutai, is CC BY-NC-SA 4.0. See `lora_finetuning/NOTICE.md`.
