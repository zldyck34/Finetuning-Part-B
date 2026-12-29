# Adapter strength and audio temperature

After fine-tuning, these experiments asked how strongly to apply the LoRA adapter. The answer: 0.65 overall and 0.4 for the audio layers (called `dep040` in the scripts), with audio temperature 0.6.

| Folder | Question | Start with |
|---|---|---|
| `global_strength/` | One strength for the whole adapter | `make_scaled_adapter.py`, `run_scale_lane.sh`, `plot_scale_curve.py` |
| `strength_per_layer_group/` | A different strength for text and audio layers | `adapter_anatomy.py`, `part_round.py` |
| `audio_temperature/` | How random the generated voice should be | `temp_test.sh`, `combo_prep.sh`, `eval_combo.sh` |
| `scoring/` | Shared code that generates speech and scores it | `fast_suite.py`, `eval_par.py`, `evaluation.py` |

These scripts are a record of what the team ran on its GPU cluster. They expect all of these files together in `~/sarvam_v7/lora_finetuning/cluster/`, and they call a few helpers that were not in the submission (`export_for_suite.py`, `asr_mx.py`, `dns_dirs.py`, `fs_run.sh`), so they will not run from this repo as it is. Keys are asked for at hidden prompts; none are stored here.
