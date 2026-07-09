# Trust-Aware AI Title Generator

This project trains and evaluates a T5-based model for generating research-paper titles from abstracts, with an emphasis on trust-related evaluation such as grounding, robustness, and reproducibility.

## What is included in this repository

- `src/`: training, generation, and evaluation scripts
- `requirements.txt`: Python package requirements

## What is intentionally excluded

The following are ignored by Git and are not uploaded by default:

- `data/`: local datasets and evaluation files
- `models/`: trained model weights and tokenizer artifacts
- `outputs/`: generated results, plots, and training checkpoints
- local environment and editor files such as `.venv/` and `.vscode/`

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Expected local directories

These directories are expected to exist locally when you run the scripts:

- `data/`
- `models/`
- `outputs/`

## Main scripts

```text
src/train_model.py
src/generate_titles.py
src/evaluate_grounding.py
src/evaluate_robustness.py
src/evaluate_reproducibility.py
src/improve_trust.py
src/create_dataset.py
```

## Notes

If you want this repository to be publicly shareable, add only sanitized sample data or instructions for how others can recreate the private files locally.
