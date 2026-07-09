import os
import pandas as pd
import matplotlib.pyplot as plt

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments
)


# Project Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "t5_title_generator")

TRAIN_FILE = os.path.join(DATA_DIR, "train.csv")
VALIDATION_FILE = os.path.join(DATA_DIR, "validation.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# Basic data checking to make sure

def check_dataset(file_path, name):
    """
    Reads a CSV file and prints basic information.
    This helps us catch missing columns or empty values before training.
    """
    df = pd.read_csv(file_path)

    print(f"\n{name} dataset preview:")
    print(df.head())

    print(f"\n{name} dataset shape:")
    print(df.shape)

    print(f"\n{name} missing values:")
    print(df.isnull().sum())

    required_columns = {"id", "abstract", "target_title", "domain", "keywords"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"{name} dataset is missing columns: {missing_columns}")

    if df["abstract"].isnull().any() or df["target_title"].isnull().any():
        raise ValueError(f"{name} dataset contains missing abstracts or titles.")

    return df


# ---------------------------------------------------------
# 3. Preprocessing function
# ---------------------------------------------------------

def preprocess_examples(examples, tokenizer, max_input_length=256, max_target_length=64):
    """
    Converts raw abstract-title pairs into token IDs that T5 can understand.

    Input to T5:
        generate title: <abstract>

    Target output:
        <target_title>
    """

    inputs = ["generate title: " + abstract for abstract in examples["abstract"]]

    targets = examples["target_title"]

    model_inputs = tokenizer(inputs, max_length=max_input_length, truncation=True)

    labels = tokenizer(text_target=targets, max_length=max_target_length, truncation=True)

    model_inputs["labels"] = labels["input_ids"]

    return model_inputs


# ---------------------------------------------------------
# 4. Plot loss curve
# ---------------------------------------------------------

def plot_loss_curve(trainer, output_path):
    """
    Extracts training and validation losses from trainer.state.log_history
    and saves a loss curve image for the final report.
    """

    log_history = trainer.state.log_history

    train_steps = []
    train_losses = []

    eval_steps = []
    eval_losses = []

    for log in log_history:
        if "loss" in log:
            train_steps.append(log["step"])
            train_losses.append(log["loss"])

        if "eval_loss" in log:
            eval_steps.append(log["step"])
            eval_losses.append(log["eval_loss"])

    plt.figure(figsize=(8, 5))

    if train_losses:
        plt.plot(train_steps, train_losses, label="Training Loss")

    if eval_losses:
        plt.plot(eval_steps, eval_losses, label="Validation Loss")

    plt.xlabel("Training Step")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_path)
    plt.close()


# ---------------------------------------------------------
# 5. Main training function
# ---------------------------------------------------------

def main():
    print("Checking datasets...")

    check_dataset(TRAIN_FILE, "Training")
    check_dataset(VALIDATION_FILE, "Validation")

    print("\nLoading dataset with Hugging Face datasets...")

    dataset = load_dataset("csv",
        data_files={
            "train": TRAIN_FILE,
            "validation": VALIDATION_FILE
        }
    )

    print(dataset)

    print("\nLoading tokenizer and model...")

    model_name = "t5-small"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    print("\nTokenizing dataset...")

    tokenized_dataset = dataset.map(
        lambda examples: preprocess_examples(examples, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model
    )

    print("\nSetting up training arguments...")

    training_args = Seq2SeqTrainingArguments(
        output_dir=os.path.join(OUTPUT_DIR, "t5_training_checkpoints"),

        eval_strategy="epoch",
        save_strategy="epoch",

        learning_rate=5e-4,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=10,
        weight_decay=0.01,

        predict_with_generate=True,

        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        logging_steps=5,

        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        report_to="none"
    )

    print("\nCreating trainer...")

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator
    )

    print("\nStarting training...")

    trainer.train()

    print("\nEvaluating final model on validation set...")

    eval_results = trainer.evaluate()
    print(eval_results)

    print("\nSaving trained model...")

    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    print(f"Model saved to: {MODEL_DIR}")

    print("\nSaving loss curve...")

    loss_curve_path = os.path.join(OUTPUT_DIR, "training_loss_curve.png")
    plot_loss_curve(trainer, loss_curve_path)

    print(f"Loss curve saved to: {loss_curve_path}")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()