import os
import random
import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# Project Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "t5_title_generator")

TRUST_EVAL_FILE = os.path.join(DATA_DIR, "trust_eval.csv")
GENERATED_TITLES_FILE = os.path.join(OUTPUT_DIR, "generated_titles.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# Sets random seeds for reproducibility.
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Load trust evaluation data and check if there is any missing columns or content
def load_trust_eval_data(file_path):
    df = pd.read_csv(file_path)

    required_columns = {"id", "abstract", "target_title", "domain", "keywords"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Trust-evaluation file is missing columns: {missing_columns}")

    if df["abstract"].isnull().any():
        raise ValueError("Trust-evaluation file contains missing abstracts.")

    print("\nTrust-evaluation dataset preview:")
    print(df.head())

    print("\nTrust-evaluation dataset shape:")
    print(df.shape)

    return df

# Generate title from one abstract
def generate_title(abstract, tokenizer, model, device, decoding_method, max_input_length=256, max_output_length=32):
    input_text = "generate title: " + str(abstract)

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=max_input_length,
        truncation=True
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    # greedy decoding
    if decoding_method == "greedy":
        output_ids = model.generate(
            **inputs,
            max_length=max_output_length,
            do_sample=False
        )

    # Temperature sampling: 0.7
    elif decoding_method == "temperature_0.7":
        output_ids = model.generate(
            **inputs,
            max_length=max_output_length,
            do_sample=True,
            temperature=0.7,
            top_k=0
        )

    # Temperature sampling: 1.0
    elif decoding_method == "temperature_1.0":
        output_ids = model.generate(
            **inputs,
            max_length=max_output_length,
            do_sample=True,
            temperature=1.0,
            top_k=0
        )

    # Temperature sampling: 1.3
    elif decoding_method == "temperature_1.3":
        output_ids = model.generate(
            **inputs,
            max_length=max_output_length,
            do_sample=True,
            temperature=1.3,
            top_k=0
        )

    # Top-k sampling: k = 10
    elif decoding_method == "top_k_10":
        output_ids = model.generate(
            **inputs,
            max_length=max_output_length,
            do_sample=True,
            top_k=10,
            temperature=1.0
        )

    else:
        raise ValueError(f"Unknown decoding method: {decoding_method}")

    generated_title = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    )

    return generated_title.strip()


# Generate all titles
def generate_all_titles(df, tokenizer, model, device):
    """
    Generates titles for every trust-evaluation abstract using all required
    decoding methods.
    """

    decoding_methods = [
        "greedy",
        "temperature_0.7",
        "temperature_1.0",
        "temperature_1.3",
        "top_k_10"
    ]

    results = []

    for _, row in df.iterrows():
        example_id = row["id"]
        abstract = row["abstract"]
        target_title = row["target_title"]
        domain = row["domain"]
        keywords = row["keywords"]

        print(f"\nGenerating titles for {example_id}...")

        for method in decoding_methods:
            generated_title = generate_title(
                abstract=abstract,
                tokenizer=tokenizer,
                model=model,
                device=device,
                decoding_method=method
            )

            print(f"{method}: {generated_title}")

            results.append({
                "id": example_id,
                "abstract": abstract,
                "target_title": target_title,
                "domain": domain,
                "keywords": keywords,
                "decoding_method": method,
                "generated_title": generated_title
            })

    results_df = pd.DataFrame(results)

    return results_df

def main():
    print("Starting title generation phase...")

    set_seed(42)

    print("\nLoading trust-evaluation data...")
    trust_eval_df = load_trust_eval_data(TRUST_EVAL_FILE)

    print("\nLoading fine-tuned model and tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print(f"\nUsing device: {device}")

    generated_df = generate_all_titles(
        df=trust_eval_df,
        tokenizer=tokenizer,
        model=model,
        device=device
    )

    generated_df.to_csv(GENERATED_TITLES_FILE, index=False)

    print("\nTitle generation complete.")
    print(f"Generated titles saved to: {GENERATED_TITLES_FILE}")
    print(f"Total generated rows: {len(generated_df)}")


if __name__ == "__main__":
    main()