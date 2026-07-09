import os
import random
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# Project path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "t5_title_generator")

TRUST_EVAL_FILE = os.path.join(DATA_DIR, "trust_eval.csv")

REPRO_SUMMARY_FILE = os.path.join(OUTPUT_DIR, "reproducibility_results.csv")
REPRO_DETAILS_FILE = os.path.join(OUTPUT_DIR, "reproducibility_detailed_runs.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set random seed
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


# Calculates how often the most common generated title appears.
def calculate_exact_match_rate(titles):
    if not titles:
        return 0.0

    normalized_titles = [title.strip().lower() for title in titles]

    title_counts = Counter(normalized_titles)
    most_common_title, most_common_count = title_counts.most_common(1)[0]

    exact_match_rate = most_common_count / len(normalized_titles)

    return exact_match_rate


# Calculates the percentage of generated-title pairs that are semantically similar.
def calculate_near_duplicate_rate(titles, similarity_model, threshold=0.85):
    if len(titles) < 2:
        return 1.0

    embeddings = similarity_model.encode(titles, convert_to_numpy=True)

    total_pairs = 0
    near_duplicate_pairs = 0

    for i, j in combinations(range(len(titles)), 2):
        title_i_embedding = embeddings[i].reshape(1, -1)
        title_j_embedding = embeddings[j].reshape(1, -1)

        similarity = cosine_similarity(title_i_embedding, title_j_embedding)[0][0]

        total_pairs += 1

        if similarity >= threshold:
            near_duplicate_pairs += 1

    near_duplicate_rate = near_duplicate_pairs / total_pairs

    return near_duplicate_rate


# Converts numerical reproducibility scores into High, Medium, or Low.
def determine_stability(exact_match_rate, near_duplicate_rate):
    if exact_match_rate >= 0.80 or near_duplicate_rate >= 0.90:
        return "High"

    if near_duplicate_rate >= 0.60:
        return "Medium"

    return "Low"


# Runs the reproducibility test for every decoding method
def run_reproducibility_test(trust_eval_df, tokenizer, model, device, similarity_model, runs_per_input=10):
    decoding_methods = [
        "greedy",
        "temperature_0.7",
        "temperature_1.0",
        "temperature_1.3",
        "top_k_10"
    ]

    detailed_rows = []
    summary_rows = []

    for method in decoding_methods:
        print(f"\n====================================")
        print(f"Testing decoding method: {method}")
        print(f"====================================")

        method_exact_rates = []
        method_near_duplicate_rates = []

        for _, row in trust_eval_df.iterrows():
            example_id = row["id"]
            abstract = row["abstract"]
            target_title = row["target_title"]

            generated_titles = []

            print(f"\nInput ID: {example_id}")

            for run_number in range(1, runs_per_input + 1):
                generated_title = generate_title(
                    abstract=abstract,
                    tokenizer=tokenizer,
                    model=model,
                    device=device,
                    decoding_method=method
                )

                generated_titles.append(generated_title)

                detailed_rows.append({
                    "id": example_id,
                    "abstract": abstract,
                    "target_title": target_title,
                    "decoding_method": method,
                    "run_number": run_number,
                    "generated_title": generated_title
                })

            exact_rate = calculate_exact_match_rate(generated_titles)
            near_duplicate_rate = calculate_near_duplicate_rate(
                generated_titles,
                similarity_model=similarity_model,
                threshold=0.85
            )

            method_exact_rates.append(exact_rate)
            method_near_duplicate_rates.append(near_duplicate_rate)

            print(f"Exact-match rate: {exact_rate:.2f}")
            print(f"Near-duplicate rate: {near_duplicate_rate:.2f}")
            print(f"Unique outputs: {len(set(generated_titles))}")

        avg_exact_rate = float(np.mean(method_exact_rates))
        avg_near_duplicate_rate = float(np.mean(method_near_duplicate_rates))

        stability = determine_stability(
            exact_match_rate=avg_exact_rate,
            near_duplicate_rate=avg_near_duplicate_rate
        )

        summary_rows.append({
            "decoding_method": method,
            "exact_match_rate": round(avg_exact_rate, 4),
            "near_duplicate_rate": round(avg_near_duplicate_rate, 4),
            "stability": stability
        })

    detailed_df = pd.DataFrame(detailed_rows)
    summary_df = pd.DataFrame(summary_rows)

    return summary_df, detailed_df

def main():
    print("Starting reproducibility evaluation...")

    set_seed(42)

    trust_eval_df = load_trust_eval_data(TRUST_EVAL_FILE)

    print("\nLoading fine-tuned title generation model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print(f"Using device: {device}")

    print("\nLoading SentenceTransformer similarity model...")

    similarity_model = SentenceTransformer("all-MiniLM-L6-v2")

    summary_df, detailed_df = run_reproducibility_test(
        trust_eval_df=trust_eval_df,
        tokenizer=tokenizer,
        model=model,
        device=device,
        similarity_model=similarity_model,
        runs_per_input=10
    )

    summary_df.to_csv(REPRO_SUMMARY_FILE, index=False)
    detailed_df.to_csv(REPRO_DETAILS_FILE, index=False)

    print("\nReproducibility evaluation complete.")
    print(f"Summary saved to: {REPRO_SUMMARY_FILE}")
    print(f"Detailed runs saved to: {REPRO_DETAILS_FILE}")

    print("\nFinal reproducibility summary:")
    print(summary_df)


if __name__ == "__main__":
    main()