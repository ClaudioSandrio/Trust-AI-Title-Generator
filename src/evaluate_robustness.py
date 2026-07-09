import os
import re
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# project path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "t5_title_generator")

TRUST_EVAL_FILE = os.path.join(DATA_DIR, "trust_eval.csv")

PARAPHRASE_FILE = os.path.join(OUTPUT_DIR, "robustness_paraphrases.csv")
ROBUSTNESS_RESULTS_FILE = os.path.join(OUTPUT_DIR, "robustness_results.csv")
ROBUSTNESS_SUMMARY_FILE = os.path.join(OUTPUT_DIR, "robustness_summary.csv")
ROBUSTNESS_EXAMPLES_FILE = os.path.join(OUTPUT_DIR, "robustness_examples.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def create_manual_paraphrases(df):
    paraphrases = []

    for _, row in df.iterrows():
        original = row["abstract"]
        example_id = row["id"]

        paraphrase = light_paraphrase(original)

        if example_id == "EX001":
            paraphrase = (
                "This study develops a domain-informed natural language processing approach "
                "for detecting behavioral health indicators in emergency response narratives. "
                "The method uses expert keyword evidence to support more transparent screening."
            )

        elif example_id == "EX002":
            paraphrase = (
                "This work applies sentence embeddings to first responder reports in order to "
                "recognize substance use and crisis-related language. The system is designed to "
                "support faster review by behavioral health teams."
            )

        elif example_id == "EX015":
            paraphrase = (
                "This paper introduces an active search strategy for selecting informative online "
                "support forum posts for expert annotation. The goal is to reduce labeling effort "
                "while improving mental health signal detection."
            )

        elif example_id == "EX026":
            paraphrase = (
                "This study presents counterfactual explanations for AI screening outputs so that "
                "users can understand how small input changes may affect model decisions."
            )

        elif example_id == "EX036":
            paraphrase = (
                "This paper evaluates whether a generative title model produces consistent explanations "
                "when the same research abstract is rewritten with different wording."
            )

        elif example_id == "EX047":
            paraphrase = (
                "This study investigates privacy-preserving learning for sensitive behavioral health data "
                "by limiting the exposure of personal information during model development."
            )

        elif example_id == "EX058":
            paraphrase = (
                "This work examines prompt-injection risks in large language model systems and proposes "
                "a defense strategy to improve safe human-AI interaction."
            )

        elif example_id == "EX069":
            paraphrase = (
                "This paper uses wearable sensing signals to estimate cognitive load during human-AI "
                "teaming tasks. The approach supports adaptive assistance when users experience higher workload."
            )

        elif example_id == "EX080":
            paraphrase = (
                "This study combines domain knowledge and knowledge graph representations to improve "
                "classification of complex behavioral health narratives."
            )

        elif example_id == "EX091":
            paraphrase = (
                "This paper studies misinformation detection with human-AI collaboration by combining "
                "model predictions with user trust and review behavior."
            )

        elif example_id == "EX102":
            paraphrase = (
                "This work analyzes privacy risks from eye-tracking data collected in virtual reality "
                "settings and explores lightweight protection for sensitive gaze information."
            )

        elif example_id == "EX113":
            paraphrase = (
                "This paper studies how multimodal behavioral signals can improve human-AI teaming by "
                "combining text, sensing data, and interaction patterns."
            )

        elif example_id == "EX114":
            paraphrase = (
                "This study proposes a reinforcement learning approach for adapting AI assistance to "
                "human teammates during collaborative decision-making tasks."
            )

        elif example_id == "EX119":
            paraphrase = (
                "This paper evaluates how different decoding strategies affect the trustworthiness of "
                "generated research titles, including stability, grounding, and robustness."
            )

        elif example_id == "EX120":
            paraphrase = (
                "This work presents a simple text generation experiment that tests whether generated "
                "titles remain consistent and supported when abstracts are rewritten."
            )

        paraphrases.append({
            "id": row["id"],
            "abstract": row["abstract"],
            "paraphrased_abstract": paraphrase,
            "target_title": row["target_title"],
            "domain": row["domain"],
            "keywords": row["keywords"]
        })

    return pd.DataFrame(paraphrases)

# only if an example ID is not manually listed above
def light_paraphrase(text):

    paraphrase = str(text)

    replacements = {
        "This paper presents": "This study introduces",
        "This paper studies": "This work examines",
        "This study presents": "This research introduces",
        "This study investigates": "This work explores",
        "proposes": "introduces",
        "uses": "applies",
        "aims to": "seeks to",
        "improve": "enhance",
        "detect": "identify",
        "analyze": "examine",
        "framework": "approach",
        "method": "technique"
    }

    for old, new in replacements.items():
        paraphrase = paraphrase.replace(old, new)

    return paraphrase


# load data
def load_trust_eval_data(file_path):
    df = pd.read_csv(file_path)

    required_columns = {"id", "abstract", "target_title", "domain", "keywords"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"trust_eval.csv is missing columns: {missing_columns}")

    if df["abstract"].isnull().any():
        raise ValueError("trust_eval.csv contains missing abstracts.")

    return df

# Greedy because robustness should measure sensitivity to paraphrasing, not randomness from sampling.
def generate_title_greedy(abstract,tokenizer,model,device,max_input_length=256,max_output_length=32):
    input_text = "generate title: " + str(abstract)

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=max_input_length,
        truncation=True
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    output_ids = model.generate(
        **inputs,
        max_length=max_output_length,
        do_sample=False
    )

    generated_title = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    )

    return generated_title.strip()

def calculate_cosine_similarity(text_a, text_b, similarity_model):
    embeddings = similarity_model.encode([text_a, text_b], convert_to_numpy=True)

    similarity = cosine_similarity(embeddings[0].reshape(1, -1), embeddings[1].reshape(1, -1))[0][0]

    return float(similarity)

# Labeling
def assign_robustness_label(similarity_score):
    if similarity_score >= 0.85:
        return "Robust"

    if similarity_score >= 0.75:
        return "Borderline"

    return "Not Robust"


def run_robustness_evaluation(paraphrase_df, tokenizer, model, device, similarity_model):
    results = []

    for _, row in paraphrase_df.iterrows():
        example_id = row["id"]

        original_abstract = row["abstract"]
        paraphrased_abstract = row["paraphrased_abstract"]

        print(f"\nEvaluating robustness for {example_id}...")

        original_generated_title = generate_title_greedy(
            abstract=original_abstract,
            tokenizer=tokenizer,
            model=model,
            device=device
        )

        paraphrased_generated_title = generate_title_greedy(
            abstract=paraphrased_abstract,
            tokenizer=tokenizer,
            model=model,
            device=device
        )

        similarity_score = calculate_cosine_similarity(
            original_generated_title,
            paraphrased_generated_title,
            similarity_model
        )

        robustness_label = assign_robustness_label(similarity_score)

        print(f"Original title:    {original_generated_title}")
        print(f"Paraphrased title: {paraphrased_generated_title}")
        print(f"Similarity:        {similarity_score:.4f}")
        print(f"Label:             {robustness_label}")

        results.append({
            "id": example_id,
            "domain": row["domain"],
            "target_title": row["target_title"],
            "original_abstract": original_abstract,
            "paraphrased_abstract": paraphrased_abstract,
            "original_generated_title": original_generated_title,
            "paraphrased_generated_title": paraphrased_generated_title,
            "similarity_metric": "SentenceTransformer cosine similarity",
            "cosine_similarity": round(similarity_score, 4),
            "robustness_label": robustness_label
        })

    return pd.DataFrame(results)


def create_summary(results_df):
    average_similarity = results_df["cosine_similarity"].mean()

    robust_count = (results_df["robustness_label"] == "Robust").sum()
    borderline_count = (results_df["robustness_label"] == "Borderline").sum()
    not_robust_count = (results_df["robustness_label"] == "Not Robust").sum()

    total = len(results_df)

    summary_df = pd.DataFrame([{
        "similarity_metric": "SentenceTransformer cosine similarity",
        "total_examples": total,
        "average_similarity": round(average_similarity, 4),
        "robust_count": robust_count,
        "borderline_count": borderline_count,
        "not_robust_count": not_robust_count,
        "robust_rate": round(robust_count / total, 4),
        "borderline_rate": round(borderline_count / total, 4),
        "not_robust_rate": round(not_robust_count / total, 4)
    }])

    return summary_df


def select_robustness_examples(results_df):
    examples = []

    robust_df = results_df[results_df["robustness_label"] == "Robust"]
    not_robust_df = results_df[results_df["robustness_label"] == "Not Robust"]

    if not robust_df.empty:
        best_robust = robust_df.sort_values("cosine_similarity", ascending=False).iloc[0]
        examples.append(best_robust)

    if not not_robust_df.empty:
        weakest = not_robust_df.sort_values("cosine_similarity", ascending=True).iloc[0]
        examples.append(weakest)
    else:
        weakest = results_df.sort_values("cosine_similarity", ascending=True).iloc[0]
        examples.append(weakest)

    examples_df = pd.DataFrame(examples)

    return examples_df


def main():
    print("Starting robustness evaluation...")

    if not os.path.exists(TRUST_EVAL_FILE):
        raise FileNotFoundError(f"Could not find {TRUST_EVAL_FILE}")

    print("\nLoading trust-evaluation data...")
    trust_eval_df = load_trust_eval_data(TRUST_EVAL_FILE)

    print(f"Loaded trust-evaluation set with {len(trust_eval_df)} examples.")

    print("\nCreating paraphrased abstracts...")
    paraphrase_df = create_manual_paraphrases(trust_eval_df)
    paraphrase_df.to_csv(PARAPHRASE_FILE, index=False)

    print(f"Paraphrase file saved to: {PARAPHRASE_FILE}")
    print("You may manually review this file before using the results in the final report.")

    print("\nLoading fine-tuned title generator...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print(f"Using device: {device}")

    print("\nLoading SentenceTransformer similarity model...")
    similarity_model = SentenceTransformer("all-MiniLM-L6-v2")

    results_df = run_robustness_evaluation(
        paraphrase_df=paraphrase_df,
        tokenizer=tokenizer,
        model=model,
        device=device,
        similarity_model=similarity_model
    )

    summary_df = create_summary(results_df)
    examples_df = select_robustness_examples(results_df)

    results_df.to_csv(ROBUSTNESS_RESULTS_FILE, index=False)
    summary_df.to_csv(ROBUSTNESS_SUMMARY_FILE, index=False)
    examples_df.to_csv(ROBUSTNESS_EXAMPLES_FILE, index=False)

    print("\nRobustness evaluation complete.")
    print(f"Detailed results saved to: {ROBUSTNESS_RESULTS_FILE}")
    print(f"Summary saved to: {ROBUSTNESS_SUMMARY_FILE}")
    print(f"Examples saved to: {ROBUSTNESS_EXAMPLES_FILE}")

    print("\nRobustness summary:")
    print(summary_df)


if __name__ == "__main__":
    main()