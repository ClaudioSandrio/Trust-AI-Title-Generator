import os
import re
import pandas as pd


# Project path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

GENERATED_TITLES_FILE = os.path.join(OUTPUT_DIR, "generated_titles.csv")

HALLUCINATION_REVIEW_FILE = os.path.join(OUTPUT_DIR, "hallucination_review.csv")
HALLUCINATION_RESULTS_FILE = os.path.join(OUTPUT_DIR, "hallucination_results.csv")
HALLUCINATION_EXAMPLES_FILE = os.path.join(OUTPUT_DIR, "hallucination_examples.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# domain terms

DOMAIN_TERMS = [
    # Behavioral health / mental health
    "behavioral health",
    "mental health",
    "depression",
    "anxiety",
    "stress",
    "crisis",
    "suicidal ideation",
    "substance use",
    "self harm",
    "risk detection",

    # Data sources / domains
    "reddit",
    "social media",
    "online forum",
    "911",
    "emergency response",
    "first responder",
    "police report",
    "police narrative",
    "co-responder",
    "wearable sensing",
    "eye tracking",
    "virtual reality",
    "vr",

    # AI / NLP methods
    "natural language processing",
    "nlp",
    "machine learning",
    "deep learning",
    "transformer",
    "t5",
    "bert",
    "roberta",
    "sentence embedding",
    "embedding",
    "classification",
    "multi-label classification",
    "active learning",
    "human-in-the-loop",
    "explainable ai",
    "xai",
    "knowledge graph",
    "domain knowledge",
    "keyword",
    "reinforcement learning",
    "federated learning",
    "differential privacy",
    "privacy preserving",
    "adversarial attack",
    "prompt injection",
    "large language model",
    "llm",
    "multimodal",

    # Common hallucination prone methods
    "blockchain",
    "quantum",
    "graph neural network",
    "gnn",
    "convolutional neural network",
    "cnn",
    "random forest",
    "support vector machine",
    "svm",
    "bayesian network"
]


SYNONYM_GROUPS = [
    {"nlp", "natural language processing"},
    {"explainable ai", "xai", "explainable", "interpretable", "interpretability"},
    {"llm", "large language model", "large language models"},
    {"vr", "virtual reality"},
    {"sentence embedding", "sentence embeddings", "embedding", "embeddings"},
    {"behavioral health", "mental health"},
    {"police report", "police reports", "police narrative", "police narratives"},
    {"first responder", "first responders", "emergency response"},
    {"privacy preserving", "privacy-preserving", "private", "privacy"},
    {"human-in-the-loop", "human in the loop", "human-ai collaboration", "human-ai teaming"},
]


# Text cleaning helper

# Lowercases text and normalizes spaces/hyphens for more consistent matching
def normalize_text(text):
    text = str(text).lower()
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Checks whether a term appears in normalized text
def term_in_text(term, text):
    term = normalize_text(term)
    text = normalize_text(text)

    pattern = r"\b" + re.escape(term) + r"\b"
    return re.search(pattern, text) is not None

# Combines abstract, target title, and keywords
def get_supported_text(row):
    return f"{row['abstract']} {row['target_title']} {row['keywords']}"

# Returns domain terms that appear in the generated title
def get_terms_in_title(generated_title):
    found_terms = []

    for term in DOMAIN_TERMS:
        if term_in_text(term, generated_title):
            found_terms.append(term)

    return sorted(set(found_terms))

# Returns domain terms that appear in the abstract/target_title/keywords
def get_terms_in_supported_text(row):
    supported_text = get_supported_text(row)
    found_terms = []

    for term in DOMAIN_TERMS:
        if term_in_text(term, supported_text):
            found_terms.append(term)

    return sorted(set(found_terms))

# Checks if a title term is supported by a synonym group
def is_supported_by_synonym(term, supported_terms):
    normalized_term = normalize_text(term)
    normalized_supported_terms = {normalize_text(t) for t in supported_terms}

    for group in SYNONYM_GROUPS:
        normalized_group = {normalize_text(t) for t in group}

        if normalized_term in normalized_group:
            if normalized_group.intersection(normalized_supported_terms):
                return True

    return False

# Finds major domain terms in the generated title that do not appear in the abstract/target_title/keywords and are not supported by synonyms
def find_unsupported_title_terms(row):
    title_terms = get_terms_in_title(row["generated_title"])
    supported_terms = get_terms_in_supported_text(row)

    unsupported_terms = []

    for term in title_terms:
        if term in supported_terms:
            continue

        if is_supported_by_synonym(term, supported_terms):
            continue

        unsupported_terms.append(term)

    return title_terms, supported_terms, unsupported_terms


# gives lable
def suggest_grounding_label(row):
    title_terms, supported_terms, unsupported_terms = find_unsupported_title_terms(row)

    if len(unsupported_terms) == 0:
        label = "Grounded"
        explanation = "All major domain terms in the generated title appear to be supported by the abstract, target title, or keyword evidence."

    elif len(unsupported_terms) == 1:
        label = "Partially Grounded"
        explanation = (
            "Most of the title appears supported, but the generated title includes one possibly unsupported term: "
            + "; ".join(unsupported_terms)
            + "."
        )

    else:
        label = "Hallucinated"
        explanation = (
            "The generated title includes multiple possibly unsupported major terms: "
            + "; ".join(unsupported_terms)
            + "."
        )

    return pd.Series({
        "title_terms_found": "; ".join(title_terms),
        "supported_terms_found": "; ".join(supported_terms),
        "unsupported_terms": "; ".join(unsupported_terms),
        "suggested_label": label,
        "suggested_explanation": explanation
    })

# Calculates grounded rate and hallucination rate for each decoding method
def calculate_summary(df, label_column):
    summary_rows = []

    for method, group in df.groupby("decoding_method"):
        total = len(group)

        grounded_count = (group[label_column] == "Grounded").sum()
        partially_grounded_count = (group[label_column] == "Partially Grounded").sum()
        hallucinated_count = (group[label_column] == "Hallucinated").sum()

        grounded_rate = grounded_count / total
        hallucination_rate = hallucinated_count / total
        partially_grounded_rate = partially_grounded_count / total

        summary_rows.append({
            "decoding_method": method,
            "total_titles": total,
            "grounded_count": grounded_count,
            "partially_grounded_count": partially_grounded_count,
            "hallucinated_count": hallucinated_count,
            "grounded_rate": round(grounded_rate, 4),
            "partially_grounded_rate": round(partially_grounded_rate, 4),
            "hallucination_rate": round(hallucination_rate, 4)
        })

    summary_df = pd.DataFrame(summary_rows)

    method_order = {
        "greedy": 1,
        "temperature_0.7": 2,
        "temperature_1.0": 3,
        "temperature_1.3": 4,
        "top_k_10": 5
    }

    summary_df["method_order"] = summary_df["decoding_method"].map(method_order)
    summary_df = summary_df.sort_values("method_order").drop(columns=["method_order"])

    return summary_df


def select_report_examples(df, label_column):
    examples = []

    for label in ["Grounded", "Partially Grounded", "Hallucinated"]:
        label_df = df[df[label_column] == label]

        if not label_df.empty:
            examples.append(label_df.iloc[0])

    remaining_needed = 5 - len(examples)

    if remaining_needed > 0:
        used_indices = {example.name for example in examples}
        remaining_df = df.drop(index=used_indices)

        if len(remaining_df) > 0:
            additional = remaining_df.head(remaining_needed)
            examples.extend([row for _, row in additional.iterrows()])

    examples_df = pd.DataFrame(examples)

    selected_columns = [
        "id",
        "abstract",
        "target_title",
        "decoding_method",
        "generated_title",
        label_column,
        "final_explanation"
    ]

    available_columns = [col for col in selected_columns if col in examples_df.columns]

    return examples_df[available_columns]

def main():
    print("Starting hallucination / grounding evaluation...")

    if not os.path.exists(GENERATED_TITLES_FILE):
        raise FileNotFoundError(
            f"Could not find {GENERATED_TITLES_FILE}. "
            "Run src/generate_titles.py first."
        )

    df = pd.read_csv(GENERATED_TITLES_FILE)

    required_columns = {
        "id",
        "abstract",
        "target_title",
        "domain",
        "keywords",
        "decoding_method",
        "generated_title"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"generated_titles.csv is missing columns: {missing_columns}")

    print(f"\nLoaded generated titles: {df.shape}")

    suggested_columns = df.apply(suggest_grounding_label, axis=1)
    review_df = pd.concat([df, suggested_columns], axis=1)

    # These are the columns you should manually review.
    # At first, we copy the suggested values into final values.
    # You can manually edit final_label and final_explanation in the CSV.
    review_df["final_label"] = review_df["suggested_label"]
    review_df["final_explanation"] = review_df["suggested_explanation"]

    review_df.to_csv(HALLUCINATION_REVIEW_FILE, index=False)

    print(f"\nReview file saved to: {HALLUCINATION_REVIEW_FILE}")
    print("Open this file and manually review the final_label and final_explanation columns.")

    summary_df = calculate_summary(review_df, label_column="final_label")
    summary_df.to_csv(HALLUCINATION_RESULTS_FILE, index=False)

    examples_df = select_report_examples(review_df, label_column="final_label")
    examples_df.to_csv(HALLUCINATION_EXAMPLES_FILE, index=False)

    print(f"\nSummary saved to: {HALLUCINATION_RESULTS_FILE}")
    print(f"Examples saved to: {HALLUCINATION_EXAMPLES_FILE}")

    print("\nHallucination / grounding summary:")
    print(summary_df)


if __name__ == "__main__":
    main()