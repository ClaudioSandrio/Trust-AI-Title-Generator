import os
import re
import pandas as pd

# Project Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

GENERATED_TITLES_FILE = os.path.join(OUTPUT_DIR, "generated_titles.csv")
HALLUCINATION_RESULTS_FILE = os.path.join(OUTPUT_DIR, "hallucination_results.csv")

IMPROVEMENT_DETAILS_FILE = os.path.join(OUTPUT_DIR, "before_after_improvement.csv")
IMPROVEMENT_SUMMARY_FILE = os.path.join(OUTPUT_DIR, "trust_improvement_summary.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# Domain terms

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
    "sentence embeddings",
    "embedding",
    "embeddings",
    "classification",
    "multi-label classification",
    "active learning",
    "human-in-the-loop",
    "human ai",
    "human-ai",
    "explainable ai",
    "xai",
    "explainable",
    "interpretable",
    "interpretability",
    "knowledge graph",
    "domain knowledge",
    "keyword",
    "reinforcement learning",
    "federated learning",
    "differential privacy",
    "privacy preserving",
    "privacy-preserving",
    "adversarial attack",
    "prompt injection",
    "large language model",
    "large language models",
    "llm",
    "multimodal",

    # Hallucination unsupported methods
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
    {"human-in-the-loop", "human in the loop", "human-ai collaboration", "human-ai teaming", "human ai"},
]

def normalize_text(text):
    text = str(text).lower()
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def term_in_text(term, text):
    term = normalize_text(term)
    text = normalize_text(text)

    pattern = r"\b" + re.escape(term) + r"\b"
    return re.search(pattern, text) is not None


def get_supported_text(row):
    return f"{row['abstract']} {row['target_title']} {row['keywords']}"


def find_terms(text):
    found = []

    for term in DOMAIN_TERMS:
        if term_in_text(term, text):
            found.append(term)

    return sorted(set(found))


def is_supported_by_synonym(term, supported_terms):
    normalized_term = normalize_text(term)
    normalized_supported_terms = {normalize_text(t) for t in supported_terms}

    for group in SYNONYM_GROUPS:
        normalized_group = {normalize_text(t) for t in group}

        if normalized_term in normalized_group:
            if normalized_group.intersection(normalized_supported_terms):
                return True

    return False


def find_unsupported_terms(row):
    title_terms = find_terms(row["generated_title"])
    supported_terms = find_terms(get_supported_text(row))

    unsupported_terms = []

    for term in title_terms:
        if term in supported_terms:
            continue

        if is_supported_by_synonym(term, supported_terms):
            continue

        unsupported_terms.append(term)

    return title_terms, supported_terms, unsupported_terms

# Instead of accepting every generated title, this method will flag title that has no supported domain terms
def apply_unsupported_keyword_filter(df):
    rows = []

    for _, row in df.iterrows():
        title_terms, supported_terms, unsupported_terms = find_unsupported_terms(row)

        if len(unsupported_terms) == 0:
            after_status = "Accepted"
            after_decision = "No unsupported domain terms were detected."
            flagged_for_review = False
        else:
            after_status = "Flagged for Review"
            after_decision = (
                "Generated title contains unsupported term(s): "
                + "; ".join(unsupported_terms)
            )
            flagged_for_review = True

        rows.append({
            "id": row["id"],
            "decoding_method": row["decoding_method"],
            "abstract": row["abstract"],
            "target_title": row["target_title"],
            "generated_title": row["generated_title"],
            "title_terms_found": "; ".join(title_terms),
            "supported_terms_found": "; ".join(supported_terms),
            "unsupported_terms": "; ".join(unsupported_terms),
            "before_status": "Accepted",
            "after_status": after_status,
            "flagged_for_review": flagged_for_review,
            "after_decision": after_decision
        })

    return pd.DataFrame(rows)


# Create summary before and after comparison
def create_improvement_summary(improvement_df):
    total_titles = len(improvement_df)

    before_accepted_count = total_titles
    after_accepted_count = (improvement_df["after_status"] == "Accepted").sum()
    after_flagged_count = (improvement_df["after_status"] == "Flagged for Review").sum()

    summary_rows = []

    summary_rows.append({
        "metric": "total_generated_titles",
        "before_improvement": total_titles,
        "after_improvement": total_titles,
        "interpretation": "The same generated-title set was evaluated before and after filtering."
    })

    summary_rows.append({
        "metric": "accepted_without_filter",
        "before_improvement": before_accepted_count,
        "after_improvement": after_accepted_count,
        "interpretation": "Before filtering, all generated titles were accepted directly. After filtering, only titles without unsupported domain terms were accepted."
    })

    summary_rows.append({
        "metric": "flagged_for_review",
        "before_improvement": 0,
        "after_improvement": after_flagged_count,
        "interpretation": "The filter flags generated titles that contain potentially unsupported methods, datasets, or domain terms."
    })

    summary_rows.append({
        "metric": "accepted_rate",
        "before_improvement": round(before_accepted_count / total_titles, 4),
        "after_improvement": round(after_accepted_count / total_titles, 4),
        "interpretation": "A lower accepted rate after filtering means the system became more conservative."
    })

    summary_rows.append({
        "metric": "review_flag_rate",
        "before_improvement": 0.0,
        "after_improvement": round(after_flagged_count / total_titles, 4),
        "interpretation": "This measures how often the post-processing filter requested human review."
    })

    return pd.DataFrame(summary_rows)


# Creates before-and-after comparison by decoding method.
def create_method_summary(improvement_df):
    rows = []

    for method, group in improvement_df.groupby("decoding_method"):
        total = len(group)
        accepted = (group["after_status"] == "Accepted").sum()
        flagged = (group["after_status"] == "Flagged for Review").sum()

        rows.append({
            "decoding_method": method,
            "total_titles": total,
            "before_accepted": total,
            "after_accepted": accepted,
            "after_flagged_for_review": flagged,
            "after_accepted_rate": round(accepted / total, 4),
            "after_review_flag_rate": round(flagged / total, 4)
        })

    method_df = pd.DataFrame(rows)

    method_order = {
        "greedy": 1,
        "temperature_0.7": 2,
        "temperature_1.0": 3,
        "temperature_1.3": 4,
        "top_k_10": 5
    }

    method_df["method_order"] = method_df["decoding_method"].map(method_order)
    method_df = method_df.sort_values("method_order").drop(columns=["method_order"])

    return method_df


def main():
    print("Starting trustworthiness improvement phase...")

    if not os.path.exists(GENERATED_TITLES_FILE):
        raise FileNotFoundError(
            f"Could not find {GENERATED_TITLES_FILE}. "
            "Run src/generate_titles.py first."
        )

    generated_df = pd.read_csv(GENERATED_TITLES_FILE)

    required_columns = {
        "id",
        "abstract",
        "target_title",
        "domain",
        "keywords",
        "decoding_method",
        "generated_title"
    }

    missing_columns = required_columns - set(generated_df.columns)

    if missing_columns:
        raise ValueError(f"generated_titles.csv is missing columns: {missing_columns}")

    improvement_df = apply_unsupported_keyword_filter(generated_df)

    overall_summary_df = create_improvement_summary(improvement_df)
    method_summary_df = create_method_summary(improvement_df)

    # Save detailed before/after comparison.
    improvement_df.to_csv(IMPROVEMENT_DETAILS_FILE, index=False)

    # Save one summary file with two sections.
    with open(IMPROVEMENT_SUMMARY_FILE, "w", encoding="utf-8") as file:
        file.write("Overall Before-and-After Comparison\n")
        overall_summary_df.to_csv(file, index=False)

        file.write("\n\nBefore-and-After Comparison by Decoding Method\n")
        method_summary_df.to_csv(file, index=False)

    print("\nTrustworthiness improvement phase complete.")
    print(f"Detailed before/after comparison saved to: {IMPROVEMENT_DETAILS_FILE}")
    print(f"Summary saved to: {IMPROVEMENT_SUMMARY_FILE}")

    print("\nOverall before-and-after comparison:")
    print(overall_summary_df)

    print("\nBefore-and-after comparison by decoding method:")
    print(method_summary_df)

    flagged_df = improvement_df[improvement_df["flagged_for_review"] == True]

    if flagged_df.empty:
        print("\nNo generated titles were flagged by the unsupported-keyword filter.")
        print("This is consistent with the hallucination test showing a 0.0 hallucination rate.")
    else:
        print("\nFlagged examples:")
        print(flagged_df[["id", "decoding_method", "generated_title", "unsupported_terms"]])


if __name__ == "__main__":
    main()