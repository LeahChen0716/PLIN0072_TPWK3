import os
import json
import re
import numpy as np
from collections import Counter

DATA_DIR = "EMNLP_dataset"
LLM_OUTPUT_DIR = "llm_outputs"
OUTPUT_DIR = "classified_outputs"

# Speech act labels
ACT_LABELS = {1: "inform", 2: "question", 3: "directive", 4: "commissive"}


def classify_speech_act(text):
    """
    Rule-based speech act classifier using linguistic cues.
    
    Categories:
    1 = inform (statements, descriptions, explanations)
    2 = question (interrogatives)
    3 = directive (requests, commands, suggestions)
    4 = commissive (promises, offers, agreements to act)
    """
    text_lower = text.lower().strip()
    
    # Remove speaker labels if present
    for prefix in ["person a:", "person b:", "a:", "b:"]:
        if text_lower.startswith(prefix):
            text_lower = text_lower[len(prefix):].strip()
    
    # Question detection (highest priority)
    if text.strip().endswith("?"):
        return 2
    
    question_words = ["who ", "what ", "where ", "when ", "why ", "how ", 
                      "which ", "whose ", "whom ",
                      "do you", "does ", "did you", "can you", "could you",
                      "would you", "will you", "are you", "is it", "is there",
                      "have you", "has ", "shall ", "may i"]
    for qw in question_words:
        if text_lower.startswith(qw):
            return 2
    
    # Commissive detection (promises, agreements, offers)
    commissive_patterns = [
        r"\bi('ll| will)\b", r"\bi('m going to|'m gonna)\b",
        r"^(sure|ok|okay|alright|absolutely|definitely|of course)",
        r"^(i promise|i agree|i accept|count me in)",
        r"\blet me\b", r"\bi can do\b", r"\bi'd love to\b",
        r"^(deal|done|you got it|no problem|sounds good|sounds great)",
        r"^(yes|yeah|yep|yup),?\s*(i|we|that|it|sure|of course)",
        r"\bi would be happy to\b", r"\bi'll be there\b"
    ]
    for pattern in commissive_patterns:
        if re.search(pattern, text_lower):
            # Check it's not actually a question
            if not text.strip().endswith("?"):
                return 4
    
    # Directive detection (requests, commands, suggestions)
    directive_patterns = [
        r"^(please|pls)\b", r"^(let's|let us)\b",
        r"^(go|come|take|give|bring|put|make|get|try|stop|wait|look|listen|watch)\b",
        r"^(don't|do not|never)\b",
        r"\bshould\b", r"\byou (need|must|have to|ought to)\b",
        r"^(i (suggest|recommend|advise|insist|propose))\b",
        r"\bwhy don't (you|we)\b", r"\bhow about\b",
        r"^(tell me|show me|help me)\b",
        r"\byou('d| would) better\b",
        r"^(remember to|make sure|be sure to)\b"
    ]
    for pattern in directive_patterns:
        if re.search(pattern, text_lower):
            return 3
    
    # Default: inform
    return 1


def validate_classifier(data_dir):
    """
    Validate classifier against DailyDialog native labels.
    This directly addresses Teacher Comment 2.
    """
    print("\n--- Classifier Validation (Comment 2) ---")
    
    # Load validation set
    val_dial_path = os.path.join(data_dir, "validation", "dialogues_validation.txt")
    val_act_path = os.path.join(data_dir, "validation", "dialogues_act_validation.txt")
    
    correct = 0
    total = 0
    confusion = np.zeros((4, 4), dtype=int)  # predicted x actual
    
    with open(val_dial_path, "r") as f_dial, open(val_act_path, "r") as f_act:
        for dial_line, act_line in zip(f_dial, f_act):
            turns = [t.strip() for t in dial_line.strip().split("__eou__") if t.strip()]
            acts = [int(x) for x in act_line.strip().split()]
            
            for turn, true_act in zip(turns, acts):
                pred_act = classify_speech_act(turn)
                total += 1
                if pred_act == true_act:
                    correct += 1
                confusion[pred_act - 1][true_act - 1] += 1
    
    accuracy = correct / total * 100
    print(f"  Validation set size: {total} turns")
    print(f"  Overall accuracy: {accuracy:.1f}%")
    
    # Per-class accuracy
    print(f"\n  Per-class results:")
    print(f"  {'Label':12s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s}")
    
    per_class = {}
    for i in range(4):
        pred_total = confusion[i].sum()
        true_total = confusion[:, i].sum()
        tp = confusion[i][i]
        
        precision = tp / pred_total * 100 if pred_total > 0 else 0
        recall = tp / true_total * 100 if true_total > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        label = ACT_LABELS[i + 1]
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1}
        print(f"  {label:12s} {precision:9.1f}% {recall:9.1f}% {f1:9.1f}%")
    
    # Save validation results
    validation_results = {
        "accuracy": accuracy,
        "total_turns": total,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist()
    }
    
    return validation_results


def classify_llm_responses(input_file, output_file):
    """Classify all LLM responses and save results."""
    with open(input_file, "r") as f:
        data = json.load(f)
    
    act_counter = Counter()
    
    for item in data:
        classified_responses = []
        for response_text in item["generated_responses"]:
            pred_act = classify_speech_act(response_text)
            classified_responses.append({
                "text": response_text,
                "predicted_act": pred_act,
                "predicted_label": ACT_LABELS[pred_act]
            })
            act_counter[pred_act] += 1
        item["classified_responses"] = classified_responses
    
    # Save classified data
    with open(output_file, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    return data, act_counter


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 60)
    print("STEP 3: Speech Act Classification")
    print("=" * 60)
    
    # Step 1: Validate classifier on DailyDialog
    validation = validate_classifier(DATA_DIR)
    
    # Save validation results
    with open(os.path.join(OUTPUT_DIR, "validation_results.json"), "w") as f:
        json.dump(validation, f, indent=2)
    
    # Step 2: Classify LLM responses
    models = ["instruct", "base"]
    
    for model_key in models:
        input_file = os.path.join(LLM_OUTPUT_DIR, f"responses_{model_key}.json")
        output_file = os.path.join(OUTPUT_DIR, f"classified_{model_key}.json")
        
        if not os.path.exists(input_file):
            print(f"\nSkipping {model_key}: {input_file} not found")
            continue
        
        print(f"\n--- Classifying {model_key} model responses ---")
        data, act_counts = classify_llm_responses(input_file, output_file)
        
        total = sum(act_counts.values())
        print(f"  Total responses classified: {total}")
        print(f"  Distribution:")
        for act_id in sorted(act_counts.keys()):
            count = act_counts[act_id]
            pct = count / total * 100
            print(f"    {ACT_LABELS[act_id]:12s}: {count:5d} ({pct:.1f}%)")
        
        print(f"  Saved to {output_file}")
    
    # Summary comparison
    print(f"\n{'=' * 60}")
    print("STEP 3 COMPLETE")
    print(f"{'=' * 60}")
    print(f"\nClassifier validation accuracy: {validation['accuracy']:.1f}%")
    print(f"Files saved in '{OUTPUT_DIR}/'")
    print(f"\nNext: python3 step4_analysis.py")


if __name__ == "__main__":
    main()