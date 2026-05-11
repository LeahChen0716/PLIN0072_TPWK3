import json
import os

ACT = {1: "inform", 2: "question", 3: "directive", 4: "commissive"}

def load_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    base_path = "classified_outputs"
    output_dir = "analysis_results"
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, "sample_candidates.txt")

    lines = []

    for model in ["instruct", "base"]:
        path = os.path.join(base_path, f"classified_{model}.json")
        if not os.path.exists(path):
            msg = f"File not found: {path}"
            print(msg)
            lines.append(msg)
            continue

        data = load_file(path)
        lines.append(f"\n=== {model.upper()} CANDIDATES ===\n")

        count = 0
        for item in data:
            context_acts = item.get("context_acts", [])
            if not context_acts:
                continue

            if context_acts[-1] != 3:  # last context act is directive
                continue

            gt_act = item.get("ground_truth_act")
            gt_text = item.get("ground_truth_text", "").strip()

            for resp in item.get("classified_responses", []):
                pred_act = resp.get("predicted_act")
                pred_text = resp.get("text", "").strip()

                if pred_act in [1, 2]:  # model predicts inform or question
                    count += 1
                    lines.append(f"Candidate {count}")
                    lines.append("-" * 70)
                    lines.append("Context:")
                    for i, turn in enumerate(item.get("context", [])):
                        speaker = "A" if i % 2 == 0 else "B"
                        lines.append(f"{speaker}: {turn}")
                    lines.append("")
                    lines.append(f"Human next turn ({ACT.get(gt_act)}): {gt_text}")
                    lines.append(f"Model next turn ({ACT.get(pred_act)}): {pred_text}")
                    lines.append("")

                    if count >= 10:
                        break

            if count >= 10:
                break

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved candidate samples to: {output_file}")

if __name__ == "__main__":
    main()