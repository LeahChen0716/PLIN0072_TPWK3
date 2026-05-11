import os
import json
import numpy as np
from collections import Counter, defaultdict

CLASSIFIED_DIR = "classified_outputs"
DATA_DIR = "EMNLP_dataset"
N_BOOTSTRAP = 1000
ACT_NAMES = ["inform", "question", "directive", "commissive"]


def load_human_sequences(data_dir):
    #Load speech act sequences from DailyDialog train and validation sets.
    sequences = []
    for split in ["train", "validation"]:
        filepath = os.path.join(data_dir, split, f"dialogues_act_{split}.txt")
        with open(filepath, "r") as f:
            for line in f:
                acts = [int(x) for x in line.strip().split()]
                if len(acts) >= 2:
                    sequences.append(acts)
    return sequences


def load_llm_dialogues(classified_file):
    #Load LLM sequences grouped by dialogue index for resampling.
    with open(classified_file, "r") as f:
        data = json.load(f)
    dialogues = defaultdict(list)
    for item in data:
        d_idx = item["dialogue_idx"]
        for resp in item["classified_responses"]:
            seq = item["context_acts"] + [resp["predicted_act"]]
            dialogues[d_idx].append(seq)
    return dialogues


def compute_transition_probs(sequences):
    #Compute 4x4 transition probability matrix. 
    counts = np.zeros((4, 4))
    for seq in sequences:
        for i in range(len(seq) - 1):
            fr, to = seq[i] - 1, seq[i + 1] - 1
            if 0 <= fr < 4 and 0 <= to < 4:
                counts[fr][to] += 1
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return counts / row_sums


def kl_divergence(p, q):
    #Compute KL divergence D_KL(p || q) in bits.
    eps = 1e-10
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)
    p = p / p.sum()
    q = q / q.sum()
    return np.sum(p * np.log2(p / q))


def conditional_entropy(sequences, k):
    #Compute conditional entropy H(act_t | previous k acts).
    context_counts = defaultdict(Counter)
    for seq in sequences:
        for i in range(k, len(seq)):
            context = tuple(seq[i - k:i])
            context_counts[context][seq[i]] += 1
    total, weighted_h = 0, 0.0
    for ctx, next_counts in context_counts.items():
        n = sum(next_counts.values())
        total += n
        probs = np.array([next_counts.get(a, 0) / n for a in range(1, 5)])
        p = probs[probs > 0]
        weighted_h += n * (-np.sum(p * np.log2(p)))
    return weighted_h / total if total > 0 else 0


def bootstrap_model(human_probs, human_flat, llm_dialogues, n_boot):
    #Run bootstrap resampling for one model.
    keys = list(llm_dialogues.keys())
    kl_overall = []
    kl_per_act = {a: [] for a in ACT_NAMES}
    entropy_drops = []

    for _ in range(n_boot):
        sampled_keys = np.random.choice(keys, size=len(keys), replace=True)
        sampled_seqs = []
        for k in sampled_keys:
            sampled_seqs.extend(llm_dialogues[k])

        if len(sampled_seqs) < 10:
            continue

        model_probs = compute_transition_probs(sampled_seqs)
        model_flat = model_probs.flatten()

        kl_overall.append(kl_divergence(human_flat, model_flat))
        for i in range(4):
            kl_per_act[ACT_NAMES[i]].append(
                kl_divergence(human_probs[i], model_probs[i])
            )

        ce1 = conditional_entropy(sampled_seqs, 1)
        ce3 = conditional_entropy(sampled_seqs, 3)
        entropy_drops.append(ce1 - ce3)

    return np.array(kl_overall), kl_per_act, np.array(entropy_drops)


def main():
    print("=" * 60)
    print(f"BOOTSTRAP CONFIDENCE INTERVALS (N={N_BOOTSTRAP})")
    print("=" * 60)

    np.random.seed(42)

    # Load human baseline
    human_seqs = load_human_sequences(DATA_DIR)
    human_probs = compute_transition_probs(human_seqs)
    human_flat = human_probs.flatten()

    # Bootstrap each model
    for model_key in ["instruct", "base"]:
        filepath = os.path.join(CLASSIFIED_DIR, f"classified_{model_key}.json")
        llm_dialogues = load_llm_dialogues(filepath)

        kl_ov, kl_pa, ce_d = bootstrap_model(
            human_probs, human_flat, llm_dialogues, N_BOOTSTRAP
        )

        print(f"\n--- {model_key.upper()} ---")
        print(
            f"  KL overall:  {np.mean(kl_ov):.4f} "
            f"[{np.percentile(kl_ov, 2.5):.4f}, {np.percentile(kl_ov, 97.5):.4f}]"
        )
        for act in ACT_NAMES:
            vals = np.array(kl_pa[act])
            print(
                f"  KL {act:12s}: {np.mean(vals):.4f} "
                f"[{np.percentile(vals, 2.5):.4f}, {np.percentile(vals, 97.5):.4f}]"
            )
        print(
            f"  Entropy drop: {np.mean(ce_d):.4f} "
            f"[{np.percentile(ce_d, 2.5):.4f}, {np.percentile(ce_d, 97.5):.4f}]"
        )

    # Compare instruct vs base
    print(f"\n--- INSTRUCT vs BASE ---")
    i_dialogues = load_llm_dialogues(
        os.path.join(CLASSIFIED_DIR, "classified_instruct.json")
    )
    b_dialogues = load_llm_dialogues(
        os.path.join(CLASSIFIED_DIR, "classified_base.json")
    )
    i_keys = list(i_dialogues.keys())
    b_keys = list(b_dialogues.keys())

    diffs = []
    for _ in range(N_BOOTSTRAP):
        i_seqs = []
        for k in np.random.choice(i_keys, size=len(i_keys), replace=True):
            i_seqs.extend(i_dialogues[k])
        b_seqs = []
        for k in np.random.choice(b_keys, size=len(b_keys), replace=True):
            b_seqs.extend(b_dialogues[k])

        if len(i_seqs) < 10 or len(b_seqs) < 10:
            continue

        kl_i = kl_divergence(human_flat, compute_transition_probs(i_seqs).flatten())
        kl_b = kl_divergence(human_flat, compute_transition_probs(b_seqs).flatten())
        diffs.append(kl_b - kl_i)

    diffs = np.array(diffs)
    print(
        f"  KL(base)-KL(instruct): {np.mean(diffs):.4f} "
        f"[{np.percentile(diffs, 2.5):.4f}, {np.percentile(diffs, 97.5):.4f}]"
    )
    print(f"  Base further from human in {np.mean(diffs > 0) * 100:.1f}% of resamples")

    print(f"\n{'=' * 60}")
    print("BOOTSTRAP COMPLETE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()