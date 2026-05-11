import os
import json
import numpy as np
from collections import Counter, defaultdict
from scipy.stats import chi2_contingency

DATA_DIR = "EMNLP_dataset"
CLASSIFIED_DIR = "classified_outputs"
OUTPUT_DIR = "analysis_results"

ACT_LABELS = {1: "inform", 2: "question", 3: "directive", 4: "commissive"}
ACT_NAMES = ["inform", "question", "directive", "commissive"]


def load_human_sequences(data_dir):
    """Load speech act sequences from DailyDialog train and validation sets."""
    sequences = []
    for split in ["train", "validation"]:
        filepath = os.path.join(data_dir, split, f"dialogues_act_{split}.txt")
        with open(filepath, "r") as f:
            for line in f:
                acts = [int(x) for x in line.strip().split()]
                if len(acts) >= 2:
                    sequences.append(acts)
    return sequences


def load_llm_sequences(classified_file):
    """
    Load LLM speech act sequences.
    Each context has ground truth acts + predicted act for the generated response.
    """
    with open(classified_file, "r") as f:
        data = json.load(f)
    sequences = []
    for item in data:
        for resp in item["classified_responses"]:
            seq = item["context_acts"] + [resp["predicted_act"]]
            sequences.append(seq)
    return sequences


def compute_transition_matrix(sequences):
    """Compute 4x4 transition count and probability matrices."""
    counts = np.zeros((4, 4))
    for seq in sequences:
        for i in range(len(seq) - 1):
            fr, to = seq[i] - 1, seq[i + 1] - 1
            if 0 <= fr < 4 and 0 <= to < 4:
                counts[fr][to] += 1
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return counts, counts / row_sums


def compute_entropy(prob_row):
    """Compute entropy of a single probability distribution in bits."""
    p = prob_row[prob_row > 0]
    return -np.sum(p * np.log2(p))


def compute_kl_divergence(p, q):
    """Compute KL divergence D_KL(p || q) in bits."""
    eps = 1e-10
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)
    p = p / p.sum()
    q = q / q.sum()
    return np.sum(p * np.log2(p / q))


def compute_conditional_entropy(sequences, k):
    """
    Compute conditional entropy H(act_t | act_{t-1}, ..., act_{t-k}).

    For each k-gram context, compute the entropy of the next act,
    then take the weighted average across all contexts.
    """
    context_counts = defaultdict(Counter)
    for seq in sequences:
        for i in range(k, len(seq)):
            context = tuple(seq[i - k:i])
            context_counts[context][seq[i]] += 1

    total_count = 0
    weighted_entropy = 0.0
    for context, next_counts in context_counts.items():
        n = sum(next_counts.values())
        total_count += n
        probs = np.array([next_counts.get(a, 0) / n for a in range(1, 5)])
        weighted_entropy += n * compute_entropy(probs)

    return weighted_entropy / total_count if total_count > 0 else 0


def print_transition_matrix(probs, name):
    """Pretty-print a transition probability matrix."""
    print(f"\n  {name}:")
    header = "              " + "  ".join(f"{n:>11s}" for n in ACT_NAMES)
    print(header)
    for i in range(4):
        row = f"  {ACT_NAMES[i]:12s}" + "  ".join(
            f"{probs[i][j]:11.3f}" for j in range(4)
        )
        print(row)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("STEP 4: Statistical Analysis")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    human_seqs = load_human_sequences(DATA_DIR)
    instruct_seqs = load_llm_sequences(
        os.path.join(CLASSIFIED_DIR, "classified_instruct.json")
    )
    base_seqs = load_llm_sequences(
        os.path.join(CLASSIFIED_DIR, "classified_base.json")
    )
    print(f"  Human: {len(human_seqs)} dialogues")
    print(f"  Instruct: {len(instruct_seqs)} sequences")
    print(f"  Base: {len(base_seqs)} sequences")

    # 1. Transition Matrices
    print("\n" + "=" * 60)
    print("1. TRANSITION MATRICES")
    print("=" * 60)

    h_counts, h_probs = compute_transition_matrix(human_seqs)
    i_counts, i_probs = compute_transition_matrix(instruct_seqs)
    b_counts, b_probs = compute_transition_matrix(base_seqs)

    print_transition_matrix(h_probs, "Human")
    print_transition_matrix(i_probs, "Instruct (LLaMA-3.1-8B)")
    print_transition_matrix(b_probs, "Base (LLaMA-3.3-70B)")

    # 2. Transition Entropy
    print("\n" + "=" * 60)
    print("2. TRANSITION ENTROPY")
    print("=" * 60)

    uniform_entropy = np.log2(4)
    print(f"\n  {'Source':20s} {'Entropy':>10s} {'vs Uniform':>12s}")
    print(f"  {'-' * 44}")

    entropy_results = {}
    for name, probs, counts in [
        ("Human", h_probs, h_counts),
        ("Instruct", i_probs, i_counts),
        ("Base", b_probs, b_counts),
    ]:
        row_totals = counts.sum(axis=1)
        weights = (
            row_totals / row_totals.sum()
            if row_totals.sum() > 0
            else np.ones(4) / 4
        )
        entropies = [compute_entropy(probs[i]) for i in range(4)]
        overall = np.sum(weights * np.array(entropies))
        ratio = overall / uniform_entropy
        entropy_results[name] = {"entropy": float(overall), "ratio": float(ratio)}
        print(f"  {name:20s} {overall:10.3f} {ratio:12.3f}")
    print(f"  {'Uniform baseline':20s} {uniform_entropy:10.3f} {1.000:12.3f}")

    print(f"\n  Per-act entropy:")
    print(f"  {'Act':12s} {'Human':>8s} {'Instruct':>10s} {'Base':>8s}")
    for i in range(4):
        print(
            f"  {ACT_NAMES[i]:12s} "
            f"{compute_entropy(h_probs[i]):8.3f} "
            f"{compute_entropy(i_probs[i]):10.3f} "
            f"{compute_entropy(b_probs[i]):8.3f}"
        )

    # 3. KL Divergence
    print("\n" + "=" * 60)
    print("3. KL DIVERGENCE (Human || Model)")
    print("=" * 60)

    h_flat = h_probs.flatten()
    i_flat = i_probs.flatten()
    b_flat = b_probs.flatten()

    kl_instruct = compute_kl_divergence(h_flat, i_flat)
    kl_base = compute_kl_divergence(h_flat, b_flat)

    print(f"\n  Human vs Instruct: {kl_instruct:.4f}")
    print(f"  Human vs Base:     {kl_base:.4f}")

    print(f"\n  Per-act KL divergence:")
    print(f"  {'Act':12s} {'vs Instruct':>12s} {'vs Base':>12s}")
    kl_per_act = {}
    for i in range(4):
        ki = compute_kl_divergence(h_probs[i], i_probs[i])
        kb = compute_kl_divergence(h_probs[i], b_probs[i])
        kl_per_act[ACT_NAMES[i]] = {"instruct": float(ki), "base": float(kb)}
        print(f"  {ACT_NAMES[i]:12s} {ki:12.4f} {kb:12.4f}")

    # 4. Chi-Square Tests
    print("\n" + "=" * 60)
    print("4. CHI-SQUARE TESTS")
    print("=" * 60)

    chi2_results = {}
    for name, llm_counts in [("Instruct", i_counts), ("Base", b_counts)]:
        combined = np.stack([h_counts.flatten(), llm_counts.flatten()])
        nonzero = combined.sum(axis=0) > 0
        combined = combined[:, nonzero]
        chi2, p_val, dof, _ = chi2_contingency(combined.reshape(2, -1))
        sig = (
            "***" if p_val < 0.001
            else "**" if p_val < 0.01
            else "*" if p_val < 0.05
            else "n.s."
        )
        print(f"\n  Human vs {name}: chi2={chi2:.2f}, df={dof}, p={p_val:.2e} {sig}")
        chi2_results[name] = {
            "chi2": float(chi2),
            "p_value": float(p_val),
            "dof": int(dof),
        }

    # 5. Conditional Entropy (n-gram analysis)
    print("\n" + "=" * 60)
    print("5. CONDITIONAL ENTROPY H(act_t | previous k turns)")
    print("=" * 60)

    cond_entropy = {"human": [], "instruct": [], "base": []}
    print(f"\n  {'k':>3s} {'Human':>10s} {'Instruct':>10s} {'Base':>10s}")
    print(f"  {'-' * 36}")

    for k in [1, 2, 3]:
        h_ce = compute_conditional_entropy(human_seqs, k)
        i_ce = compute_conditional_entropy(instruct_seqs, k)
        b_ce = compute_conditional_entropy(base_seqs, k)
        cond_entropy["human"].append(float(h_ce))
        cond_entropy["instruct"].append(float(i_ce))
        cond_entropy["base"].append(float(b_ce))
        print(f"  {k:3d} {h_ce:10.3f} {i_ce:10.3f} {b_ce:10.3f}")

    h_drop = cond_entropy["human"][0] - cond_entropy["human"][2]
    i_drop = cond_entropy["instruct"][0] - cond_entropy["instruct"][2]
    b_drop = cond_entropy["base"][0] - cond_entropy["base"][2]

    print(f"\n  Entropy drop k=1 to k=3:")
    print(f"    Human:    {h_drop:.3f} bits")
    print(f"    Instruct: {i_drop:.3f} bits")
    print(f"    Base:     {b_drop:.3f} bits")

    # 6. Key Findings
    print("\n" + "=" * 60)
    print("6. KEY FINDINGS")
    print("=" * 60)

    closer = "Instruct" if kl_instruct < kl_base else "Base"
    print(f"\n  {closer} model is closer to human distribution")
    print(f"  KL: Instruct={kl_instruct:.4f}, Base={kl_base:.4f}")

    max_div = max(
        kl_per_act,
        key=lambda x: max(kl_per_act[x]["instruct"], kl_per_act[x]["base"]),
    )
    print(f"  Largest divergence: {max_div}")

    print(f"\n  Conditional entropy:")
    print(f"    Human drop:    {h_drop:.3f} bits")
    print(f"    Instruct drop: {i_drop:.3f} bits")
    print(f"    Base drop:     {b_drop:.3f} bits")

    # Save all results
    all_results = {
        "transition_probs": {
            "human": h_probs.tolist(),
            "instruct": i_probs.tolist(),
            "base": b_probs.tolist(),
        },
        "entropy": entropy_results,
        "kl_divergence": {
            "overall": {"instruct": float(kl_instruct), "base": float(kl_base)},
            "per_act": kl_per_act,
        },
        "chi_square": chi2_results,
        "conditional_entropy": {
            "k_values": [1, 2, 3],
            "human": cond_entropy["human"],
            "instruct": cond_entropy["instruct"],
            "base": cond_entropy["base"],
            "drop": {
                "human": float(h_drop),
                "instruct": float(i_drop),
                "base": float(b_drop),
            },
        },
    }

    results_file = os.path.join(OUTPUT_DIR, "full_results.json")
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n  Results saved to {results_file}")
    print(f"\n{'=' * 60}")
    print("STEP 4 COMPLETE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()