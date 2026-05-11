import os
import numpy as np
from collections import Counter

DATA_DIR = "EMNLP_dataset"

# Label names
ACT_LABELS = {1: "inform", 2: "question", 3: "directive", 4: "commissive"}

def load_act_sequences(filepath):
    """Load speech act label sequences from file."""
    sequences = []
    with open(filepath, "r") as f:
        for line in f:
            acts = [int(x) for x in line.strip().split()]
            if len(acts) >= 2:  # need at least 2 turns for transitions
                sequences.append(acts)
    return sequences

def compute_transition_matrix(sequences):
    """Compute 4x4 transition probability matrix."""
    # Count transitions: from act i to act j
    counts = np.zeros((4, 4))
    for seq in sequences:
        for i in range(len(seq) - 1):
            from_act = seq[i] - 1   # convert 1-4 to 0-3
            to_act = seq[i+1] - 1
            counts[from_act][to_act] += 1
    
    # Convert to probabilities (each row sums to 1)
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid division by zero
    probs = counts / row_sums
    
    return counts, probs

def compute_entropy(prob_matrix):
    """Compute entropy of each row in transition matrix."""
    entropies = []
    for row in prob_matrix:
        row = row[row > 0]  # remove zeros to avoid log(0)
        h = -np.sum(row * np.log2(row))
        entropies.append(h)
    return entropies

def compute_overall_entropy(prob_matrix, counts):
    """Compute weighted average entropy across all speech acts."""
    row_totals = counts.sum(axis=1)
    weights = row_totals / row_totals.sum()
    entropies = compute_entropy(prob_matrix)
    return np.sum(weights * np.array(entropies))

def find_top_transitions(counts, n=10):
    """Find the most frequent transitions."""
    transitions = []
    for i in range(4):
        for j in range(4):
            transitions.append((ACT_LABELS[i+1], ACT_LABELS[j+1], int(counts[i][j])))
    transitions.sort(key=lambda x: x[2], reverse=True)
    return transitions[:n]

def compute_act_distribution(sequences):
    """Count how often each speech act appears."""
    all_acts = []
    for seq in sequences:
        all_acts.extend(seq)
    counter = Counter(all_acts)
    total = sum(counter.values())
    return {ACT_LABELS[k]: (v, round(v/total*100, 1)) for k, v in sorted(counter.items())}

print("=" * 60)
print("STEP 1: Human Dialogue Baseline Analysis")
print("=" * 60)

# Load data
train_path = os.path.join(DATA_DIR, "train", "dialogues_act_train.txt")
val_path = os.path.join(DATA_DIR, "validation", "dialogues_act_validation.txt")

train_seqs = load_act_sequences(train_path)
val_seqs = load_act_sequences(val_path)
all_seqs = train_seqs + val_seqs

print(f"\nLoaded {len(train_seqs)} train dialogues")
print(f"Loaded {len(val_seqs)} validation dialogues")
print(f"Total: {len(all_seqs)} dialogues")

# Average dialogue length
avg_len = np.mean([len(s) for s in all_seqs])
print(f"Average dialogue length: {avg_len:.1f} turns")

# Speech act distribution
print("\n--- Speech Act Distribution ---")
dist = compute_act_distribution(all_seqs)
for act, (count, pct) in dist.items():
    print(f"  {act:12s}: {count:6d} ({pct}%)")

# Transition matrix
counts, probs = compute_transition_matrix(all_seqs)

print("\n--- Transition Count Matrix ---")
print("(rows = current act, columns = next act)")
header = "              " + "  ".join(f"{ACT_LABELS[j+1]:>11s}" for j in range(4))
print(header)
for i in range(4):
    row = f"  {ACT_LABELS[i+1]:12s}" + "  ".join(f"{int(counts[i][j]):11d}" for j in range(4))
    print(row)

print("\n--- Transition Probability Matrix ---")
print(header)
for i in range(4):
    row = f"  {ACT_LABELS[i+1]:12s}" + "  ".join(f"{probs[i][j]:11.3f}" for j in range(4))
    print(row)

# Entropy
entropies = compute_entropy(probs)
overall_h = compute_overall_entropy(probs, counts)
uniform_h = np.log2(4)  # maximum possible entropy with 4 categories

print("\n--- Entropy per Speech Act ---")
for i in range(4):
    print(f"  {ACT_LABELS[i+1]:12s}: {entropies[i]:.3f} bits")
print(f"\n  Overall weighted entropy: {overall_h:.3f} bits")
print(f"  Uniform baseline entropy: {uniform_h:.3f} bits")
print(f"  Ratio (lower = more structured): {overall_h/uniform_h:.3f}")

# Top transitions
print("\n--- Top 10 Most Frequent Transitions ---")
top = find_top_transitions(counts)
for rank, (from_act, to_act, count) in enumerate(top, 1):
    print(f"  {rank:2d}. {from_act} -> {to_act}: {count}")

# Save results for later use
np.save("human_transition_counts.npy", counts)
np.save("human_transition_probs.npy", probs)
print("\nResults saved to human_transition_counts.npy and human_transition_probs.npy")
print("\nStep 1 complete!")