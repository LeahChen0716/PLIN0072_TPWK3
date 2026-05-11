import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS_FILE = "analysis_results/full_results.json"
CLASSIFIED_DIR = "classified_outputs"
DATA_DIR = "EMNLP_dataset"
OUTPUT_DIR = "figures"

ACT_NAMES = ["inform", "question", "directive", "commissive"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(RESULTS_FILE, "r") as f:
    results = json.load(f)

h_probs = np.array(results["transition_probs"]["human"])
i_probs = np.array(results["transition_probs"]["instruct"])
b_probs = np.array(results["transition_probs"]["base"])
cond_ent = results["conditional_entropy"]


def plot_heatmaps():
    #Figure 1: Transition matrix heatmaps with horizontal colorbar.
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))

    matrices = [
        (h_probs, "Human (DailyDialog)"),
        (i_probs, "Instruct (LLaMA-3.1-8B)"),
        (b_probs, "Base (LLaMA-3.3-70B)")
    ]

    for ax, (matrix, title) in zip(axes, matrices):
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=0.8, aspect="equal")
        for r in range(4):
            for c in range(4):
                val = matrix[r][c]
                color = "white" if val > 0.4 else "black"
                ax.text(c, r, f"{val:.2f}", ha="center", va="center",
                       fontsize=12, color=color, fontweight="bold")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(["INF", "QUE", "DIR", "COM"], fontsize=11)
        ax.set_yticklabels(["INF", "QUE", "DIR", "COM"], fontsize=11)
        ax.set_xlabel("Next act", fontsize=12)
        if ax == axes[0]:
            ax.set_ylabel("Current act", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")

    cbar = fig.colorbar(im, ax=axes, orientation="horizontal",
                       shrink=0.6, pad=0.12, aspect=40)
    cbar.set_label("Transition probability", fontsize=12)

    plt.savefig(os.path.join(OUTPUT_DIR, "fig1_transition_heatmaps.png"),
                dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, "fig1_transition_heatmaps.pdf"),
                bbox_inches="tight")
    plt.close()
    print("  Saved Figure 1: Transition matrix heatmaps")


def plot_entropy_curves():
    #Figure 2: Conditional entropy curves with uniform baseline.
    fig, ax = plt.subplots(figsize=(7, 5))

    k_values = cond_ent["k_values"]

    ax.plot(k_values, cond_ent["human"], "o-", color="#2c7bb6", linewidth=2.5,
            markersize=8, label="Human", zorder=3)
    ax.plot(k_values, cond_ent["instruct"], "s--", color="#d7191c", linewidth=2.5,
            markersize=8, label="Instruct (LLaMA-3.1-8B)", zorder=3)
    ax.plot(k_values, cond_ent["base"], "^--", color="#fdae61", linewidth=2.5,
            markersize=8, label="Base (LLaMA-3.3-70B)", zorder=3)

    uniform = np.log2(4)
    ax.axhline(y=uniform, color="gray", linestyle=":", linewidth=1.5,
               label=f"Uniform baseline ({uniform:.2f} bits)", zorder=1)

    ax.set_xlabel("Context length k (number of previous turns)", fontsize=12)
    ax.set_ylabel("Conditional entropy H(act_t | previous k turns) [bits]",
                  fontsize=12)
    ax.set_xticks(k_values)
    ax.set_xlim(0.8, 3.2)
    ax.set_ylim(0.9, 2.2)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_title("Conditional entropy as a function of context length",
                fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig2_conditional_entropy.png"),
                dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, "fig2_conditional_entropy.pdf"),
                bbox_inches="tight")
    plt.close()
    print("  Saved Figure 2: Conditional entropy curves")


def plot_kl_per_act():
    #Figure 3: Per-act KL divergence bar chart sorted by magnitude.
    kl_per_act = results["kl_divergence"]["per_act"]

    acts_sorted = sorted(
        kl_per_act.keys(),
        key=lambda x: max(kl_per_act[x]["instruct"], kl_per_act[x]["base"]),
        reverse=True
    )

    instruct_vals = [kl_per_act[a]["instruct"] for a in acts_sorted]
    base_vals = [kl_per_act[a]["base"] for a in acts_sorted]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(acts_sorted))
    width = 0.35

    bars1 = ax.bar(x - width/2, instruct_vals, width,
                   label="Instruct (LLaMA-3.1-8B)",
                   color="#d7191c", alpha=0.85, edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x + width/2, base_vals, width,
                   label="Base (LLaMA-3.3-70B)",
                   color="#fdae61", alpha=0.85, edgecolor="black", linewidth=0.5)

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.002,
                f'{h:.3f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.002,
                f'{h:.3f}', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel("Speech act category", fontsize=12)
    ax.set_ylabel("KL divergence (bits)", fontsize=12)
    ax.set_title("Per-act KL divergence from human distribution",
                fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([a.capitalize() for a in acts_sorted], fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig3_kl_per_act.png"),
                dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, "fig3_kl_per_act.pdf"),
                bbox_inches="tight")
    plt.close()
    print("  Saved Figure 3: Per-act KL divergence")


def plot_act_distribution():
    #Figure 4: Speech act distribution comparison across sources.
    human_acts = []
    for split in ["train", "test"]:
        filepath = os.path.join(DATA_DIR, split, f"dialogues_act_{split}.txt")
        with open(filepath, "r") as f:
            for line in f:
                acts = [int(x) for x in line.strip().split()]
                human_acts.extend(acts)

    human_total = len(human_acts)
    human_dist = [human_acts.count(i+1)/human_total * 100 for i in range(4)]

    def get_llm_dist(filepath):
        with open(filepath, "r") as f:
            data = json.load(f)
        counts = [0, 0, 0, 0]
        total = 0
        for item in data:
            for resp in item["classified_responses"]:
                counts[resp["predicted_act"] - 1] += 1
                total += 1
        return [c/total * 100 for c in counts]

    instruct_dist = get_llm_dist(
        os.path.join(CLASSIFIED_DIR, "classified_instruct.json")
    )
    base_dist = get_llm_dist(
        os.path.join(CLASSIFIED_DIR, "classified_base.json")
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(4)
    width = 0.25

    ax.bar(x - width, human_dist, width, label="Human", color="#2c7bb6",
           alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.bar(x, instruct_dist, width, label="Instruct (LLaMA-3.1-8B)",
           color="#d7191c", alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.bar(x + width, base_dist, width, label="Base (LLaMA-3.3-70B)",
           color="#fdae61", alpha=0.85, edgecolor="black", linewidth=0.5)

    for i, (h, inst, b) in enumerate(zip(human_dist, instruct_dist, base_dist)):
        ax.text(i - width, h + 0.5, f'{h:.1f}%', ha='center', va='bottom',
                fontsize=8)
        ax.text(i, inst + 0.5, f'{inst:.1f}%', ha='center', va='bottom',
                fontsize=8)
        ax.text(i + width, b + 0.5, f'{b:.1f}%', ha='center', va='bottom',
                fontsize=8)

    ax.set_xlabel("Speech act category", fontsize=12)
    ax.set_ylabel("Proportion (%)", fontsize=12)
    ax.set_title("Speech act distribution: Human vs LLM-generated responses",
                fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([a.capitalize() for a in ACT_NAMES], fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig4_act_distribution.png"),
                dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, "fig4_act_distribution.pdf"),
                bbox_inches="tight")
    plt.close()
    print("  Saved Figure 4: Speech act distribution comparison")


def print_tables():
    #Print table data for the report.
    print("\n" + "=" * 60)
    print("TABLE DATA FOR REPORT")
    print("=" * 60)

    ent = results["entropy"]
    print(f"\n--- Table 2: Results Summary ---")
    print(f"{'Metric':<30s} {'Human':>10s} {'Instruct':>10s} {'Base':>10s}")
    print("-" * 62)
    print(f"{'Transition entropy (bits)':<30s} "
          f"{ent['Human']['entropy']:>10.3f} "
          f"{ent['Instruct']['entropy']:>10.3f} "
          f"{ent['Base']['entropy']:>10.3f}")

    kl = results["kl_divergence"]["overall"]
    print(f"{'KL div from human':<30s} {'---':>10s} "
          f"{kl['instruct']:>10.4f} {kl['base']:>10.4f}")

    ce = results["conditional_entropy"]
    drop = ce["drop"]
    print(f"{'Entropy drop k=1->3':<30s} "
          f"{drop['human']:>10.3f} "
          f"{drop['instruct']:>10.3f} "
          f"{drop['base']:>10.3f}")

    print(f"\n--- Table 3: Classifier Validation ---")
    val_file = os.path.join(CLASSIFIED_DIR, "validation_results.json")
    if os.path.exists(val_file):
        with open(val_file, "r") as f:
            val = json.load(f)
        print(f"Overall accuracy: {val['accuracy']:.1f}%")
        print(f"{'Class':<15s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s}")
        print("-" * 47)
        for cls, metrics in val["per_class"].items():
            print(f"{cls:<15s} {metrics['precision']:>9.1f}% "
                  f"{metrics['recall']:>9.1f}% {metrics['f1']:>9.1f}%")


def main():
    print("=" * 60)
    print("STEP 5: Generating Figures and Tables")
    print("=" * 60)

    plot_heatmaps()
    plot_entropy_curves()
    plot_kl_per_act()
    plot_act_distribution()
    print_tables()

    print(f"\n{'=' * 60}")
    print("STEP 5 COMPLETE")
    print(f"{'=' * 60}")
    print(f"\nAll figures saved in '{OUTPUT_DIR}/' (PNG + PDF)")


if __name__ == "__main__":
    main()