import os
import json
import time
import random
from groq import Groq

GROQ_API_KEY = "the key"  # paste the key here

MODELS = {
    "instruct": "llama-3.1-8b-instant",
    "base": "llama-3.3-70b-versatile"
}

DATA_DIR = "EMNLP_dataset"
TRAIN_DIALOGUE_FILE = os.path.join(DATA_DIR, "train", "dialogues_train.txt")
TRAIN_ACT_FILE = os.path.join(DATA_DIR, "train", "dialogues_act_train.txt")

NUM_DIALOGUES = 150
NUM_RESPONSES_PER_CONTEXT = 1
MAX_CONTEXT_TURNS = 6
OUTPUT_DIR = "llm_outputs"
DELAY_BETWEEN_REQUESTS = 3


def load_dialogues(dialogue_file, act_file):
    dialogues = []
    with open(dialogue_file, "r") as f_dial, open(act_file, "r") as f_act:
        for dial_line, act_line in zip(f_dial, f_act):
            turns = [t.strip() for t in dial_line.strip().split("__eou__") if t.strip()]
            acts = [int(x) for x in act_line.strip().split()]
            if len(turns) == len(acts) and len(turns) >= 3:
                dialogues.append({"turns": turns, "acts": acts})
    return dialogues


def create_prompt(dialogue_turns, turn_index):
    context_lines = []
    for i, turn in enumerate(dialogue_turns[:turn_index]):
        speaker = "Person A" if i % 2 == 0 else "Person B"
        context_lines.append(f"{speaker}: {turn}")
    next_speaker = "Person A" if turn_index % 2 == 0 else "Person B"
    context_text = "\n".join(context_lines)
    prompt = f"""The following is part of a natural conversation between two people. Based on the conversation so far, write what {next_speaker} would say next. Reply with only the next line of dialogue, nothing else.

{context_text}
{next_speaker}:"""
    return prompt


def generate_with_retry(client, model_name, prompt, max_retries=5):
    """Call API with automatic retry on rate limit."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=1.0,
                max_tokens=100,
                top_p=0.95
            )
            text = response.choices[0].message.content.strip()
            for prefix in ["Person A:", "Person B:", "A:", "B:"]:
                if text.startswith(prefix):
                    text = text[len(prefix):].strip()
            return text
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "rate_limit" in error_msg:
                wait_time = 90 * (attempt + 1)
                print(f"    Rate limited. Waiting {wait_time}s... (attempt {attempt+1}/{max_retries})")
                time.sleep(wait_time)
            else:
                print(f"    Error: {e}")
                return None
    print("    Max retries reached, skipping this request.")
    return None


def load_existing_results(filepath):
    """Load previously saved results to resume."""
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            return json.load(f)
    return []


def save_results(filepath, results):
    """Save results to file."""
    with open(filepath, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def run_experiment(client, model_key, model_name, dialogues):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_file = os.path.join(OUTPUT_DIR, f"responses_{model_key}.json")
    
    # Resume from existing results
    results = load_existing_results(output_file)
    completed_dialogues = set()
    for r in results:
        completed_dialogues.add(r["dialogue_idx"])
    
    random.seed(42)
    sampled = random.sample(dialogues, min(NUM_DIALOGUES, len(dialogues)))
    
    total_calls = 0
    failed_calls = 0
    
    print(f"\n{'='*60}")
    print(f"Model: {model_key} ({model_name})")
    print(f"Target: {len(sampled)} dialogues, {NUM_RESPONSES_PER_CONTEXT} response(s) per context")
    print(f"Already completed: {len(completed_dialogues)} dialogues")
    print(f"{'='*60}")
    
    for d_idx, dialogue in enumerate(sampled):
        if d_idx in completed_dialogues:
            continue
        
        turns = dialogue["turns"]
        acts = dialogue["acts"]
        
        for turn_idx in range(2, len(turns)):
            prompt = create_prompt(turns, turn_idx)
            
            responses = []
            for r in range(NUM_RESPONSES_PER_CONTEXT):
                text = generate_with_retry(client, model_name, prompt)
                total_calls += 1
                if text is None:
                    failed_calls += 1
                else:
                    responses.append(text)
                time.sleep(DELAY_BETWEEN_REQUESTS)
            
            result = {
                "dialogue_idx": d_idx,
                "turn_idx": turn_idx,
                "context": turns[:turn_idx],
                "context_acts": acts[:turn_idx],
                "ground_truth_text": turns[turn_idx],
                "ground_truth_act": acts[turn_idx],
                "generated_responses": responses
            }
            results.append(result)
        
        # Save after every dialogue
        save_results(output_file, results)
        
        if (d_idx + 1) % 5 == 0:
            print(f"  {d_idx + 1}/{len(sampled)} dialogues done "
                  f"({total_calls} calls, {failed_calls} failed) [saved]")
    
    print(f"\nDone! {total_calls} calls, {failed_calls} failed")
    print(f"Saved to {output_file}")
    return results


def main():
    if GROQ_API_KEY == "YOUR_API_KEY_HERE":
        print("ERROR: Paste your Groq API key in GROQ_API_KEY.")
        return
    
    client = Groq(api_key=GROQ_API_KEY)
    
    # Test connection
    print("Testing connection...")
    try:
        test = client.chat.completions.create(
            model=list(MODELS.values())[0],
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=5
        )
        print(f"OK! Response: {test.choices[0].message.content.strip()}")
    except Exception as e:
        print(f"Connection failed: {e}")
        return
    
    # Load data
    print("\nLoading dialogues...")
    dialogues = load_dialogues(TRAIN_DIALOGUE_FILE, TRAIN_ACT_FILE)
    long_dialogues = [d for d in dialogues if len(d["turns"]) >= MAX_CONTEXT_TURNS]
    print(f"{len(long_dialogues)} dialogues with >= {MAX_CONTEXT_TURNS} turns")
    
    # Run each model
    for model_key, model_name in MODELS.items():
        run_experiment(client, model_key, model_name, long_dialogues)
    
    # Summary
    print("\n" + "=" * 60)
    print("STEP 2 COMPLETE")
    print("=" * 60)
    for model_key in MODELS:
        filepath = os.path.join(OUTPUT_DIR, f"responses_{model_key}.json")
        if os.path.exists(filepath):
            with open(filepath) as f:
                data = json.load(f)
            total = sum(len(r["generated_responses"]) for r in data)
            print(f"  {model_key}: {len(data)} contexts, {total} responses")
    print("\nNext: python3 step3_classify.py")


if __name__ == "__main__":
    main()