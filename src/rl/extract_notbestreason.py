import json
import os

def appears_more_than_once(s, sub):
    first = s.find(sub)
    if first == -1:
        return False
    second = s.find(sub, first + 1)
    return second != -1

DATA_DIR = "../dataset/CDs"
OUTPUT_DIR = "../output/CDs"
INTER_FILE = os.path.join(DATA_DIR, "CDs.valid.inter")
RANK_FILE = os.path.join(OUTPUT_DIR, "CDs.rank._gentrainjsonl")
MESSAGE_FILE = os.path.join(OUTPUT_DIR, "CDs.message_gentrain.jsonl")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "CDs.notbest_reasoning.jsonl")
num_candidate = 10
fix_pos = -1

# os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        if file_path.endswith('.json') or file_path.endswith('.jsonl'):
            return [json.loads(line) for line in f]
        else:
            data = {}
            for line in f:
                if line.startswith('user_id'): continue
                
                parts = line.strip().split('\t')
                user_id_token = parts[0]
                true_item_id = parts[2] 
                user_id = user_id_token.split(':')[0]
                data[user_id] = true_item_id
            return data

true_labels = load_data(INTER_FILE)
predicted_ranks = load_data(RANK_FILE)
all_messages = load_data(MESSAGE_FILE)

print(f"Loaded True Labels for {len(true_labels)} users.")
print(f"Loaded Predicted Ranks for {len(predicted_ranks)} samples.")
print(f"Loaded Messages for {len(all_messages)} samples.")
print("-" * 30)

notbest_reasoning_chains = []

answer_wrong_place = 0
wrong_generate = 0
morethanonethinktag = 0
rank2_10 = 0
for i, rank_entry in enumerate(predicted_ranks):
    user_id = rank_entry["user"]
    ranking = rank_entry["ranking"]
    messages = all_messages[i]

    if user_id not in true_labels:
        continue
    
    true_item = true_labels[user_id]

    if ranking and ranking[0] != true_item:
        rank2_10+=1
        
        bad_message = False
        message_len = len(messages)
        for idx, m in enumerate(messages):
            mtype = m.get("type")
            kwargs = m.get("kwargs", {})
            tool_calls = kwargs.get("tool_calls", [])
            if kwargs.get("type") == "ai":
                content = kwargs.get("content", "")
                if '<tool_response>' in content or '</tool_response>' in content or '<|im_start|>' in content or '<tool_call>' in content or '</tool_call>' in content or "工具调用" in content:
                    wrong_generate +=1
                    bad_message = True
                    break
                if len(tool_calls) > 0 and ('<answer>' in content or '</answer>' in content):
                    answer_wrong_place+=1
                    bad_message = True
                    break
                
        
        notbest_reasoning_chains.append({
            "user_id": user_id,
            "true_item": true_item,
            "ranking": ranking,
            "messages": messages 
        })

print(f"Found {len(notbest_reasoning_chains)} unsuccessful reasoning chains (Accuracy: {len(notbest_reasoning_chains)/len(predicted_ranks):.4f}).")

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    for chain in notbest_reasoning_chains:
        f.write(json.dumps(chain, ensure_ascii=False) + '\n')

print(f"notBest reasoning chains saved to {OUTPUT_FILE}")