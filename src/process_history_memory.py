#把用户历史和item的信息存储成user_history.mem和item_info.mem便于调用，user这个就是uid:[i1,...]，item是iid:[(title,category, llm_gen_knowledge)]
import json
import os

# dataset = 'CDs-100-user-dense'
dataset = 'CDs'
# USER_INTER_FILE = f"./dataset/{dataset}/{dataset}.test.inter"
# USER_INTER_FILE = f"./dataset/{dataset}/{dataset}.test.inter"
USER_INTER_FILE = f"./dataset/{dataset}/{dataset}.valid.inter"

# USER_MEMORY_FILE = f"./dataset/{dataset}/user_history_test.mem"
USER_MEMORY_FILE = f"./dataset/{dataset}/user_history_valid.mem"

def build_user_history(user_file):
    user_hist = {}
    with open(user_file, "r", encoding="utf-8") as f:
        header = f.readline() 
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            user_id = parts[0]
            item_list = parts[1].split()
            user_hist[user_id] = item_list
    return user_hist


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved to {path} (size: {len(data)})")


if __name__ == "__main__":
    print("Building user history memory...")
    user_history = build_user_history(USER_INTER_FILE)
    save_json(user_history, USER_MEMORY_FILE)

    print("✅ All memory files saved successfully.")
