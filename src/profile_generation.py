import os
import pickle, json
from vllm import LLM, SamplingParams
from tqdm import tqdm
import torch.utils.data as Data
from LLMModels import QWQ_API
import time
import re

class generate_dataset(Data.Dataset):  #
    def __init__(self,data):
        self.data = data
    def __len__(self):
        return len(self.data)

    def __getitem__(self, _id):
        return self.data[_id]

class generate_dataset_pair(Data.Dataset):  #
    def __init__(self,data1, data2):
        self.data1 = data1
        self.data2 = data2
    def __len__(self):
        return len(self.data1)

    def __getitem__(self, _id):
        return (self.data1[_id], self.data2[_id])


dataset = 'CDs-100-user-sparse'
USER_INTER_FILE = f"./dataset/{dataset}/{dataset}.test.inter"
ITEM_FILE = f"./dataset/{dataset}/CDs.item"


OUTPUT_PATH = f'./dataset/{dataset}/'
OUTPUT_PKL = f"./dataset/{dataset}/user_profiles.pkl"


def load_item_info(args, item_file, item_knowledge_file=None):
    item_dict = {}

    with open(item_file, "r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            item_id, title, category = parts[0], parts[1], parts[2]
            item_dict[item_id] = {
                "title": title,
                "category": category,
                "knowledge": None
            }
    return item_dict


def load_user_history(user_file):
    user_hist = {}
    with open(user_file, "r", encoding="utf-8") as f:
        f.readline()  # 跳过表头
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            user_id, item_list_str = parts[0], parts[1]
            item_list = item_list_str.split(" ")
            user_hist[user_id] = item_list
    return user_hist

PROMPT_TEMPLATE = """System:
You are an assistant specialized in analyzing user interaction histories and summarizing user preferences.
Your purpose is to learn from the user's past interacted items and produce a concise user preference profile.
You MUST strictly follow all rules below.

During reasoning:
- You should internally infer the user's long-term and stable preferences from the historical items.
- You MUST consider each item's title, category, brand, and whether the user liked/disliked it.
- You should not output explanations, commentary, or meta information.
- You should not reason too many sentences.

Input Format (the user will provide data in this exact structure):
- User ID: a string.
- Historical Items: multiple lines; each line contains:
    title: <string>
    category: <string>
    brand: <string>
    attitude: like or dislike

Example input block:
User ID: 12345
History:
item123 titleA (category is Pop; Rock. brand is X. He liked it)
item143 titleB (category is Rock. brand is Y. He disliked it)
...

Task:
Based on the user's historical interactions, generate EXACTLY ONE JSON object that summarizes the user's preferences.
The JSON must follow these rules:
- JSON must contain ONLY one key: "profile".
- The value of "profile" MUST be ONE short sentence (<=100 words).
- The sentence must describe the user's preferences inferred from the input items.
- No bullet points, no lists.
- No reasoning, no notes, no meta, no explanation.
- Output ONLY the JSON. Nothing else.

Output Format (example):
{{"profile": "Enjoys melodic pop with emotional vocals, tends to dislike harsh rock sounds."}}

User Input:
User ID: {user_id}
History:
{item_lines}

"""

def build_prompt(user_id, item_list, item_info_dict, use_knowledge=True):
    lines = []
    count = 0
    for iid in item_list:
        if iid not in item_info_dict:
            continue
        info = item_info_dict[iid]
        desc = f"{info['title']} | {info['category']}"
        if use_knowledge and info.get("knowledge"):
            short_k = info["knowledge"][:200]  
            desc += f" | {short_k}"
        lines.append(f"{iid}\t{desc}")
        count += 1
    item_lines = "\n".join(lines) if lines else "None"
    return PROMPT_TEMPLATE.format(user_id=user_id, item_lines=item_lines)


def extract_json_from_text(text: str):
    matches = re.findall(r"\{.*?\}", text, flags=re.DOTALL)
    if not matches:
        return None

    candidate = matches[-1]

    candidate = candidate.strip()
    candidate = candidate.replace("“", '"').replace("”", '"')
    candidate = candidate.replace("‘", "'").replace("’", "'")

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        try:
            candidate2 = candidate.replace("'", '"')
            return json.loads(candidate2)
        except Exception:
            candidate3 = re.sub(r",\s*([\]}])", r"\1", candidate)
            try:
                return json.loads(candidate3)
            except Exception:
                return None

def generate_user_profiles(args, llm, user_hist, item_info_dict, batch_size=8):
    user_profiles = {}
    prompts = []
    user_ids = []

    for user_id, item_list in user_hist.items():
        prompt = build_prompt(user_id, item_list, item_info_dict, use_knowledge=True)
        prompts.append(prompt)
        user_ids.append(user_id)
    
    dataset_ = generate_dataset_pair(list(user_ids), list(prompts))
    dataloder_ = Data.DataLoader(dataset=dataset_, batch_size=args.batchsize, shuffle=False)

    progress_bar = tqdm(range(len(list(prompts))//args.batchsize + 1))
    results = []
    fail = 0
    for id_, (batch_userids, batch_prompt) in enumerate(dataloder_):
        batch_result = llm.qa(list(batch_prompt))
        progress_bar.update(1)
        for userid, raw in zip(batch_userids, batch_result):
            parsed = extract_json_from_text(raw)
            if parsed  and "profile" in parsed:
                results.append(parsed["profile"])
            else:
                fail+=1
                print(f"Failed to parse LLM output for user {userid}. Using fallback.")
                fallback_item_reasoning = {}
                item_list = user_hist[userid]
                for iid, attitude in item_list[-10:]:
                    info = item_info_dict.get(iid, {})
                    title = info.get("title","no record")
                    category = info.get("category","no record")
                    brand = info.get("brand","no record")
                    like = 'dislike' if 'dislike' in attitude else 'like'
                    short = f"Interacted with '{title}' ({category}. Brand is {brand}) and {like} it."
                    fallback_item_reasoning[iid] = short
                top = list(fallback_item_reasoning.values())
                profile = " ".join([re.sub(r"\s+", " ", s) for s in top])
                user_profiles[userid] = profile
                

    for uid, output in zip(user_ids, results):
        profile_text = output.replace('\n', ' ').replace('\t', ' ').strip()
        user_profiles[uid] = profile_text

    return user_profiles


def save_results(user_profiles, pkl_path):
    # 保存 pkl
    with open(pkl_path, "wb") as f:
        pickle.dump(user_profiles, f)


    print(f"✅ Saved {len(user_profiles)} user profiles to:")
    print(f"  - {pkl_path}")


if __name__ == "__main__":
    
    import argparse
    boolean = lambda x: (str(x).lower() == 'true')
    parser = argparse.ArgumentParser(description='description of the program')
    parser.add_argument( '--cuda',type=str, default = '0')
    parser.add_argument('--temperature', type=float, default = 0.7, help='temperature of LLMs')
    parser.add_argument('--batchsize', type=int, default = 8, help='batchsize')
    parser.add_argument("--n_gpu", type=int, default=1)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_generated_tokens", type=int, default=16384)

    args = parser.parse_args()
    
    llm = QWQ_API(args)
    
    print("Loading item info...")
    item_info_dict = load_item_info(args, ITEM_FILE)

    print("Loading user history...")
    user_hist = load_user_history(USER_INTER_FILE)

    print("Generating user profiles with LLM...")
    user_profiles = generate_user_profiles(args, llm, user_hist, item_info_dict)

    print("Saving results...")
    save_results(user_profiles, OUTPUT_PKL)
