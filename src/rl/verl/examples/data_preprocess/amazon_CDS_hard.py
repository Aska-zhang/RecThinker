"""
Preprocess the Amazon CDs dataset to parquet format
"""

import argparse
import os
import re
import random
import json

import datasets
from datasets import Dataset

from verl.utils.hdfs_io import copy, makedirs

def load_and_simplify_jsonl(path):
    """
    Load raw jsonl with python, simplify schema to avoid Arrow issues
    """
    samples = []

    with open(path, "r") as f:
        for line in f:
            obj = json.loads(line)

            # ---- extract first human message ----
            human_msg = obj["messages"][0]["kwargs"]["content"]
            for m in obj["messages"]:
                if m.get("type") == "human":
                    human_msg = m["kwargs"]["content"]
                    break
            if human_msg is None:
                continue

            samples.append({
                "user_id": obj["user_id"],
                "true_item": obj["true_item"],
                "ranking": obj["ranking"],
                "prompt": human_msg,
            })

    return samples

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", default="CDs.notbest_reasoning.jsonl", help="Raw jsonl file")
    parser.add_argument("--local_dir", default="data/CDs", help="The save directory for the preprocessed dataset.")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--local_dataset_path", default="data/CDs", help="The local path to the raw dataset, if it exists.")
    parser.add_argument(
        "--local_save_dir", default="data/CDs", help="The save directory for the preprocessed dataset."
    )
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.4)
    parser.add_argument("--test_ratio", type=float, default=0.01)
    parser.add_argument("--train_num", type=float, default=4000)
    parser.add_argument("--test_num", type=float, default=100)

    args = parser.parse_args()
    local_dataset_path = args.local_dataset_path
    random.seed(args.seed)

    data_source = "amazon_cds"

    os.makedirs(args.local_dataset_path, exist_ok=True)
    
    hard_users = json.load(open(args.local_dir + '/hard_sample_user_afterselection.json', 'r'))

    print("Loading and simplifying raw jsonl...")
    raw_path = os.path.join(args.local_dir, args.input_jsonl)
    samples = load_and_simplify_jsonl(raw_path)
    print(f"Loaded {len(samples)} samples after simplify.")
    
    hard_samples = []
    not_hard_samples = []
    for sam in samples:
        if sam['user_id'] in hard_users:
            hard_samples.append(sam)
        else:
            not_hard_samples.append(sam)
    print('len(hard_samples):', len(hard_samples))
   
    if args.num_samples < len(not_hard_samples):
        not_hard_samples = random.sample(not_hard_samples, args.num_samples)
        print(f"Subsampled to {len(not_hard_samples)} samples.")

    random.shuffle(samples)
    train_samples = hard_samples
    test_samples = not_hard_samples[args.train_num: args.train_num + args.test_num]
    train_dataset = Dataset.from_list(train_samples)
    test_dataset = Dataset.from_list(test_samples)
    print('len(train_dataset), len(test_dataset):', len(train_dataset), len(test_dataset))

    instruction_following = "Let's think step by step and output the final answer after `####`."

    def make_map_fn(split):
        def process(example, idx):
            user_id = example["user_id"]
            true_item = example["true_item"]
            ranking = example["ranking"]

            return {
                "data_source": data_source,
                "agent_name": "rec_agent",

                "prompt": [
                    {
                        "role": "user",
                        "content": example["prompt"],
                    }
                ],

                "ability": "recommendation",

                "reward_model": {"style": "rule", "ground_truth": true_item},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "user_id": user_id,
                    "true_item": true_item,
                    "candidate_items": ranking,
                    "dataset_name": 'amazon_cd'
                },
            }

        return process

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)

    hdfs_dir = args.hdfs_dir
    local_save_dir = args.local_dir
    if local_save_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    else:
        local_save_dir = args.local_save_dir

    train_dataset.to_parquet(os.path.join(local_save_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_save_dir, "test.parquet"))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_save_dir, dst=hdfs_dir)
