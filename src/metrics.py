# metrics.py
import json
import math
from collections import defaultdict

def dcg_at_k(rel, k):
    return sum([rel[i] / math.log2(i + 2) for i in range(min(k, len(rel)))])

def ndcg_at_k(rel, k):
    ideal = sorted(rel, reverse=True)
    denom = dcg_at_k(ideal, k)
    if denom == 0:
        return 0.0
    return dcg_at_k(rel, k) / denom

def precision_at_k(rel, k):
    return sum(rel[:k]) / k

def recall_at_k(rel, k, total_relevant):
    if total_relevant == 0:
        return 0.0
    return sum(rel[:k]) / total_relevant

def hit_rate_at_k(rel, k):
    return 1.0 if any(rel[:k]) else 0.0

def average_precision(rel, k):
    num_rel = 0
    ap = 0.0
    for i, r in enumerate(rel[:k]):
        if r:
            num_rel += 1
            ap += num_rel / (i + 1)
    denom = sum(rel[:k])
    if denom == 0:
        return 0.0
    return ap / denom

def mrr(rel, k):
    for i, r in enumerate(rel[:k]):
        if r:
            return 1.0 / (i + 1)
    return 0.0

def load_ground_truth(inter_path):
    """
    Parse file like CDs-100-user-dense.test.inter
    Format: first line is header 'user_id:token ...' then each line:
    uid \\t iid1 iid2 ... \\t label_item
    We only need uid -> set([label_item]) mapping.
    """
    gt = {}
    with open(inter_path, "r", encoding="utf-8") as f:
        first = f.readline()
        # detect if header; if first line contains ':' assume header and skip (already consumed)
        if ":token" not in first:
            # if it's not header, treat it as data line
            parts = first.strip().split("\t")
            if len(parts) >= 3:
                uid = parts[0].strip()
                label = parts[2].strip()
                gt[uid] = [label] #{label}
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                uid = parts[0].strip()
                label = parts[2].strip()
                gt[uid] = [label] #{label}
            else:
                # fallback: if space-separated (unlikely), parse last token as label
                parts = line.split()
                if len(parts) >= 2:
                    uid = parts[0].strip()
                    label = parts[2].strip()
                    gt[uid] = [label] #{label}
    return gt

def load_predictions(pred_path):
    """
    pred_path: jsonl lines like {"user": uid, "ranking": [iid,...]}
    returns dict user -> ranking list
    """
    preds = {}
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                user = str(obj.get("user"))
                ranking = obj.get("ranking", [])
                preds[user] = [str(x) for x in ranking]
            except Exception:
                continue
    return preds

def evaluate(pred_path, inter_path, result_path, k_list=[1,5,10], verbose=False):
    gt = load_ground_truth(inter_path)
    preds = load_predictions(pred_path)

    metrics = defaultdict(list)
    users_evaluated = 0

    for user, labels in gt.items():
        if user not in preds:
            continue
        ranking = preds[user]
        rel = [1 if item in labels else 0 for item in ranking]
        total_rel = len(labels)  # usually 1
        for k in k_list:
            metrics[f"precision@{k}"].append(precision_at_k(rel, k))
            metrics[f"recall@{k}"].append(recall_at_k(rel, k, total_rel))
            metrics[f"ndcg@{k}"].append(ndcg_at_k(rel, k))
            metrics[f"hit@{k}"].append(hit_rate_at_k(rel, k))
            metrics[f"map@{k}"].append(average_precision(rel, k))
            metrics[f"mrr@{k}"].append(mrr(rel, k))
            if k==10 and hit_rate_at_k(rel, k) == 0:
                print(user)
        users_evaluated += 1

    if users_evaluated == 0:
        print("No overlapping users between ground truth and predictions.")
        return {}

    result = {m: sum(v)/len(v) for m, v in metrics.items()}
    if verbose:
        print(f"Evaluated users: {users_evaluated}")
        for kname, val in result.items():
            print(f"{kname}: {val:.6f}")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result

if __name__ == "__main__":
    # Example usage:
    dataset = "CDs-100-user-sparse"
    pred_path = f"./output/{dataset}/{dataset}.rank.jsonl"#
        
    inter_path = f"./dataset/{dataset}/{dataset}.test.inter" 
    
    result_path = f"./output/{dataset}/{dataset}.metrics.jsonl" 
        
    k_list=[1,5,10]
    res = evaluate(pred_path, inter_path, result_path, k_list=k_list, verbose=True)
    print(result_path)