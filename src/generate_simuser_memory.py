import json
import pickle
from tqdm import tqdm
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from collections import defaultdict, Counter
from FlagEmbedding import BGEM3FlagModel
import faiss


# dataset = 'CDs-100-user-dense'
dataset = 'CDs'
# ===================== 参数设置 =====================
USER_HISTORY_FILE = f"./dataset/{dataset}/user_history_test.mem"
USER_PROFILE_FILE = f"./dataset/{dataset}/user_profiles.pkl"
OUTPUT_FILE = f"./dataset/{dataset}/sim_user.mem"
TOP_K = 10  

ENCODER_MODEL = "model_path/bge-m3/"

SPARSE_WEIGHT = 0.6
DENSE_WEIGHT = 0.4

with open(USER_HISTORY_FILE, "r") as f:
    user_history = json.load(f)

with open(USER_PROFILE_FILE, "rb") as f:
    user_profile = pickle.load(f)  


user_ids = list(user_history.keys())

def build_sparse_similarity(user_history, top_k=TOP_K):
    item_to_users = defaultdict(set)
    for uid, items in user_history.items():
        for item in items:
            item_to_users[item].add(uid)

    co_counts = defaultdict(Counter)
    for item, users in tqdm(item_to_users.items()):
        for u in users:
            for v in users:
                if u != v:  
                    co_counts[u][v] += 1

    sim_sparse = {}
    for u, counter in co_counts.items():
        total_items = len(user_history[u])
        sims = [(v, cnt / np.sqrt(total_items * len(user_history[v])))  
                for v, cnt in counter.items()]
        sims = sorted(sims, key=lambda x: x[1], reverse=True)[:top_k]
        sim_sparse[u] = sims   
    return sim_sparse

def build_dense_similarity(user_profile, model_name=ENCODER_MODEL, top_k=TOP_K):
    model = BGEM3FlagModel(model_name, use_fp16=True)

    user_list = list(user_profile.keys())
    profiles = [user_profile[u] for u in user_list]
    embeddings = model.encode(profiles)['dense_vecs']
    print('encode finish')
    print('shape:', embeddings.shape)
    
    if len(embeddings) < 10000:
        sim_matrix = cosine_similarity(embeddings)
        sim_dense = {}
        print('matrix finish')

        for i, u in enumerate(user_list):
            sims = [(user_list[j], float(sim_matrix[i][j])) for j in range(len(user_list)) if j != i]
            sims = sorted(sims, key=lambda x: x[1], reverse=True)[:top_k]
            sim_dense[u] = sims
        print('sim dense finish')
    else:
        embeddings = embeddings.astype("float32")

        faiss.normalize_L2(embeddings)
        print("normalize finish")

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        print("faiss index build finish")

        D, I = index.search(embeddings, top_k + 1)
        print("faiss search finish")

        sim_dense = {}

        for i, u in enumerate(user_list):
            sims = []
            for j_idx, score in zip(I[i], D[i]):
                if j_idx == i:
                    continue
                sims.append((user_list[j_idx], float(score)))
                if len(sims) == top_k:
                    break
            sim_dense[u] = sims

        print("sim dense finish")
    return sim_dense


def build_hybrid_similarity(sim_sparse, sim_dense, top_k=TOP_K, w_sparse=SPARSE_WEIGHT, w_dense=DENSE_WEIGHT):
    sim_hybrid = {}

    all_users = set(sim_sparse.keys()) | set(sim_dense.keys())
    for u in all_users:
        sparse_dict = dict(sim_sparse.get(u, []))
        dense_dict = dict(sim_dense.get(u, []))

        all_neighbors = set(sparse_dict.keys()) | set(dense_dict.keys())
        scores = {}
        for v in all_neighbors:
            s = sparse_dict.get(v, 0)
            d = dense_dict.get(v, 0)
            scores[v] = w_sparse * s + w_dense * d

        sorted_sims = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        sim_hybrid[u] = sorted_sims
    return sim_hybrid

def save_similarity_results(sim_sparse, sim_dense, sim_hybrid):
    sim_all = {
        "sparse": {u: [v for v, _ in sims] for u, sims in sim_sparse.items()},
        "dense": {u: [v for v, _ in sims] for u, sims in sim_dense.items()},
        "hybrid": {u: [v for v, _ in sims] for u, sims in sim_hybrid.items()},
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(sim_all, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    sim_sparse = build_sparse_similarity(user_history)
    sim_dense = build_dense_similarity(user_profile)
    sim_hybrid = build_hybrid_similarity(sim_sparse, sim_dense)

    save_similarity_results(sim_sparse, sim_dense, sim_hybrid)

