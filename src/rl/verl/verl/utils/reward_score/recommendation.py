# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 Search-R1 Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from https://github.com/PeterGriffinJin/Search-R1/blob/main/verl/utils/reward_score/qa_em.py

import random
import re
import string
import json
import math
import os
from datetime import datetime

def extract_answer_items(text: str, candidates: list):
    if text is None:
        return []
    
    answer_pattern = r"<answer>(.*?)</answer>"
    match = re.finditer(answer_pattern, text, re.DOTALL)
    matches = list(match)

    # If there are 0  matches, return None
    if len(matches) < 1:
        return None
    ans = matches[-1].group(1).strip()

    tokens = [t.strip() for t in ans.replace(",", " ").split() if t.strip()]
    candidates_set = set(candidates)

    seen = set()
    filtered = []
    for tok in tokens:
        if tok in candidates_set and tok not in seen:
            filtered.append(tok)
            seen.add(tok)

    missing = [c for c in candidates if c not in seen]
    final_list = filtered + missing

    return final_list

def hit_rate_at_k(rel, k):
    return 1.0 if any(rel[:k]) else 0.0

def dcg_at_k(rel, k):
    return sum([rel[i] / math.log2(i + 2) for i in range(min(k, len(rel)))])

def ndcg_at_k(rel, k):
    ideal = sorted(rel, reverse=True)
    denom = dcg_at_k(ideal, k)
    if denom == 0:
        return 0.0
    return dcg_at_k(rel, k) / denom

def cal_accuracy_reward(user, answer_ranking, label_item, k=10):
    # build binary relevance vector for ranking
    rel = [1 if item in [label_item] else 0 for item in answer_ranking]
    ndcg = ndcg_at_k(rel, k)
    # metrics[f"hit@{k}"].append(hit_rate_at_k(rel, k))
    if k==10 and hit_rate_at_k(rel, k) == 0:
        print(user)

    return ndcg


# def cal_format_reward(all_message):
#     return

def cal_format_reward(generate_str):
    # Check if <think></think>, <answer></answer>, <tool_call></tool_call>, <tool_response></tool_response> is paired
    if generate_str.count('<think>') != generate_str.count('</think>'):
        return -1, "<think> </think> not paired"

    if generate_str.count('<think>') == 0 or generate_str.count('</think>') == 0:
        return -1, "<think> or </think> not found"

    if generate_str.count('<answer>') != 1 or generate_str.count('</answer>') != 1:
        return -1, "<answer> or </answer> not found or more than one"
    
    if generate_str.count('<tool_call>') != generate_str.count('</tool_call>'):
        return -1, "<tool_call> </tool_call> not paired"
    
    if generate_str.count('<tool_response>') != generate_str.count('</tool_response>'):
        return -1, "<tool_response> </tool_response> not paired"
    
    if generate_str.count('<tool_call>') == 0 or generate_str.count('</tool_call>') == 0:
        return -1, "<tool_call> or </tool_call> not found"
    
    if generate_str.count('<tool_response>') == 0 or generate_str.count('</tool_response>') == 0:
        return -1, "<tool_response> or </tool_response> not found"
    
    if generate_str.count('<tool_call>') < generate_str.count('<tool_response>'):
        return -1, "<tool_call> less than <tool_response>"
    
    # Check the order of tool_call/tool_response
    current_pos = 0
    while True:
        search_pos = generate_str.find('<tool_call>', current_pos)
        if search_pos == -1:
            break

        result_pos = generate_str.find('<tool_response>', search_pos)
        search_end_pos = generate_str.find('</tool_call>', search_pos)
        result_end_pos = generate_str.find('</tool_response>', result_pos)

        if -1 in (result_pos, search_end_pos, result_end_pos):
            return -1, "tool_call/tool_response tags are incomplete"

        if not (search_pos < search_end_pos < result_pos < result_end_pos):
            return -1, "tool_call/tool_response tags are nested in the wrong order"

        current_pos = result_end_pos
   
    return 1, "format is correct"


# def cal_toolcall_reward(all_message):
#     return

def cal_toolcall_reward(generate_str, max_calls: int = 15):
    tool_call_num = generate_str.count('<tool_call>')
    
    if tool_call_num <= 0:
        return -1.0, tool_call_num

    # 0 → 3 
    if tool_call_num <= 3:
        return tool_call_num / 3.0, tool_call_num

    # 3 → 8 
    if tool_call_num <= 8:
        return 1.0, tool_call_num

    # 8 → 12 
    if tool_call_num <= 12:
        return 1.0 - (tool_call_num - 8) * (1.5 / 4), tool_call_num

    # 12 
    return -0.5 - (tool_call_num - 12) * 0.3, tool_call_num

def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def extract_solution(solution_str):
    """Extract the equation from the solution string."""

    answer_pattern = r"<answer>(.*?)</answer>"
    match = re.finditer(answer_pattern, solution_str, re.DOTALL)
    matches = list(match)

    # If there are 0  matches, return None
    if len(matches) < 1:
        return None

    # If there are 2 or more matches, return the last one
    return matches[-1].group(1).strip()


def count_answer_tags(text):
    opening_tags = text.count("<answer>")
    closing_tags = text.count("</answer>")

    return opening_tags, closing_tags


def compute_score(solution_str, ground_truth, extra_info, format_score=0.0, score=1.0, tooluse_lambda = 0.1):
    """The scoring function for exact match (EM).

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    result = {
        "score": 0,
        "reason": "",
        "answer": "",
        "tool_call_counts": -1,
    }
    dataset = extra_info.get("dataset", "unknown")
    
    if not solution_str.strip().startswith("<think>"):
        response = '<think>' + solution_str
    else:
        response = solution_str
    format_score, reason = cal_format_reward(response)
    
    if format_score==-1:
        result["score"] = -1
        result["reason"] = f"bad format: {reason}"
        return result
    
    
    candidates_set = set(extra_info["candidate_items"])
    answer = extract_answer_items(response, candidates_set)
    if answer is None or len(answer) == 0:
        result["score"] = -1
        result["reason"] = f"cannot extract answer"
        return result
    
    acuuracy_reward = cal_accuracy_reward(extra_info["user_id"], answer, ground_truth, k=10) 
    result["score"] = acuuracy_reward
    result["reason"] = f"correct answer, get acuuracy_reward: {acuuracy_reward}"
    
    tool_reward, tool_call_num = cal_toolcall_reward(response)
    result["score"] += tooluse_lambda * tool_reward
    result["reason"] = f"correct answer and calling tools {tool_call_num} times"
    result['tool_call_counts'] = tool_call_num

    return result
