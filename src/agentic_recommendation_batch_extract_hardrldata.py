# agentic_rec.py
import os
os.environ["DASHSCOPE_API_KEY"] = "EMPTY"
os.environ["DASHSCOPE_API_BASE"] = "http://localhost:12345/v1"
# os.environ["DASHSCOPE_API_KEY"] = "sk-837b774c6c90481c802cebfb3d4be9f7"
# os.environ["DASHSCOPE_API_BASE"] = "https://api.deepseek.com"
# os.environ["DEEPSEEK_API_KEY"] = "sk-837b774c6c90481c802cebfb3d4be9f7"
# os.environ["DEEPSEEK_API_BASE"] = "https://api.deepseek.com"

from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator
import logging
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langchain_qwq import ChatQwQ
# from search_tool import SearchResults
from user_tools import ProfileSearchTool, HistorySearchTool, SimUserSearchTool, KnowledgeGraphSearchTool, ItemInfoSearchTool
from prompt import main_reasoning_prompt
import json
from tqdm import tqdm
import pickle
import random

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

dataset = 'CDs-100-user-dense'
dataset = 'CDs'
# === Tools: ensure these are instantiated ONCE so they preload data in memory ===
profile_tool = ProfileSearchTool(profiles_path=f"./dataset/{dataset}/user_profiles.pkl", preload=True)
history_tool = HistorySearchTool(history_path=f"./dataset/{dataset}/user_history_valid.mem", item_info_path=f"./dataset/{dataset}/item_info.mem", preload=True)
sim_tool = SimUserSearchTool(sim_path=f"./dataset/{dataset}/sim_user.mem", profiles_path=f"./dataset/{dataset}/user_profiles.pkl", preload=True)
kg_tool = KnowledgeGraphSearchTool(kg_path=f"./dataset/{dataset}/UIKG_train.mem", profiles_path=f"./dataset/{dataset}/user_profiles.pkl", preload=True)
item_tool = ItemInfoSearchTool(item_info_path=f"./dataset/{dataset}/item_info.mem", item_graph_path=f"./dataset/{dataset}/item_relation_graph.mem", preload=True)
item_info = json.load(open(f"./dataset/{dataset}/item_info.mem", "r"))
print('loading finish!')

TOOLS = [profile_tool, history_tool, sim_tool, kg_tool, item_tool]

# === Agent State Type ===
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]

# === Agent Implementation ===
class Agent:
    def __init__(self, model, tools, max_tool_calls: int = 6):
        graph = StateGraph(AgentState)
        graph.add_node("reasoning", self.reasoning)
        graph.add_node("tool_call", self.tool_call)
        graph.set_entry_point("reasoning")

        graph.add_conditional_edges(
            "reasoning",
            self.router,
            {True: "tool_call", False: END}
        )
        graph.add_edge("tool_call", "reasoning")

        self.graph = graph.compile()
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)
        self.max_tool_calls = max_tool_calls

    def router(self, state: AgentState):
        """If the last model message includes tool_calls -> go to tool_call (but limit calls)"""
        last = state["messages"][-1]
        if hasattr(last, "tool_calls") and len(last.tool_calls) > 0:
            # count previous tool messages to avoid infinite loops
            tool_count = sum(1 for m in state["messages"] if isinstance(m, ToolMessage))
            return tool_count < self.max_tool_calls
        return False

    def reasoning(self, state: AgentState):
        """Run model inference with messages; model can request tool calls."""
        messages = state["messages"]
        out_msg = self.model.invoke(messages)
        return {"messages": [out_msg]}

    def tool_call(self, state: AgentState):
        """Execute tool calls requested by model and return ToolMessage list"""
        last = state["messages"][-1]
        tool_calls = last.tool_calls  
        results = []
        for t in tool_calls:
            tool_name = t.get("name")
            args = t.get("args", {})
            if tool_name not in self.tools:
                res = f"Invalid tool name: {tool_name}"
            else:
                try:
                    res = self.tools[tool_name].invoke(args)
                    if not isinstance(res, str):
                        try:
                            res = json.dumps(res, ensure_ascii=False)
                        except Exception:
                            res = str(res)
                except Exception as e:
                    res = f"Error running tool {tool_name}: {e}"
            results.append(ToolMessage(tool_call_id=t["id"], name=tool_name, content=str(res)))
        return {"messages": results}


# === Instantiate model and agent ===
model = ChatQwQ(model="QwQ-32B") 
agent = Agent(model, TOOLS, max_tool_calls=15)

# === IO paths ===
dataset = "CDs-100-user-dense"  
dataset = "CDs" 
input_path = f"./dataset/{dataset}/{dataset}.random"
output_path = f"./output/{dataset}/selecthardsample_rank.jsonl"
output_path2 = f"./output/{dataset}/selecthardsample_message.jsonl" 
os.makedirs(f"./output/{dataset}/", exist_ok=True)
num_candidate = 10  
fix_pos = -1      
BATCH_SIZE = 8  
mode = 'gen_for_train'
rollout = 8
hard_sample_user = json.load(open(f"./output/{dataset}/hard_sample_user.json", "r"))

processed_users = set()

label_dict = {}
file_load = 'test' if mode =='test' else 'valid'
with open(f"./dataset/{dataset}/{dataset}.{file_load}.inter", "r", encoding="utf-8") as f:
    next(f) 
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        user_id = parts[0].strip()
        pos_item = parts[2].strip() 
        label_dict[user_id] = pos_item

def extract_answer_items(text: str, candidates: list):
    if text is None:
        return []
    if "<answer>" in text and "</answer>" in text:
        try:
            ans = text.split("<answer>")[1].split("</answer>")[0].strip()
        except Exception:
            return []
    else:
        return []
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


def build_candidate_descriptions(candidate_ids, item_info):
    descs = []
    for cid in candidate_ids:
        info = item_info.get(str(cid), {})
        title = info.get("title", "")
        cat = info.get("category", "")
        text = f"{cid} ({title}; {cat})"
        descs.append(text.strip())
    return descs


def check_format(messages):
    messages_num = len(messages)
    i=0
    have_use_tool = False
    for msg in messages:
        i+=1
        msg_type = msg.__class__.__name__

        if msg_type == "AIMessage":
            content = getattr(msg, "content", str(final_msg))
            if '<tool_response>' in content or '</tool_response>' in content or '<|im_start|>' in content or '<tool_call>' in content or '</tool_call>' in content or "工具调用" in content or '<tool>' in content:
                return 0
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                if len(msg.tool_calls) > 0 and ('<answer>' in content or '</answer>' in content):
                    return 0
            if i >=messages_num and (content.count('<answer>') != 1 or content.count('</answer>') != 1):
                
                return 0
            if content.count('<think>')>0 or content.count('</think>')>2:
                return 0

        elif msg_type == "ToolMessage":
            have_use_tool = True
            continue
    if have_use_tool == False:
        return 0
    return 1

test_maxnum = 1024
test_num = 0
all_success_rate = []
filtered_hard_users = []

if os.path.exists(f"./output/{dataset}/hard_sample_user_afterselection.json"):
    filtered_hard_users = json.load(open(f"./output/{dataset}/hard_sample_user_afterselection.json", "r", encoding="utf-8"))

all_lines = []
with open(input_path, "r", encoding="utf-8") as f:
    all_lines = f.readlines()

file_mode = 'a' 
i=0
# === main loop: read each user + candidates, invoke agent, save ranking ===
with open(output_path, file_mode, encoding="utf-8") as fout, open(output_path2, file_mode, encoding="utf-8") as fout2:
    batch_data = []
    for idx, line in enumerate(tqdm(all_lines, desc="Ranking users")):
        line = line.strip()
        if not line:
            continue
        if "\t" in line:
            uid, cand_str = line.split("\t", 1)
        else:
            parts = line.split()
            uid = parts[0]
            cand_str = " ".join(parts[1:]) if len(parts) > 1 else ""
        
        all_candidates  = [c for c in cand_str.strip().split() if c]
        if not all_candidates:
            fout.write(json.dumps({"user": uid, "ranking": []}, ensure_ascii=False) + "\n")
            fout.flush()
            continue
        
        pos_item = label_dict.get(uid)
        if not pos_item:
            candidates = all_candidates[:num_candidate]
        else:
            if mode == 'test':
                neg_candidates = all_candidates[: num_candidate - 1]
                if pos_item in neg_candidates:
                    neg_candidates.remove(pos_item)
                    if len(all_candidates) > num_candidate - 1:
                        for nxt in all_candidates[num_candidate - 1 :]:
                            if nxt != pos_item:
                                neg_candidates.append(nxt)
                                break
            else:
                pool = [c for c in all_candidates if c != pos_item]
                neg_candidates = pool[-(num_candidate - 1):]

            if fix_pos == -1 or fix_pos == num_candidate - 1:
                candidates = neg_candidates + [pos_item]
            elif fix_pos == 0:
                candidates = [pos_item] + neg_candidates
            else:
                a = neg_candidates[:fix_pos]
                b = neg_candidates[fix_pos:]
                candidates = a + [pos_item] + b
        
        cand_descs = build_candidate_descriptions(candidates, item_info)

        prompt = main_reasoning_prompt(uid, cand_descs)
        batch_data.append({
                    "idx": idx,
                    "prompt": prompt,
                    "uid": uid,
                    "candidates": candidates,
                    "pos_item": pos_item,
                })
        if len(batch_data) >= BATCH_SIZE or idx == len(all_lines) - 1:
            success_num_list = [0 for _ in range(len(batch_data))]
            for loop in range(rollout):
                print(loop)
                batch_messages = []
                for item in batch_data:
                    messages = [HumanMessage(content=item["prompt"])]
                    batch_messages.append({"messages": messages})
                
                batch_results = agent.graph.batch(batch_messages)
                idx = 0
                for item, result in zip(batch_data, batch_results):
                    try:
                        uid = item['uid']
                        candidates = item['candidates']
                        pos_item = item['pos_item']
                        final_msg = result["messages"][-1]
                        final_text = getattr(final_msg, "content", str(final_msg))
                        candidates_set = set(candidates)
                        ranked = extract_answer_items(final_text, candidates_set)
                        for c in candidates:
                            if c not in ranked:
                                ranked.append(c)
                        fout.write(json.dumps({"user": uid, "ranking": ranked}, ensure_ascii=False) + "\n")
                        fout.flush()
                        save_message_list = [m.to_json() for m in result["messages"]]
                        fout2.write(json.dumps(save_message_list) + "\n")
                        fout2.flush()
                    except Exception as e:
                        logger.warning(f"Agent failed for user {uid}: {e}")
                        ranked = candidates  # fallback
                    uid = item['uid']
                    candidates = item['candidates']
                    pos_item = item['pos_item']
                    format_check = check_format(result["messages"])
                    if format_check==1:
                        if str(pos_item)== str(ranked[0]):
                            success_num_list[idx] +=1
                    idx+=1
            for success_num, item in zip(success_num_list, batch_data):
                success_rate = success_num / rollout
                all_success_rate.append(success_rate)
                if success_num > 0 and success_num <=2:
                    filtered_hard_users.append(item['uid'])
                    
            batch_data = []
            
            if len(filtered_hard_users) >= test_maxnum:
                break
            # break
            with open(f"./output/{dataset}/hard_sample_user_afterselection.json", "w", encoding="utf-8") as fhard:
                json.dump(filtered_hard_users, fhard, ensure_ascii=False, indent=4)
       
with open(f"./output/{dataset}/hard_sample_user_afterselection.json", "w", encoding="utf-8") as fhard:
    json.dump(filtered_hard_users, fhard, ensure_ascii=False, indent=4)

print(f"Saved ranking to {output_path}")
