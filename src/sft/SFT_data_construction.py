import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

"""
Convert best reasoning trajectories into SFT datasets 

Input:
  ../output/{dataset}/{dataset}.best_reasoning.jsonl
Output:
  ./data/{dataset}/train.json

The script parses LangChain-style messages (HumanMessage / AIMessage / ToolMessage)
and converts them into structured multi-turn conversations with tool calls.
"""

import os
import json
import argparse
from typing import List, Dict, Any
import sys

# -------------------------------------------------
# Tool schema loader (from ../user_tools.py)
# -------------------------------------------------

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
def load_tool_schemas():
    """
    Directly import tool classes from user_tools.py,
    instantiate them, and extract name / description / args_schema.
    This avoids exec and is cleaner & safer.
    """
    from user_tools import (
        ProfileSearchTool,
        HistorySearchTool,
        SimUserSearchTool,
        KnowledgeGraphSearchTool,
        ItemInfoSearchTool,
        ProfileToolInput, HistoryToolInput, SimUserToolInput, ItemInfoToolInput, KGSearchToolInput
    )

    tool_classes = [
        ProfileSearchTool,
        HistorySearchTool,
        SimUserSearchTool,
        KnowledgeGraphSearchTool,
        ItemInfoSearchTool,
    ]

    tools = []
    for cls in tool_classes:
        tool = cls()
        schema = tool.args_schema.model_json_schema()
        schema.pop("title", None)
        for para in schema['properties']:
            schema['properties'][para].pop("title", None)
        tools.append({
            "type": "function",
            "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": schema,
        }})
        print(schema)

    return tools



# -------------------------------------------------
# Message parsing utilities
# -------------------------------------------------

def extract_content(msg: Dict[str, Any]) -> str:
    return msg.get("kwargs", {}).get("content", "")

def appears_more_than_once(s, sub):
    first = s.find(sub)
    if first == -1:
        return False
    second = s.find(sub, first + 1)
    return second != -1

def parse_trajectory(messages: List[Dict[str, Any]]):
    """
    Parse a single trajectory into a normalized sequence:
    [system?, user, assistant(tool_call), observation, assistant, ...]
    """
    system_prompt = None
    convo = []
    
    for m in messages:
        mtype = m.get("type")
        kwargs = m.get("kwargs", {})

        # HumanMessage
        if mtype == "constructor" and kwargs.get("type") == "human":
            
            convo.append({
                "role": "user",
                "content": kwargs.get("content", "")
            })

        # AIMessage
        elif mtype == "constructor" and kwargs.get("type") == "ai":
            content = kwargs.get("content", "")
            convo.append({
                "role": "assistant",
                "content": content.strip()
            })
            # tool call
            tool_calls = kwargs.get("tool_calls", [])
            if tool_calls:
                for tool_call in tool_calls:
                    convo.append({
                        "role": "tool_call",
                        "content": {"name": tool_call['name'], "arguments": tool_call['args']}
                    })

        # ToolMessage
        elif mtype == "constructor" and kwargs.get("type") == "tool":
            convo.append({
                        "role": "observation",
                        "content": kwargs.get("content", "")
                    })
        
    return system_prompt, convo

def to_swift(system_prompt, convo, tools):
    conversations = []
    for turn in convo:
        if turn["role"] == "user":
            conversations.append({"role": "user", "content": turn["content"]})
        elif turn["role"] == "assistant":
            think_part = '<think>\n' + turn['content'].replace('<think>', '').replace('</think>', '').strip() + '\n</think>\n\n'
            conversations.append({"role": "assistant", "content": think_part})
        elif turn["role"] == "tool_call":

            conversations.append({
                "role": "tool_call",
                "content": json.dumps(turn["content"], ensure_ascii=False)
            })
        elif turn["role"] == "observation":
            conversations.append({
                "role": "tool_response",
                "content": turn['content']
            })

    return {
        "tools": json.dumps(tools, ensure_ascii=False),
        "conversations": conversations
    }

# -------------------------------------------------
# Main
# -------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default='CDs')
    parser.add_argument("--format", default='swift')
    args = parser.parse_args()

    input_path = f"../output/{args.dataset}/{args.dataset}.best_reasoning.jsonl"
    output_dir = f"./data/{args.dataset}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "train_" + args.format + ".json")

    tools = load_tool_schemas()
    results = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            system_prompt, convo = parse_trajectory(sample["messages"])
            results.append(to_swift(system_prompt, convo, tools))

    print("sample num:", len(results))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(results)} samples to {output_path}")


if __name__ == "__main__":
    main()
