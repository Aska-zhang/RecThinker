# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
LangGraph React Agent Loop.

This implementation is exact same as `ToolAgentLoop`.

Ref: https://langchain-ai.github.io/langgraph/tutorials/workflows/
"""

import logging
import json
import os
from datetime import datetime
from typing import Any, Literal
from typing import TypedDict, Annotated
import operator

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage

from recipe.langgraph_agent.chat_model import (
    ChatModel,
    MaxTokenExceededError,
    convert_to_agent_output,
)
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput

logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


async def call_model(state: AgentState, config: RunnableConfig):
        """Run model inference with messages; model can request tool calls."""
        model = config["configurable"]["model"]
        sampling_params = config["configurable"]["sampling_params"]
        messages = state["messages"]
        out_msg = await model.ainvoke(messages, sampling_params=sampling_params)
        return {"messages": [out_msg]}


def should_continue(state: AgentState, config: RunnableConfig):
        """If the last model message includes tool_calls -> go to tool_call (but limit calls)"""
        max_assistant_turns = None
        try:
            if config and "configurable" in config:
                max_assistant_turns = config["configurable"].get("max_assistant_turns")
                max_tool_calls = config["configurable"].get("max_tool_call")
        except Exception as e:
            logger.warning(f"Failed to extract max_assistant_turns, max_tool_calls from config: {e}")
        last = state["messages"][-1]
        # print('router:', last)
        # print('--------------------------')
        if hasattr(last, "tool_calls") and len(last.tool_calls) > 0:
            # count previous tool messages to avoid infinite loops
            tool_count = sum(1 for m in state["messages"] if isinstance(m, ToolMessage))
            return tool_count < max_tool_calls
        return False

class ReactAgentLoop(AgentLoopBase):
    # Recursion limit calculation constants
    DEFAULT_MAX_ASSISTANT_TURNS = 25
    MIN_RECURSION_LIMIT = 50
    NODES_PER_TURN = 2  # Each AI turn involves agent + tools nodes
    RECURSION_LIMIT_SAFETY_FACTOR = 1.5  # 50% buffer for edge cases
    MAX_TOOL_CALL = 15

    @classmethod
    def init_class(cls, config, tokenizer, **kwargs):
        if cls._class_initialized:
            return
        cls._class_initialized = True
        print("Performing class-level ReactAgentLoop initialization")
        cls.tokenizer = tokenizer

        # build graph
        cls.graph = cls.build_graph()

    @classmethod
    def build_graph(cls) -> StateGraph:
        workflow = StateGraph(AgentState)

        workflow.add_node("agent", call_model)
        # workflow.add_node("tools", ToolNode(cls.tools))
        workflow.add_node("tools", cls.tool_call)
        workflow.set_entry_point("agent")
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {True: "tools", False: END}
        )

        workflow.add_edge("tools", "agent")
        graph = workflow.compile()
        return graph

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        
        print('-------------in langgraph react agent loop------------')
        messages = list(kwargs["raw_prompt"])
        
        # messages = list(kwargs["prompt"])

        model_path = self.config.actor_rollout_ref.model.path
        model_name = "/".join(model_path.split("/")[-2:])

        rollout = self.config.actor_rollout_ref.rollout
        model = ChatModel(
            model=model_name,
            client=self.server_manager,
            tokenizer=self.tokenizer,
            max_tokens=rollout.response_length,
            max_parallel_calls=rollout.multi_turn.max_parallel_calls,
            tool_parser=rollout.multi_turn.format,
        )

        model = model.bind_tools(self.tools, tool_choice="any")

        # Calculate recursion_limit dynamically based on max_assistant_turns
        max_assistant_turns = (
            rollout.multi_turn.max_assistant_turns
            if rollout.multi_turn.max_assistant_turns
            else self.DEFAULT_MAX_ASSISTANT_TURNS
        )

        # Formula: nodes_per_turn * max_turns * safety_buffer, with minimum threshold
        recursion_limit = max(
            self.MIN_RECURSION_LIMIT,
            int(max_assistant_turns * self.NODES_PER_TURN * self.RECURSION_LIMIT_SAFETY_FACTOR),
        )
        logger.info(f"Configured recursion_limit={recursion_limit} (max_assistant_turns={max_assistant_turns})")

        config = {
            "configurable": {
                "model": model,
                "sampling_params": sampling_params,
                "max_user_turns": rollout.multi_turn.max_user_turns,
                "max_assistant_turns": rollout.multi_turn.max_assistant_turns,
                "max_tool_call": self.MAX_TOOL_CALL,
            },
            "recursion_limit": recursion_limit,
        }

        # TODO: how to handle multiple trajectories in an graph invocation?
        # Each graph node may has its own LLM calls and state, e.g:
        # https://github.com/google-gemini/gemini-fullstack-langgraph-quickstart
        try:
            # state = await self.graph.ainvoke(input={"messages": messages}, config=config)
            input_messages = [HumanMessage(content=messages[0]['content'])]
            input_messages = {"messages": input_messages}
            state = await self.graph.ainvoke(input_messages, config=config)
            logger.info(f"Agent loop execution state succeed")
        except Exception as e:
            logger.error(f"Agent loop execution failed: {type(e).__name__}: {e}")
            logger.error("Attempting to recover by extracting last valid trajectory.")

            # Strategy: Find the last valid AI message with complete metadata
            # This preserves any partial progress made before the error
            message_input = messages
            messages = [HumanMessage(content=messages[0]['content'])]
            last_valid_ai_message = None
            for msg in reversed(messages):
                if (
                    hasattr(msg, "type")   
                    and msg.type == "ai"
                    and hasattr(msg, "response_metadata")
                    and "prompt_ids" in msg.response_metadata
                    and "response_mask" in msg.response_metadata
                ):
                    last_valid_ai_message = msg
                    break

            if last_valid_ai_message:
                logger.info("Recovered valid trajectory from existing messages.")
                state = {"messages": messages}
            else:
                logger.warning("No valid trajectory found. Creating minimal fallback.")
                fallback_text = "[Agent execution failed - no valid trajectory]"
                tokenized = self.tokenizer(
                    fallback_text,
                    add_special_tokens=False,
                    return_attention_mask=False,
                )
                prompt_ids = tokenized["input_ids"]
                response_len = len(prompt_ids)
                
                fallback_text = message_input[0]['content'] + "[Agent execution failed - no valid trajectory]"
                tokenized = self.tokenizer(
                    fallback_text,
                    add_special_tokens=False,
                    return_attention_mask=False,
                )
                prompt_ids = tokenized["input_ids"]
                fallback_message = AIMessage(
                    content="[Agent execution failed - no valid trajectory]",
                    response_metadata={
                        "request_id": "fallback",
                        # "prompt_ids": [],
                        # "response_mask": [],
                        "prompt_ids": prompt_ids,
                        "response_mask": [1] * response_len,
                    },
                )
                
                state = {"messages": messages + [fallback_message]}

        output = convert_to_agent_output(state["messages"], rollout.response_length)
        return output
    
    @classmethod
    async def tool_call(cls, state: AgentState):
        """Execute tool calls requested by model and return ToolMessage list"""
        last = state["messages"][-1]
        tool_calls = last.tool_calls  # list of dicts: {id, name, args}
        # print('tool_call:', tool_calls)
        results = []
        for t in tool_calls:
            tool_name = t.get("name")
            args = t.get("args", {})
            if tool_name not in cls.tools_by_name:
                res = f"Invalid tool name: {tool_name}"
            else:
                try:
                    # tools return string (we expect JSON string or plain text)
                    res = await cls.tools_by_name[tool_name].ainvoke(args)
                    # Ensure string
                    if not isinstance(res, str):
                        try:
                            res = json.dumps(res, ensure_ascii=False)
                        except Exception:
                            res = str(res)
                except Exception as e:
                    res = f"Error running tool {tool_name}: {e}"
            # Wrap result into ToolMessage so model will receive it on next step
            results.append(ToolMessage(tool_call_id=t["id"], name=tool_name, content=str(res)))
        return {"messages": results}

def extract_tool_sequence(messages):
    sequence = []
    for msg in messages:
        msg_type = msg.__class__.__name__

        if msg_type == "AIMessage":
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                sequence.append("reasoning")
                for t in msg.tool_calls:
                    tool_name = t.get("name", "unknown_tool")
                    sequence.append(tool_name)
            else:
                sequence.append("reasoning")

        elif msg_type == "ToolMessage":
            continue

    return sequence