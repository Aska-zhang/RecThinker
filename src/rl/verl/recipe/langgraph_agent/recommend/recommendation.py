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
from langchain_core.tools import tool

from recipe.langgraph_agent.react_agent_loop import ReactAgentLoop
from recipe.langgraph_agent.recommend.user_tools_withattitude import ProfileSearchTool, HistorySearchTool, SimUserSearchTool, KnowledgeGraphSearchTool, ItemInfoSearchTool


# @tool(parse_docstring=True)
# def calculate(a: int, b: int, operand: str) -> int:
#     """
#     Compute the results using operand with two integers

#     Args:
#         a: the first operand
#         b: the second operand
#         operand: '+' or '-' or '*' or '@'
#     """
#     assert operand in ["+", "-", "*", "@"], f"unknown operand {operand}"
#     if operand == "@":
#         return 3 * a - 2 * b
#     return eval(f"{a} {operand} {b}")


class RecommendationReactAgentLoop(ReactAgentLoop):
    @classmethod
    def init_class(cls, config, tokenizer, **kwargs):
        if hasattr(cls, '_tools_initialized'):
        # if hasattr(cls, 'tools'):
            if cls._tools_initialized:
                print('tool exists!')
                super().init_class(config, tokenizer)
                return
        print('start loading tool!')
        dataset = 'CDs'
        profile_tool = ProfileSearchTool(profiles_path="profiles_path", preload=True)
        history_tool = HistorySearchTool(history_path="history_path", item_info_path="item_info_path", preload=True)
        sim_tool = SimUserSearchTool(sim_path="sim_path", profiles_path="profiles_path", preload=True)
        kg_tool = KnowledgeGraphSearchTool(kg_path="kg_path", profiles_path="profiles_path", preload=True)
        item_tool = ItemInfoSearchTool(item_info_path="item_info_path", item_graph_path="item_graph_path", preload=True)

        print('loading tool finish!')
        cls.tools = [profile_tool, history_tool, sim_tool, kg_tool, item_tool]
        cls.tools_by_name = {t.name: t for t in cls.tools}
        cls._tools_initialized = True
        super().init_class(config, tokenizer)
