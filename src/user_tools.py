from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, Optional, Dict, Any, List, Tuple
import pickle
import os
import json
import asyncio
from collections import defaultdict

# ---------- Input schemas ----------

class ProfileToolInput(BaseModel):
    user_id: str = Field(..., description="user id to lookup (string)")


class HistoryToolInput(BaseModel):
    user_id: str = Field(..., description="user id to lookup (string)")
    k: Optional[int] = Field(10, description="number of recent items to return per page")
    cursor: Optional[int] = Field(0, description="cursor: number of items already returned (0 means start from most recent)")

class SimUserToolInput(BaseModel):
    user_id: str = Field(..., description="user id to lookup")
    limit: Optional[int] = Field(10, description="max number of similar users to return")
    
class ItemInfoToolInput(BaseModel):
    item_id: str = Field(..., description="The ID of the item to retrieve information and related items for")
    k_rel: Optional[int] = Field(5, description="Maximum number of highly related items to return")

class KGSearchToolInput(BaseModel):
    user_id: str = Field(..., description="user id to lookup in the Knowledge Graph.")
    limit: Optional[int] = Field(5, description="Maximum number of related user knowledge to return")


# ---------- Helper functions ----------

def _safe_load_pickle(path: str):
    if not os.path.exists(path):
        print('error!!!! no such file:', path)
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

def _safe_load_json(path: str):
    if not os.path.exists(path):
        print('error!!!! no such file:', path)
        return None
    with open(path, "rb") as f:
        return json.load(f)

def _to_json_str(obj):
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        # fallback: convert repr
        return json.dumps({"repr": repr(obj)}, ensure_ascii=False)


# ---------- Tools ----------

class ProfileSearchTool(BaseTool):
    name: str = "user_profile_search"
    description: str = (
        "A tool that retrieves a user's static profile information from the user profile memory. "
        "This information summarizes the user's long-term preferences and attributes related to items, "
        "such as favorite categories, genres, or item features. "
        "Useful for when you need the user's basic or long-term interest information "
        "to judge which candidate items match their general preferences.\n\n"
        "Input:\n"
        "- 'user_id': the ID of the user whose profile should be retrieved.\n"
        "Output:"
        "A Python dict with the following keys:\n"
        "- 'profile': a textual summary of the user's profile, describing general preferences "
        "and tendencies (e.g., preferred item categories, long-term interests)."
    )
    args_schema: Type[BaseModel] = ProfileToolInput
    profiles_path: str = "user_profiles.pkl"
    _profiles: Dict[str, Any] = {}
    _loaded: bool = False

    def __init__(self, profiles_path: str = "user_profiles.pkl", preload: bool = True):
        super().__init__()
        self.profiles_path = profiles_path
        if preload:
            self._load()

    def _load(self):
        data = _safe_load_pickle(self.profiles_path)
        if isinstance(data, dict):
            self._profiles = data
        else:
            self._profiles = {}
        self._loaded = True

    def reload(self):
        """Reload profiles from disk (manual)."""
        self._load()

    def _run(self, user_id: str) -> str:
        # self._profiles.get(user_id, "No profile found.")
        if user_id in self._profiles:
            val = self._profiles[user_id]
            # return _to_json_str({"user_id": user_id, "profile": val}) #if as_json else val
            return _to_json_str({"profile": val}) #if as_json else val
        else:
            # return _to_json_str({"user_id": user_id, "profile": None, "note": "No exact match"}) #if as_json else None
            return _to_json_str({"profile": None, "note": "No exact match"}) #if as_json else None

    async def _arun(self, *args, **kwargs):
        return await asyncio.to_thread(self._run, *args, **kwargs)


class HistorySearchTool(BaseTool):
    name: str = "user_history_search"
    description: str = (
        "A tool that retrieves a user's past interaction history from the user interaction memory. "
        "This is used to understand short-term interests and behavioral trends for recommendation reasoning. "
        "The tool supports paged queries to allow incremental retrieval of the user's history."
        "Useful for when you need to examine what items or content the user has recently interacted with, "
        "in order to identify their current or short-term preferences.\n\n"
        "Input:\n"
        "- 'user_id' (str): the ID of the user whose history should be retrieved.\n"
        "- 'cursor' (int): optional; indicates where to continue retrieving from in the user's history.\n"
        "- 'k' (int): optional; the number of historical items to retrieve in this query (default 10).\n\n"
        "Output:\n"
        "A Python dict with the following keys:\n"
        "- 'items': a list of items (each represented with title and category, and user's attitude towards it, including like and dislike) that the user has interacted with.\n"
        "- 'next_cursor': an integer representing the new position for subsequent retrieval (if available).\n"
        "- 'done': a boolean flag indicating whether the entire history has been retrieved."
    )
    args_schema: Type[BaseModel] = HistoryToolInput
    history_path: str = "user_history.mem"
    item_info_path: str = "item_info.mem"

    _history: Dict[str, List[str]] = {}
    _item_info: Dict[str, Dict[str, Any]] = {}
    _loaded: bool = False

    def __init__(self, history_path: str = "user_history.mem", item_info_path: str = "item_info.mem",
                 preload: bool = True):
        super().__init__()
        self.history_path = history_path
        self.item_info_path = item_info_path
        self._loaded = False
        if preload:
            self._load()

    def _load(self):
        hist = _safe_load_json(self.history_path)
        items = _safe_load_json(self.item_info_path)
        self._history = hist if isinstance(hist, dict) else {}
        self._item_info = items if isinstance(items, dict) else {}
        self._loaded = True

    def reload(self):
        """Reload both history and item_info from disk."""
        self._load()

    def _get_recent_slice(self, user_id: str, k: int, cursor: int) -> Tuple[List[Dict[str, Any]], int, bool]:
        """
        Return up to k items for user_id starting from most recent, given cursor.
        cursor = how many items already returned in previous pages (0 means none yet).
        We treat the list as chronological and consider the last elements most recent.
        Returns (items_list, next_cursor, done)
        items_list: list of dicts: {item_id, title, category, user's attitude}
        """
        if user_id not in self._history:
            return [], cursor, True
        all_items_withattitude = list(self._history[user_id])  
        n = len(all_items_withattitude)
        # Most recent are at the end. define start = n - cursor - 1 (index of next most-recent unread)
        start_idx = n - 1 - cursor
        if start_idx < 0:
            return [], cursor, True
        end_idx = max(start_idx - k + 1, 0)
        # slice from end_idx .. start_idx inclusive
        slice_ids = all_items_withattitude[end_idx:start_idx + 1]
        # we want most recent first -> reverse slice
        slice_ids = list(reversed(slice_ids))
        mapped = []
        for iid_withatt in slice_ids:
            # iid = iid_withatt.split(":")[0]  # remove attitude suffix if any
            # att = iid_withatt.split(":")[1]  # remove attitude suffix if any
            iid = iid_withatt  # remove attitude suffix if any
            att = 'like'  # remove attitude suffix if any
            s_iid = str(iid)
            info = self._item_info.get(s_iid, {})
            mapped.append({
                "item_id": s_iid,
                "title": info.get("title") if isinstance(info, dict) else None,
                "category": info.get("category") if isinstance(info, dict) else None,
                "user's attitude": att
            })
        # next_cursor increases by number of returned items
        next_cursor = cursor + len(slice_ids)
        done = (next_cursor >= n)
        return mapped, next_cursor, done

    def _run(self, user_id: str, k: int = 10, cursor:int =0) -> str:
        """Return the last k interacted items (title + category)."""
        if not user_id:
            return "Error: user_id is required."
        # hist = self._history.get(user_id, [])
        items_slice, next_cursor, done = self._get_recent_slice(user_id, k, cursor)
        out = {
            "items": items_slice,
            "next_cursor": next_cursor,
            "done": bool(done)
        }
        return _to_json_str(out) #if as_json else out

    async def _arun(self, *args, **kwargs):
        return await asyncio.to_thread(self._run, *args, **kwargs)


class SimUserSearchTool(BaseTool):
    name: str = "similar_users_search"
    description: str = (
        "A tool that retrieves profiles of users most similar to the target user from the similar-user memory. "
        "It supplements the target user's information when the user's own profile or history is insufficient, "
        "helping infer collaborative preferences and interests shared by similar users.\n\n"
        "Input:\n"
        "- 'user_id' (str): the ID of the target user whose similar users should be retrieved.\n"
        "- 'limit' (int): optional; the maximum number of similar users to return (default ≤ 10).\n\n"
        "Output:\n"
        "A Python dict with the following keys:\n"
        "- 'similar_users': a list of dicts, each containing:\n"
        "    * 'user_id': the ID of a similar user.\n"
        "    * 'profile': a brief textual description of that user's profile or preferences."
    )
    args_schema: Type[BaseModel] = SimUserToolInput
    sim_path: str = "sim_user.mem"
    profiles_path: str = "user_profiles.pkl"

    _sim: Dict[str, Dict[str, List[str]]] = {}
    _profiles: Dict[str, Any] = {}
    _loaded: bool = False
    

    def __init__(self, sim_path: str = "sim_user.mem", profiles_path: str = "user_profiles.pkl", preload: bool = True):
        super().__init__()
        self.sim_path = sim_path
        self.profiles_path = profiles_path
        self._loaded = False
        if preload:
            self._load()

    def _load(self):
        sim = _safe_load_json(self.sim_path)
        profiles = _safe_load_pickle(self.profiles_path)
        self._sim = sim if isinstance(sim, dict) else {}
        self._profiles = profiles if isinstance(profiles, dict) else {}
        self._loaded = True

    def reload(self):
        self._load()

    def _run(self, user_id: str, limit: int = 10) -> str:
        mode = "hybrid"
        if not user_id:
            return "Error: user_id is required."
        # find the dictionary for given mode
        mode_dict = self._sim.get(mode)
        if mode_dict is None:
            # fallback: try to merge modes
            merged = {}
            for m in ("hybrid", "dense", "sparse"):
                d = self._sim.get(m)
                if isinstance(d, dict):
                    merged.update(d)
            mode_dict = merged
        # get similar user ids list
        sim_list = mode_dict.get(user_id, []) if isinstance(mode_dict, dict) else []
        sim_list = sim_list[:limit]
        # fetch profiles for sim users
        sim_profiles = []
        for sid in sim_list:
            prof = self._profiles.get(str(sid))
            sim_profiles.append({"user_id": str(sid), "profile": prof})
        out = {
            "similar_users": sim_profiles
        }
        return _to_json_str(out) #if as_json else out

    async def _arun(self, *args, **kwargs):
        return await asyncio.to_thread(self._run, *args, **kwargs)

class KnowledgeGraphSearchTool(BaseTool):
    name: str = "knowledge_graph_search"
    description: str = (
        "A tool that uses the Knowledge Graph to find the user's related information "
        "based on similar interaction patterns (i.e., users who have interacted with many of the same items). "
        "It applies a voting-like mechanism (by counting shared items) to identify relevant users "
        "and returns their static profile information to supplement the target user's context. "
        "Useful for collaborative inference when the user's direct profile or history is limited.\n\n"
        "Input:\n"
        "- 'user_id' (str): the ID of the target user.\n"
        "- 'limit' (int): optional; the maximum number of related user information to return (default 10).\n\n"
        "Output:\n"
        "A Python dict with the following key:\n"
        "- 'related_user_information': a list of dicts, each containing 'user_id' and the 'profile' text of a related user information."
    )

    args_schema: Type[BaseModel] = KGSearchToolInput

    kg_path: str = "UIKG.mem"
    profiles_path: str = "user_profiles.pkl"
    _kg: Dict[str, List[str]] = {}
    _profiles: Dict[str, Any] = {}
    _loaded = False

    def __init__(self, kg_path: str = "UIKG.mem", profiles_path: str = "user_profiles.pkl", preload: bool = True):
        super().__init__()
        self.profiles_path = profiles_path
        self.kg_path = kg_path
        if preload:
            self._load()

    def _load(self):
        self._kg = _safe_load_json(self.kg_path) or {}
        self._profiles = _safe_load_pickle(self.profiles_path) or {}
        self._loaded = True

    def _run(self, user_id: str, limit: int = 5) -> str:    #相当于只用了两跳的path
        
        target_items = set(self._kg.get('User_' + user_id, []))
        if not target_items:
            # return _to_json_str({"similar_users": [], "note": "Target user has no interactions in KG."})
            return _to_json_str({"related_user_information": [f'no related items for user {user_id}']})

        vote = defaultdict(int)

        # for iid in recent_items:
        for iid in target_items:
            for u in self._kg.get('Item_' + iid, []):
                if u != user_id:
                    vote[u] += 1

        ranked_users = sorted(vote.items(), key=lambda x: x[1], reverse=True)[:limit]

        results = []
        for uid, _ in ranked_users:
            results.append({
                "user_id": str(uid),
                "profile": self._profiles.get(str(uid), 'no profile found.')
            })

        return _to_json_str({"related_user_information": results})

    async def _arun(self, *args, **kwargs):
        return await asyncio.to_thread(self._run, *args, **kwargs)


class ItemInfoSearchTool(BaseTool): 
    name: str = "item_info_search"
    description: str = (
        "A critical tool for deep item analysis. It retrieves detailed information about a specific item, "
        "including its basic attributes and a set of highly related items. "
        "Related items are identified from the Item Relation Graph with the relation like (also_buy, also_view, same_category, same_brand) and a weighted scoring mechanism. "
        "This tool is useful when the agent wants to deeply understand a candidate item or a user's historical item, "
        "or explore its local neighborhood to support multi-step reasoning and perform a more precise match against user preferences.\n\n"
        "Input:\n"
        "- 'item_id' (str): the ID of the item to look up.\n"
        "- 'k_rel' (int): optional; maximum number of related items for the input item to return (default 5).\n\n"
        "Output:\n"
        "A Python dict with the following keys:\n"
        "- 'item_attributes': A dict containing the primary item info of the queried item (title, category, brand, price, description).\n"
        "- 'related_items': A list of dicts of related items, each with item_id, title, category, brand, "
        "and matched relations (e.g., items frequently bought together, or belonging to the same brand/category)."
    )

    args_schema: Type[BaseModel] = ItemInfoToolInput

    item_info_path: str = "item_info.mem"
    item_graph_path: str = "item_relation_graph.mem"

    _item_info: Dict[str, Dict[str, Any]] = {}
    _graph: Dict[str, Dict[str, Any]] = {}
    _loaded: bool = False

    def __init__(self, item_info_path: str = "item_info.mem", item_graph_path: str = "item_relation_graph.mem", preload: bool = True):
        super().__init__()
        self.item_info_path = item_info_path
        self.item_graph_path = item_graph_path
        if preload:
            self._load()

    def _load(self):
        self._item_info = _safe_load_json(self.item_info_path) or {}
        self._graph = _safe_load_json(self.item_graph_path) or {}
        self._loaded = True

    def reload(self):
        self._load()

    def _run(self, item_id: str, k_rel: int = 5) -> str:
        if not item_id:
            return _to_json_str({"error": "item_id is required."})

        item_id = str(item_id)

        # ---------- 1. basic item info ----------
        base_info = self._item_info.get(item_id, {})
        if item_id not in self._item_info:
            print("warning (base info): item_id not found in item_info:", item_id)
        item_block = {
            "item_id": item_id,
            "title": base_info.get("title"),
            "category": base_info.get("category"),
            "brand": base_info.get("brand", 'no brand'),
            "price": base_info.get("price", 'no record'),
            "description": base_info.get("description", 'no description'),
        }
        if "brand" not in base_info:
            item_block.pop("brand")
        if "price" not in base_info:
            item_block.pop("price")
        if "description" not in base_info:
            item_block.pop("description")

        # ---------- 2. expand related items ----------
        node = self._graph.get(item_id, {})
        score = defaultdict(int)
        matched_rel = defaultdict(set)

        for rel, w in [
            ("also_buy", 3),
            ("also_view", 2),
            ("belong_to", 1),
            ("produced_by", 1),
        ]:
            if rel in ["also_buy", "also_view"]:
                for x in node.get(rel, []):
                    if x != item_id:
                        score[x] += w
                        matched_rel[x].add(rel)
            elif rel in ["produced_by"]:
                attrs = node.get(rel, '')    #brand name list
                for attr in attrs:    #brand name
                    rel2 = self._graph.get('Brand_' + attr, '')    
                    for x in rel2.get(rel, []):   
                        if x != item_id:
                            score[x] += w
                            matched_rel[x].add(rel)
            elif rel in ["belong_to"]:
                attrs = node.get(rel, '')    #category name list
                for attr in attrs:    #category name
                    rel2 = self._graph.get('Category_' + attr, '') # relation
                    for x in rel2.get(rel, []):   # item ids
                        if x != item_id:
                            score[x] += w
                            matched_rel[x].add(rel)

        ranked = sorted(score.items(), key=lambda x: x[1], reverse=True)[:k_rel]

        related_items = []
        for rid, _ in ranked:
            info = self._item_info.get(str(rid), {})
            if str(rid) not in self._item_info:
                print("warning (related_item info): item_id not found in item_info:", str(rid))
            if "brand" not in info:
                related_items.append({
                "item_id": str(rid),
                "title": info.get("title"),
                "category": info.get("category"),
                "matched_relations": list(matched_rel[rid])
            })
            else:
                related_items.append({
                    "item_id": str(rid),
                    "title": info.get("title"),
                    "category": info.get("category"),
                    "brand": info.get("brand", 'no brand'),
                    "matched_relations": list(matched_rel[rid])
                })

        return _to_json_str({
            "item_attributes": item_block,
            "related_items": related_items
        })

    async def _arun(self, *args, **kwargs):
        return await asyncio.to_thread(self._run, *args, **kwargs)
