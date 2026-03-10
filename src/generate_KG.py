import json
from collections import defaultdict

data_path = "./CDs/"

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

item_relation = load_json(data_path + "item_relation.mem")
item_info = load_json(data_path + "item_info.mem")


item_relation_graph = {}

category_to_items = defaultdict(list)
brand_to_items = defaultdict(list)

for item_id, info in item_info.items():

    title = info.get("title", "")
    category = info.get("category", "no record").strip().split('; ')
    brand = info.get("brand", "no record")

    rel = item_relation.get(str(item_id), {"also_buy": [], "also_view": []})
    also_buy_items = [str(i) for i in rel.get("also_buy", [])]
    also_view_items = [str(i) for i in rel.get("also_view", [])]

    item_relation_graph[item_id] = {
        "also_buy": also_buy_items, #rel.get("also_buy", []),
        "also_view": also_view_items,   #rel.get("also_view", []),
        "belong_to": category if category != "no record" else [],
        "produced_by": [brand] if brand != "no record" else [],
    }

    # if category != "no record":
    #     category_to_items[category].append(item_id)
    if "no record" not in category:
        for cat in category:
            category_to_items[cat].append(item_id)
    if brand != "no record":
        brand_to_items[brand].append(item_id)
print('len(category_to_items):', len(category_to_items))
print('len(brand_to_items):', len(brand_to_items))
print(set(list(category_to_items.keys())) & set(list(brand_to_items.keys())))
print('len(item_relation_graph):', len(item_relation_graph))

for cat, items in category_to_items.items():
    item_relation_graph['Category_' + cat] = {
        "belong_to": items
    }

print('len(item_relation_graph):', len(item_relation_graph))

for br, items in brand_to_items.items():
    item_relation_graph['Brand_' + br] = {
        "produced_by": items
    }
print('len(item_relation_graph):', len(item_relation_graph))

with open(data_path + "item_relation_graph.mem", "w", encoding="utf-8") as f:
    json.dump(item_relation_graph, f, indent=2, ensure_ascii=False)


def load_interaction(path):

    data = []
    with open(path, "r", encoding="utf-8") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            # if len(parts) < 3:
            #     continue
            user = parts[0]
            item = parts[2]  
            history_items = parts[1].split()
            for history_item in history_items:
                hist_item, attitude = history_item.strip().split(":")
                if "dislike" in attitude:
                    continue
                data.append((user, hist_item))

    return data


valid = load_interaction(data_path + "CDs.valid.inter")
test = load_interaction(data_path + "CDs.test.inter")


UIKG_train = defaultdict(set)
UIKG_test = defaultdict(set)

for user, item in valid:
    UIKG_train['User_' + user].add(item)
    UIKG_train['Item_' + item].add(user)

for user, item in test:
    UIKG_test['User_' + user].add(item)
    UIKG_test['Item_' + item].add(user)

UIKG_train = {k: list(v) for k, v in UIKG_train.items()}
UIKG_test = {k: list(v) for k, v in UIKG_test.items()}
print('len(UIKG_train), len(UIKG_test):', len(UIKG_train), len(UIKG_test))
print(set(list(UIKG_test.keys())) - set(list(UIKG_train.keys())))

with open(data_path + "UIKG_train.mem", "w", encoding="utf-8") as f:
    json.dump(UIKG_train, f, indent=2, ensure_ascii=False)

with open(data_path + "UIKG_test.mem", "w", encoding="utf-8") as f:
    json.dump(UIKG_test, f, indent=2, ensure_ascii=False)

