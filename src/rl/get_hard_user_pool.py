import json

path = '../output/CDs/CDs.notbest_reasoning.jsonl'

hard_sample_user_set = []
with open(path, "r") as f:
    for line in f:
        obj = json.loads(line)
        user = obj["user_id"]
        hard_sample_user_set.append(user)
with open("../output/CDs/hard_sample_user.json", "w") as f:
    json.dump(hard_sample_user_set, f, indent=4)