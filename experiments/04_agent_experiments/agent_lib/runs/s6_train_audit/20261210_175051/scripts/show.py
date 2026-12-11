import sys, json
P="/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/results/weight_space_programming_2026-12/agent_lib/audit_inputs/train_audit_items.jsonl"
a, b = int(sys.argv[1]), int(sys.argv[2])
for i, line in enumerate(open(P), 1):
    if i < a: continue
    if i > b: break
    d = json.loads(line)
    desc = (d.get("description") or "").replace("\n"," ")
    if len(desc) > 350: desc = desc[:350] + "…"
    print(f'{d.get("item")} | {d.get("candidate_A")} vs {d.get("candidate_B")} | {d.get("duration_s")}s | T: {d.get("title")} | tags: {d.get("tags")} | D: {desc}')
