import sys, json
F = "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/results/weight_space_programming_2026-12/agent_lib/audit_inputs/train_audit_items.jsonl"
a, b = int(sys.argv[1]), int(sys.argv[2])   # item index range [a, b], clipped to PART 1 (0..480)
b = min(b, 480)
with open(F) as f:
    for i, line in enumerate(f):
        if i > 480 or i > b: break
        if i < a: continue
        x = json.loads(line)
        print(f"## {x['item']} | A={x['candidate_A']} B={x['candidate_B']} | {x['duration_s']}s")
        print(f"title: {x['title']}\ntags: {x['tags']}\ndesc: {(x['description'] or '').strip()}\n")
