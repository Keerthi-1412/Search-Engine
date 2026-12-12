import os
import json
import requests
from time import time

# Address of the running search engine, e.g. http://<external-ip>:8080
url = os.environ.get('ENGINE_URL', 'http://localhost:8080')

# Quick sanity check of the page view and page rank endpoints
print(requests.post(url + '/get_pageview', json=[12, 23, 22092, 278018]).json())
print(requests.post(url + '/get_pagerank', json=[3434750, 25, 12]).json())

# Training queries mapped to their relevant wiki ids
with open('queries_train.json', 'rt') as f:
    queries = json.load(f)


# Average precision over the top k predictions
def average_precision(true_list, predicted_list, k=40):
    true_set = frozenset(true_list)
    precisions = []
    for i, doc_id in enumerate(predicted_list[:k]):
        if doc_id in true_set:
            precisions.append((len(precisions) + 1) / (i + 1))
    if len(precisions) == 0:
        return 0.0
    return round(sum(precisions) / len(precisions), 3)


# Run every training query and record its time and AP@40
qs_res = []
for q, true_wids in queries.items():
    duration, ap = None, None
    t_start = time()
    try:
        res = requests.get(url + '/search', {'query': q}, timeout=35)
        duration = time() - t_start
        if res.status_code == 200:
            pred_wids, _ = zip(*res.json())
            ap = average_precision(true_wids, pred_wids)
            print(f"[{q}] time: {duration:.2f}s  AP@40: {ap}")
    except Exception:
        pass
    qs_res.append((q, duration, ap))
