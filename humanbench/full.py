"""Run and resume the 400-item, three-provider Turing Jest comparison."""
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .turing_jest import (HUMAN, STIMULI, MODELS, PROMPT, OUTPUT_LIMIT,
                                  evaluate, item_key, load_credentials, pinned_rows)

def main():
    Path("results").mkdir(exist_ok=True)
    rows = pinned_rows(STIMULI)
    humans = defaultdict(list)
    for trial in pinned_rows(HUMAN):
        if trial['StimType'] != 'catch':
            humans[item_key(trial['Sentence'], trial['ComprehensionQuestion'])].append(int(trial['Match']))
    assert len(rows) == 400 and len({r['Exp Code'] for r in rows}) == 400
    inputs = [(r, humans[item_key(r['Sentence'], r['Answer'])]) for r in rows]
    assert all(h for _, h in inputs) and sum(len(h) for _, h in inputs) == 9480
    keys = load_credentials(Path('.env'))
    def run(provider):
        key, model = MODELS[provider]
        if provider == 'openai':
            model = 'gpt-6.2-astra'
        credential = keys.get(key) or os.environ[key]
        path = Path('results') / (model + '.jsonl')
        previous = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        done = {r['item_id'] for r in previous if r['status'] in ('scored', 'invalid_answer')}
        pending = [(row, h) for row,h in inputs if row['Exp Code'] not in done]
        def call(pair):
            result = evaluate(model, credential, *pair, provider)
            result['timestamp'] = datetime.now(timezone.utc).isoformat()
            return result
        with path.open('a', buffering=1) as stream:
            for offset in range(0,len(pending),12):
                chunk = pending[offset:offset+12]
                with ThreadPoolExecutor(max_workers=6) as pool:
                    results = list(pool.map(call,chunk))
                for result in results:
                    stream.write(json.dumps(result)+'\n')
                statuses = Counter(r['status'] for r in results)
                if all(r['status'] == 'http_error' for r in results):
                    print(provider, statuses, flush=True)
                    break
    protocol = dict(prompt=PROMPT, output_token_cap=OUTPUT_LIMIT, effort="low", dataset_blobs=dict([HUMAN,STIMULI]))
    Path('results/full-protocol.json').write_text(json.dumps(protocol,indent=2))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, MODELS))

if __name__ == '__main__':
    main()
