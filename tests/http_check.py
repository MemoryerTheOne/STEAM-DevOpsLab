"""Run against either PHP directly or the public Nginx gateway."""
import json
import sys
from urllib.request import Request, urlopen
from urllib.error import HTTPError

base = sys.argv[1]
origin = 'http://localhost:4200'


def request(route, method='GET', body=None, status=200, source=origin):
    req = Request(base + route, method=method, headers={
        'Origin': source, 'Content-Type': 'application/json'
    }, data=json.dumps(body).encode() if body is not None else None)
    try:
        response = urlopen(req, timeout=55)
    except HTTPError as error:
        response = error
    with response:
        assert response.status == status, (response.status, response.read())
        allowed = response.headers.get('Access-Control-Allow-Origin')
        assert allowed == (origin if origin == source else None)
        if status != 204:
            return json.load(response)


request('run', 'OPTIONS', status=204)
request('run', 'OPTIONS', status=204, source='https://invalid.example')
assert request('health')['csv_exists']
summary = request('summary')
assert summary['total_rows'] == request('csv')['count'] > 0
request('run', 'POST', {'rounds': 500}, 422)
request('run', status=405)
if '--model' in sys.argv:
    results = request('results')
    assert len(results['ablations']) == 7
    assert results['initial_inference']['ckpt_loaded']
    run = request('run', 'POST', {'dataset': 'Beauty', 'rounds': 1})
    assert run['recommendations'] and run['round_stats']
print('HTTP checks passed', base)
