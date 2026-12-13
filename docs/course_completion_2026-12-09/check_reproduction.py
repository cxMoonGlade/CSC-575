"""Check existing course deliverables without inference, fitting or rescoring."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen
import re

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MAIN = ROOT / '.venv/bin/python'
EXTERNAL = ROOT.parent / '.venv-strumming/bin/python'
RESEARCH = ROOT / 'docs/research/whole_change_2026-12-08'
CHECKS = []


def read(path):
    return json.loads((ROOT / path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(name, function):
    start = time.perf_counter()
    try:
        detail = function()
        item = dict(name=name, status='passed', detail=detail)
    except Exception as error:
        item = dict(name=name, status='failed', error=repr(error))
    item['wall_seconds'] = time.perf_counter() - start
    CHECKS.append(item)


def command(args, env=None):
    run = subprocess.run([str(x) for x in args], cwd=ROOT,
                         env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', **(env or {})},
                         text=True, capture_output=True, timeout=60)
    result = dict(argv=[str(x) for x in args], environment_overrides=env or {},
                  exit_code=run.returncode, stdout=run.stdout, stderr=run.stderr)
    if run.returncode:
        raise RuntimeError(json.dumps(result))
    return result


def controlled():
    folder = ROOT / 'results/controlled_study'
    complete = read('results/controlled_study/completed.json')
    for key, name in [('result_sha256', 'confirmation_per_sequence.csv'),
                      ('selection_sha256', 'selection.json'), ('protocol_sha256', 'protocol.json')]:
        assert sha(folder / name) == complete[key], name
    audit = read('docs/research/finalization_2026-12-03/controlled_validation.json')
    assert audit['status'] == 'passed' and complete['sequences'] == 1728
    return dict(confirmation_sequences=complete['sequences'], completion_hashes_checked=3,
                saved_independent_audit_status=audit['status'])


def strumming():
    manifest = read('docs/datasets/klangio_gst/manifest.json')
    rows = manifest['records']
    assert len(rows) == 16
    for row in rows:
        assert sha(ROOT / row['annotation']) == row['annotation_sha256']
        for channel in ('phone_audio', 'line_audio'):
            assert (ROOT / row[channel]).is_file()
    freeze = read('results/strumming_comparison/confirmation_freeze.json')
    for path, expected in freeze['sources'].items():
        assert sha(ROOT / path) == expected, path
    table = []
    for filename in ('summary.csv', 'hybrid_summary.csv'):
        with (ROOT / 'results/strumming_comparison/confirmation' / filename).open() as stream:
            table.extend({k: r[k] for k in ('method', 'duration_accuracy', 'stable_switches',
                                           'change_matches', 'change_reference_count')}
                         for r in csv.DictReader(stream) if r['channel'] == 'pooled')
    prior = read('results/strumming_comparison/reproduction_check.json')
    assert prior['status'] == 'passed'
    return dict(performances=len(rows), audio_files_present=32,
                audio_contents_rehashed=False, frozen_sources_checked=len(freeze['sources']),
                pooled_saved_rows=table, saved_reproduction_status=prior['status'])


def sequence_summary():
    root = 'results/whole_change/structured_sequence/'
    manifest = read(root + 'manifest.json')
    conditional = read(root + 'evaluation/summary.json')
    output = read(root + 'full_output/summary.json')
    assert len(manifest['records']) == 418 and len(manifest['groups']) == 145
    assert conditional['primary_passes'] is True and output['joint_candidate_passes'] is False
    audits = {}
    for name in ('structured_sequence_audit', 'structured_sequence_output_audit'):
        path = ROOT / 'results/whole_change' / name / 'run.json'
        audits[name] = dict(status=read(str(path))['status'], sha256=sha(path))
        assert audits[name]['status'] == 'passed'
    return dict(records=418, groups=145, native_cells=sum(r['event_count'] for r in manifest['records']),
                conditional=[{k: v for k, v in r.items() if k != 'omissions'}
                             for r in conditional['datasets']],
                full_output=[r for r in output['rows'] if r['level'] == 'dataset'],
                saved_audits=audits, metrics_recomputed=False)


class QuietHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, *args):
        pass


def demonstrations():
    index = ROOT / 'results/strumming_comparison/presentation/index.html'
    examples = sorted(set(re.findall(r'href="([^"]+\.html)"', index.read_text())))
    pages = [ROOT / 'results/root_optimization/demo_projection/playback.html',
             ROOT / 'results/controlled_study/demo/playback.html', index]
    pages.extend(index.parent / p for p in examples)
    server = ThreadingHTTPServer(('127.0.0.1', 0), QuietHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f'http://127.0.0.1:{server.server_port}/'
    records = []
    try:
        for page in pages:
            content = page.read_text()
            audio = []
            for payload in re.findall(r'data:audio/wav;base64,([A-Za-z0-9+/=]+)', content):
                raw = base64.b64decode(payload, validate=True)
                decoder = "import sys,io,json,soundfile as sf;a,s=sf.read(io.BytesIO(sys.stdin.buffer.read()),always_2d=True);assert len(a)>0;print(json.dumps({'frames':len(a),'sample_rate':s,'channels':a.shape[1],'seconds':len(a)/s}))"
                decoded = subprocess.run([str(MAIN), '-c', decoder], input=raw,
                                         capture_output=True, timeout=15)
                assert decoded.returncode == 0, decoded.stderr.decode()
                audio.append(json.loads(decoded.stdout))
            missing = []
            for ref in re.findall(r'(?:src|href)=["\']([^"\']+)', content):
                parsed = urlsplit(ref)
                if parsed.scheme or parsed.netloc or not parsed.path:
                    continue
                target = (ROOT / unquote(parsed.path).lstrip('/') if parsed.path.startswith('/')
                          else page.parent / unquote(parsed.path))
                if not target.exists():
                    missing.append(ref)
            assert not missing, (str(page), missing)
            with urlopen(base_url + page.relative_to(ROOT).as_posix(), timeout=5) as response:
                served = response.read()
                assert response.status == 200 and hashlib.sha256(served).hexdigest() == sha(page)
            records.append(dict(path=str(page.relative_to(ROOT)), sha256=sha(page),
                                http_status=200, embedded_wav=audio, missing_local_assets=missing))
        browser = Path('/tmp/csc475_browsers/chromium-1248/chrome-linux64/chrome')
        playwright = Path('/tmp/ah-visual-browser-20261019/node_modules/playwright')
        browser_result = dict(status='not_available', manual_listening=False)
        if browser.exists() and playwright.exists():
            js = r"""
const {chromium}=require(process.argv[1]);
(async()=>{const browser=await chromium.launch({executablePath:process.argv[2],headless:true,args:['--no-sandbox']});
const rows=[];for(const url of JSON.parse(process.argv[3])){const page=await browser.newPage();const errors=[];
page.on('pageerror',e=>errors.push(String(e)));await page.goto(url);await page.waitForFunction(()=>{const a=document.querySelector('audio');return a&&a.readyState>=1;});
const before=await page.locator('audio').first().evaluate(a=>({duration:a.duration,readyState:a.readyState}));
await page.locator('audio').first().evaluate(async a=>{a.currentTime=0;await a.play();});
await page.waitForTimeout(300);const after=await page.locator('audio').first().evaluate(a=>{const t=a.currentTime;a.pause();return t;});
if(errors.length||!(after>0))throw Error(JSON.stringify({errors,after}));rows.push({url,before,advanced_seconds:after,errors});await page.close();}
await browser.close();console.log(JSON.stringify({status:'passed',pages:rows,manual_listening:false}));})().catch(e=>{console.error(e);process.exit(1);});
"""
            urls = [base_url + records[i]['path'] for i in (0, 1, 3)]
            node = playwright.parent / 'node/bin/node'
            libraries = playwright.parent.parent / 'libs/usr/lib/x86_64-linux-gnu'
            browser_result = command([str(node) if node.exists() else 'node', '-e', js,
                                      str(playwright), str(browser), json.dumps(urls)],
                                     {'LD_LIBRARY_PATH':str(libraries)})
        return dict(pages=records, browser=browser_result, manual_listening=False)
    finally:
        server.shutdown()
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Write a new check record; refuses to overwrite.')
    parser.add_argument('--append', action='store_true', help='Preserve earlier attempts inside the same check record.')
    args = parser.parse_args()
    previous = None
    if args.output and args.output.exists() and not args.append:
        parser.error('Choose a new check record.')
    if args.output and args.output.exists():
        previous = json.loads(args.output.read_text())
    started = time.perf_counter()
    versions = "import sys,importlib.metadata as m,json;print(json.dumps({'python':sys.version,'packages':{k:m.version(k) for k in ['numpy','scipy','librosa','mir_eval','soundfile','numba','llvmlite']}}))"
    for label, python in [('main', MAIN), ('external', EXTERNAL)]:
        check(label + '_versions', lambda p=python: command([p, '-c', versions]))
        check(label + '_pip_check', lambda p=python: command([p, '-m', 'pip', 'check']))
    for module in ('chordrec.note_predict', 'chordrec.controlled', 'chordrec.strum_data'):
        check(module + '_help', lambda m=module: command([MAIN, '-m', m, '--help']))
    check('strumming_replay_help', lambda: command([MAIN, 'docs/research/strumming_comparison_2026-12-04/reproduce.py', '--help']))
    check('sequence_workflow_help', lambda: command([EXTERNAL, RESEARCH/'structured_sequence.py', '--help']))
    check('released_source_and_checkpoint', lambda: command([MAIN, 'docs/research/strumming_comparison_2026-12-04/external/restore.py', '--verify-only']))
    check('controlled_completion', controlled)
    check('strumming_saved_comparison', strumming)
    check('sequence_saved_results', sequence_summary)
    code = "import json;from pathlib import Path;import structured_sequence as s;p=Path('results/whole_change/structured_sequence');m,f=s.check(p);a={n:len(s.verify_marker(p,n)['artifacts']) for n in ['observation','target','prediction','evaluation','full_output']};print(json.dumps({'records':len(m['records']),'groups':len(m['groups']),'inputs':len(f['inputs']),'stage_artifact_counts':a,'refitting':False,'rescoring':False}))"
    check('sequence_frozen_sources_inputs_and_outputs', lambda: command([EXTERNAL, '-c', code], {'PYTHONPATH':str(RESEARCH)}))
    check('existing_demonstrations', demonstrations)
    result = dict(status='passed' if all(c['status']=='passed' for c in CHECKS) else 'failed',
                  recorded_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  purpose='Course delivery checks only; no new inference, fitting, metric scoring or downloads.',
                  root=str(ROOT), script_sha256=sha(__file__), checks=CHECKS,
                  wall_seconds=time.perf_counter()-started,
                  scope_limits=['No clean environment installation', 'No complete workflow rerun',
                                'No manual listening or annotation review', 'No external URL availability check'])
    if args.output:
        if previous:
            earlier = previous.pop('previous_runs', [])
            result['previous_runs'] = earlier + [previous]
        args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ('status','recorded_utc','wall_seconds')}))
    print(json.dumps([{'name':c['name'],'status':c['status']} for c in CHECKS]))
    raise SystemExit(0 if result['status']=='passed' else 1)


if __name__ == '__main__':
    main()
