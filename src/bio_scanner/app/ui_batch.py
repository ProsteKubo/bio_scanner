"""Screen originals through the UI backend, then fully analyse a bounded shortlist in the UI."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
from queue import PriorityQueue
from threading import Lock, Thread
import time
import urllib.request

from bio_scanner.app.ui_client import analyze_page
from bio_scanner.app.rank import write_outputs, review_ordering
from bio_scanner.quality.usefulness import photo_candidates, assess_candidate, candidate_order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--priority-log', type=Path)
    parser.add_argument('--screen-workers', type=int, default=16)
    parser.add_argument('--screen-profile', default='full-frame', choices=('balanced','full-frame'))
    parser.add_argument('--ui-workers', type=int, default=6)
    parser.add_argument('--wild-limit', type=int, default=200)
    parser.add_argument('--hand-limit', type=int, default=50)
    parser.add_argument('--hours', type=float, default=11.5)
    parser.add_argument('--photo-timeout-minutes', type=float, default=30)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    source = Path('/app/data')
    host = Path('/home/jakito/Downloads/School/BIO/proj/data')
    photos = json.loads(args.inventory.read_text())['images']
    metadata = {}
    for photo in photos:
        path = str(source / Path(photo['relative_path']).relative_to('data'))
        metadata[path] = photo
    rows, screens, enqueued = {}, {}, set()
    lock = Lock()
    queue = PriorityQueue()
    pool_sizes = {pool:sum(p['pool']==pool for p in metadata.values())
                  for pool in ('in-the-wild','hand-datasets')}
    limits = {'in-the-wild':args.wild_limit, 'hand-datasets':args.hand_limit}
    started = time.time()
    deadline = started + args.hours * 3600
    dorsal = {r['imageName'] for r in csv.DictReader((source/'11k-hands/HandInfo.csv').open())
              if r['aspectOfHand'].startswith('dorsal')}
    last_export = [0.]
    state = {'phase':'starting', 'screened':0, 'screen_total':len(metadata), 'full_completed':0,
             'wild_full_limit':args.wild_limit, 'hand_full_limit':args.hand_limit,
             'screen_profile':args.screen_profile, 'full_ui_profile':'balanced',
             'screening_policy':'Existing UI backend, geometry only; shortlist by native pad pixel area. No screening quality scores.',
             'time_budget_hours':args.hours,
             'full_analysis_schedule':'All-candidate pools stream into UI workers during screening, with wild photos and larger native pads first.',
             'note':'Screening is shortlist selection only. Final scores/crops come from the actual UI.'}

    def status():
        state.update(updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                     elapsed_seconds=round(time.time()-started),
                     full_completed=sum(r['status']=='analyzed' for r in rows.values()),
                     full_attempted=len(rows),
                     full_failed=sum(r['status']!='analyzed' for r in rows.values()))
        temporary=output/'status.tmp'
        temporary.write_text(json.dumps(state,indent=2))
        temporary.replace(output/'status.json')

    def publish(force=False):
        if not force and time.time()-last_export[0]<20:return
        successful=[r for r in rows.values() if r['status']=='analyzed']
        # Only actual completed UI analyses appear in this ranking, never screening scores.
        write_outputs(output,successful,source,host)
        compact=[]
        for r in sorted(successful,key=review_ordering):
            a=r['usefulness'];c=a.get('candidate')or{}
            compact.append({'position':r['review_position'],'pool':r['pool'],'dataset':r['dataset'],
                            'group':a['group'],'score':c.get('score'),'source_support':c.get('source_support'),
                            'region':c.get('label'),'method':c.get('score_method'),'reason':a['reason'],
                            'status':r['status'],'error':'','path':r['original'],'link':r['review_link'],
                            'polygon':c.get('source_polygon'),'limitations':[]})
        summary={pool:{'total':sum(r['pool']==pool for r in compact)} for pool in ('in-the-wild','hand-datasets')}
        template=args.template.read_text().replace('<h1>Full photo ranking</h1>','<h1>Verified UI results</h1>')
        template=template.replace('Browse the originals in review order.',
            f"{len(successful)} full UI analyses completed. Screening: {state['screened']}/{state['screen_total']}. Run: {state['phase']}.")
        template=template.replace('distinct originals in the full run','completed UI analyses in this report')
        (output/'gallery-data.json').write_text(json.dumps(compact))
        local=template.replace('__DATA__',json.dumps(compact).replace('<','\\u003c')).replace('__SUMMARY__',json.dumps(summary))
        (output/'index.html').write_text(local)
        from urllib.parse import quote
        web=[{**r,'link':'source-data/'+quote(str(Path(r['path']).relative_to(host)))} for r in compact]
        (output/'web-index.html').write_text(template.replace('__DATA__',json.dumps(web).replace('<','\\u003c')).replace('__SUMMARY__',json.dumps(summary)))
        last_export[0]=time.time()

    def enqueue(path, priority=-1, pixels=0):
        if path not in enqueued:
            enqueued.add(path);queue.put((priority,-pixels,path))

    def enqueue_screened(row):
        if row.get('eligible') and limits[row['pool']]>=pool_sizes[row['pool']]:
            c=row['candidate']
            enqueue(row['path'],priority=0 if row['pool']=='in-the-wild' else 1,
                    pixels=(c.get('width_px')or 0)*(c.get('height_px')or 0))

    def browser_worker():
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,
                args=['--no-sandbox','--disable-dev-shm-usage','--renderer-process-limit=2'])
            try:
                page=browser.new_page()
                while True:
                    _,_,path=queue.get()
                    try:
                        if path is None:return
                        if time.time() >= deadline:continue
                        try:
                            record=analyze_page(page,Path(path),timeout_ms=min(int(args.photo_timeout_minutes*60000),max(1000,int((deadline-time.time())*1000))))
                        except Exception as exc:
                            record={'status':'failed','error':str(exc)}
                        photo=metadata[path]
                        record.update(path=path,size=photo['size'],mtime_ns=photo['mtime_ns'],
                                      dataset=photo['dataset'],pool=photo['pool'])
                        with lock:
                            rows[path]=record
                            with (output/'results.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                            status();publish()
                    finally:queue.task_done()
            finally:browser.close()

    # Resume only verified UI records from this run, never the previous CLI's scores.
    if (output/'results.jsonl').exists():
        for line in (output/'results.jsonl').read_text().splitlines():
            try:
                r=json.loads(line)
                if r.get('analysis_path')=='actual-scanner-ui' and r['status']=='analyzed':
                    rows[r['path']]=r;enqueued.add(r['path'])
            except ValueError:pass
    workers=[Thread(target=browser_worker,daemon=True) for _ in range(args.ui_workers)]
    for worker in workers:worker.start()

    # Earlier candidate filenames are rechecked from scratch in the UI; no old score is reused.
    if args.priority_log and args.priority_log.exists():
        seeds={}
        for line in args.priority_log.read_text().splitlines():
            try:
                r=json.loads(line);seeds[r['path']]=r
            except ValueError:pass
        for r in seeds.values():
            path=r['path'].replace('/input/data/','/app/data/',1)
            if path in metadata and r.get('usefulness',{}).get('group') in {'review_first','possible_detail'}:
                enqueue(path)
    # Include the known false-pattern case as a real negative regression, not a training example.
    for path in metadata:
        if path.endswith('/pexels-33554029.jpg'):enqueue(path)

    def screen(path):
        photo=metadata[path]
        base={'path':path,'dataset':photo['dataset'],'pool':photo['pool'],'full_analysis':False}
        if photo['dataset'] in {'freihand','coco-hand'}:
            return {**base,'eligible':False,'reason':'Dataset is not offered for fingerprint analysis by the UI.'}
        if photo['dataset']=='11k-hands' and Path(path).name in dorsal:
            return {**base,'eligible':False,'reason':'Dataset annotation identifies the back of the hand; not fully analysed.'}
        if time.time() >= min(deadline-3600,started+8*3600):
            return {**base,'eligible':False,'reason':'Screening time budget reached; not analysed.'}
        data=Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest()!=photo['sha256']:raise ValueError('Original changed since inventory')
        request=urllib.request.Request(os.environ.get('BIO_SCANNER_URL','http://127.0.0.1:8000')+
            f'/api/analyze?profile={args.screen_profile}&previews=false&all_rotations=true',data=data,method='POST',
            headers={'Content-Type':'application/octet-stream'})
        with urllib.request.urlopen(request,timeout=180) as response:result=json.load(response)
        candidates=[assess_candidate(c) for c in photo_candidates(result)]
        useful=[c for c in candidates if c['geometry_eligible']]
        best=max(useful,key=lambda c:(c.get('width_px')or 0)*(c.get('height_px')or 0)) if useful else None
        return {**base,'eligible':bool(best),'candidate':best,'hands':len(result['hands']),
                'reason':'UI geometry checks passed; native pad pixel area determines shortlist order, not final quality.' if best else
                         'No candidate passed the shortlist screen. This is not a full-analysis negative.'}

    if (output/'screening.jsonl').exists():
        for line in (output/'screening.jsonl').read_text().splitlines():
            try:r=json.loads(line);screens[r['path']]=r
            except ValueError:pass
    for row in screens.values():enqueue_screened(row)
    state['phase']='screening_and_ui_analysis';state['screened']=len(screens)
    with lock:status();publish(True)
    pending=[p for p in metadata if p not in screens]
    # Complete the wild-photo pool first; supplemental hand datasets follow.
    pending.sort(key=lambda p:(metadata[p]['pool']!='in-the-wild',p))
    with ThreadPoolExecutor(max_workers=args.screen_workers) as executor:
        futures={executor.submit(screen,path):path for path in pending}
        for future in as_completed(futures):
            path=futures[future]
            try:row=future.result()
            except Exception as exc:row={'path':path,'eligible':False,'error':str(exc),'full_analysis':False,**{k:metadata[path][k] for k in ('pool','dataset')}}
            with lock:
                screens[path]=row;state['screened']=len(screens)
                with (output/'screening.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                enqueue_screened(row)
                status();publish()
    state['phase']='finishing_ui_shortlist'
    for pool,limit in [('in-the-wild',args.wild_limit),('hand-datasets',args.hand_limit)]:
        eligible=sorted((r for r in screens.values() if r.get('eligible') and r['pool']==pool),
                        key=lambda r:-(r['candidate'].get('width_px')or 0)*(r['candidate'].get('height_px')or 0))
        for row in eligible[:limit]:
            c=row['candidate']
            enqueue(row['path'],priority=0 if pool=='in-the-wild' else 1,
                    pixels=(c.get('width_px')or 0)*(c.get('height_px')or 0))
    with lock:status();publish(True)
    queue.join()
    for _ in workers:queue.put((99,0,None))
    for worker in workers:worker.join()
    state.update(phase='finished',screen_eligible=sum(r.get('eligible',False) for r in screens.values()),
                 screen_errors=sum(bool(r.get('error')) for r in screens.values()),
                 screened_by_api=sum('hands' in r for r in screens.values()),
                 full_deferred=len(enqueued-rows.keys()))
    with lock:status();publish(True)
    with (output/'screening.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['path','dataset','pool','shortlisted','fully_analyzed','reason','error'])
        for path,r in screens.items():w.writerow([str(host/Path(path).relative_to(source)),r['dataset'],r['pool'],r.get('eligible'),rows.get(path,{}).get('status')=='analyzed',r.get('reason'),r.get('error')])


if __name__=='__main__':main()
