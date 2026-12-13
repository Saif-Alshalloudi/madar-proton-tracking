#!/usr/bin/env python3
"""Add 2 EeV at 100k and 200 EeV at four particle counts, without changing existing runs."""
import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

Z = (.001, .01, .1, 1.)
E = (2, 200)
B = (.001, .01, .1, 1., 10.)
COUNTS_200 = (1_000, 10_000, 100_000, 1_000_000)
FILES = ('run.py', 'track_cpu.cpp', 'track_gpu.cu', 'pilot_core.h', 'magnetic.h')
BASE = Path(__file__).resolve().parent


def tag(x):
    return format(x,'g').replace('.', 'p')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def write(path,obj):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
        name=tmp.name
        try:
            json.dump(obj,tmp,indent=2,allow_nan=False)
            tmp.write('\n'); tmp.close()
            os.replace(name,path)
        finally:
            Path(name).unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_text())


def init(args, root):
    reference = args.reference.resolve()
    cfg = read(reference / 'matrix.json')
    if cfg.get('schema') != 1 or cfg.get('physics_redshift') != 0:
        raise ValueError('Expected the original fixed-z=0 proton matrix')
    lookup = {}
    for c in cfg['cases']:
        if c['particles'] != 1_000_000 or c['proton_eev'] not in (2, 20):
            continue
        if c['z_label'] not in Z or c['b_ng'] not in B:
            continue
        key = (c['proton_eev'], c['z_label'], c['b_ng'])
        if key in lookup:
            raise ValueError(f'Duplicate reference case: {key}')
        lookup[key] = c
    cases = []
    for energy, counts, source_energy in ((2, (100_000,), 2), (200, COUNTS_200, 20)):
        for n, z, b in itertools.product(counts, Z, B):
            key = (source_energy, z, b)
            if key not in lookup:
                raise ValueError(f'Missing original reference case: {key}')
            c = dict(lookup[key])
            c.update(index=len(cases), id=f'N{n}_z{tag(z)}_p{energy}_B{tag(b)}',
                     particles=n, proton_eev=energy, nu_bin_center_eev=energy / 20)
            cases.append(c)
    for f in FILES:
        if sha(reference / 'solver' / f) != cfg['solver_sha256'][f]:
            raise ValueError(f'Reference solver snapshot changed: {f}')
    cfg['fields'] = {tag(b): cfg['fields'][tag(b)] for b in B}
    for entry in cfg['fields'].values():
        path = Path(entry['path'])
        if not path.is_file():
            raise ValueError(f'Missing original turbulence grid: {path}')
    cfg['cases'] = cases
    p2 = reference / 'rates' / 'p2.json'
    if p2.is_file():
        validate_rates(p2, 2)
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    for d in ('logs', 'solver', 'rates', 'cases', 'locks'):
        (root / d).mkdir()
    for f in FILES:
        shutil.copy2(reference / 'solver' / f, root / 'solver' / f)
    # Reuse p2 only if it belongs to that energy and physics redshift.
    if p2.is_file():
        shutil.copy2(p2, root / 'rates' / p2.name)
    write(root / 'matrix.json', cfg)
    with (root / 'matrix.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cases[0])
        w.writeheader()
        w.writerows(cases)
    print(f'{len(cases)} cases saved to {root}/matrix.csv')


def paths(root,c):
    path=root/'cases'/c['id']
    return path/'queue.npz', path/'summary.json'


def command(argv):
    print(shlex.join(map(str,argv)),flush=True)
    return subprocess.check_output(list(map(str,argv)),text=True).strip()


def submit(args,root,cfg):
    if args.gpu_limit<1 or args.cpu_limit<1:
        raise ValueError('Concurrency limits must be positive')
    def in_tier(c):
        if args.tier == 'smoke':
            return (c['proton_eev'], c['particles'], c['z_label'], c['b_ng']) == (200, 10_000, 1., 10.)
        if args.tier in ('e2', 'e200'):
            return c['proton_eev'] == int(args.tier[1:])
        return True
    rows = [c for c in cfg['cases'] if in_tier(c)]
    if args.ids:
        wanted={int(i) for i in args.ids.split(',')}
        if wanted-{c['index'] for c in rows}:
            raise ValueError('--ids contains indexes not in this tier (see matrix.csv)')
        rows=[c for c in rows if c['index'] in wanted]
    needs_track=[]; existing_queue=[]
    for c in rows:
        queue,summary=paths(root,c)
        if summary.is_file():
            continue
        if queue.is_file():
            existing_queue.append(c)
        elif not args.finish_only:
            needs_track.append(c)
    if not needs_track and not existing_queue:
        print('No unfinished cases matching this selection.')
        return
    jobs=[]
    def sb(kind, rows=None, dependency=None, energies=None):
        gpu=kind=='track'
        tm=(args.gpu_time or '00:30:00') if gpu else (
            '00:10:00' if kind=='rates' else args.cpu_time or '02:00:00')
        cmd=['sbatch','--parsable',f'--account={args.account}',f'--partition={args.gpu_partition if gpu else args.cpu_partition}',
             f'--job-name=proton_{kind}',f'--time={tm}',f'--cpus-per-task={4 if gpu else 1}',
             f'--mem={24 if gpu else 12 if kind=="finish" else 4}G',
             f'--output={root}/logs/{kind}-%A_%a.log' if rows else f'--output={root}/logs/{kind}-%j.log',
             '--chdir='+str(BASE)]
        if gpu: cmd+=['--gres='+args.gres]
        if rows:
            ids=','.join(str(c['index']) for c in rows)
            cmd+=[f'--array={ids}%{args.gpu_limit if gpu else args.cpu_limit}']
        if dependency:
            cmd += ['--dependency='+dependency,'--kill-on-invalid-dep=yes']
        cmd += [BASE/'stage_extended.slurm',kind,root]
        if energies:
            cmd.append(','.join(map(str, energies)))
        if args.dry_run:
            print(shlex.join(map(str,cmd)))
            job=str(90000+len(jobs))
        else:
            job=command(cmd).split(';',1)[0]
            if not re.fullmatch(r'[0-9]+',job):
                raise RuntimeError('Unexpected sbatch output; check squeue before retrying: '+job)
            print(f'{kind} submitted: {job}',flush=True)
            with (root/'submitted.jsonl').open('a') as f:
                f.write(json.dumps(dict(stage=kind,job_id=job,tier=args.tier,
                    indexes=[c['index'] for c in rows] if rows else None))+'\n')
        jobs.append(job)
        return job
    if needs_track:
        deps=None
        needed_energies = sorted({c['proton_eev'] for c in needs_track})
        missing = []
        for e in needed_energies:
            p = root/'rates'/f'p{e}.json'
            if p.is_file():
                validate_rates(p, e)
            else:
                missing.append(e)
        if missing:
            deps='afterok:'+sb('rates', energies=missing)
        tracked=sb('track',needs_track,deps)
        sb('finish',needs_track,'aftercorr:'+tracked)
    if existing_queue:
        sb('finish',existing_queue)
    if not args.dry_run:
        print('sacct -j '+','.join(jobs)+' -o JobID%20,State,Elapsed,ExitCode,MaxRSS')


def validate_rates(path, energy):
    d = read(path)
    if d['energy_eev'] != energy or d['redshift'] != 0:
        raise ValueError(f'Mismatched rate file: {path}')


def stage(kind,root,cfg,index,energies):
    solver=root/'solver'/'run.py'
    if kind=='rates':
        with (root/'locks'/'rates').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            chosen = E if not energies else tuple(int(e) for e in energies.split(','))
            if not set(chosen).issubset(E):
                raise ValueError('Unsupported rate energy')
            for e in chosen:
                p=root/'rates'/f'p{e}.json'
                if not p.exists():
                    subprocess.run([sys.executable,str(solver),'rates','--energy-eev',str(e),'--output',str(p)],check=True)
                validate_rates(p, e)
        return
    c=cfg['cases'][index]
    assert c['index']==index
    queue,summary=paths(root,c)
    queue.parent.mkdir(exist_ok=True)
    with (root/'locks'/f'{kind}-{index}').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if kind=='track':
            if queue.is_file(): return
            b=c['b_ng']
            field=cfg['fields'][tag(b)] if b else None
            if field and sha(Path(field['path']))!=field['sha256']:
                raise ValueError(f'Input grid changed: {field["path"]}')
            args=['track','--rates',root/'rates'/f'p{c["proton_eev"]}.json','--output',queue,
                  '--backend','both','--threads',os.environ.get('SLURM_CPUS_PER_TASK','4'),
                  '--particles',c['particles'],'--shell-mpc',c['shell_mpc'],
                  '--path-cap-mpc',c['path_cap_mpc'],'--step-mpc',cfg['step_mpc'],
                  '--seed',cfg['seed'],'--spacing-mpc',cfg['spacing_mpc'],
                  '--field',field['path'] if field else 'none']
            subprocess.run(list(map(str,[sys.executable,solver,*args])),check=True)
        elif not summary.is_file():
            finish(cfg,c,root,queue,summary)


def finish(cfg,c,root,queue,summary):
    import numpy as np
    sys.path.insert(0,str(root/'solver'))
    import run as pilot
    with np.load(queue,allow_pickle=False) as q:
        a, ch = q['tracks'], q['channels']
        physics=json.loads(q['physics'].item())
        t=json.loads(q['tracker'].item())
    r, cap=c['shell_mpc'],c['path_cap_mpc']
    field=cfg['fields'][tag(c['b_ng'])]['path'] if c['b_ng'] else 'none'
    if (len(a)!=c['particles'] or t['particles']!=c['particles'] or t['seed']!=cfg['seed'] or
        t['step_mpc']!=cfg['step_mpc'] or t['spacing_mpc']!=cfg['spacing_mpc'] or
        t['field']!=field or t['shell_mpc']!=r or t['path_cap_mpc']!=cap or
        not t['matched_tracker_parity']['statuses_identical'] or physics['energy_eev']!=c['proton_eev']):
        raise ValueError(f'Queue does not match case {c["id"]}')
    pilot.check_tracks(a,ch,r,cap)
    engine=pilot.CRPropa(c['proton_eev'], cfg['seed'])
    if pilot.physics_config(engine)!=physics:
        raise ValueError('CRPropa rates/version differ from tracked input')
    lo=c['nu_bin_center_eev']*10**(-cfg['nu_bin_half_width_dex'])
    hi=c['nu_bin_center_eev']*10**cfg['nu_bin_half_width_dex']
    energies=[]; angles=[]; counters={}
    start=time.perf_counter()
    for i in range(0,len(a),16384):
        nu,counts,_,_=pilot.conclude_events(a[i:i+16384],ch[i:i+16384],engine,r,cap,.0001)
        energies.append(nu['energy_eev'].copy()); angles.append(nu['angle_deg'].copy())
        for k,v in counts.items():
            counters[k]=counters.get(k,0)+int(v)
    native_s=time.perf_counter()-start
    energies=np.concatenate(energies); angles=np.concatenate(angles)
    selected=(energies>=lo)&(energies<hi)
    def stats(ang):
        return dict(neutrinos=len(ang), yield_per_proton=len(ang)/len(a),
                    mean_deg=float(ang.mean()) if len(ang) else None,
                    angle_deg_p50_p68_p95=np.quantile(ang,[.5,.68,.95]).tolist() if len(ang) else None,
                    fraction_within_1deg=float(np.mean(ang<=1)) if len(ang) else None)
    result=dict(case=c, physics=physics, tracker=t, native_finish_s=native_s, native_counts=counters,
               native_mode='single SOPHIA event per photopion hit; no cosmological evolution',
               parent_outcomes=dict(zip(('shell','first_interaction','cap'),[int(np.sum(a[:,7]==i)) for i in range(3)])),
               all_neutrinos=stats(angles),
               energy_eev_p16_p50_p84=np.quantile(energies,[.16,.5,.84]).tolist() if len(energies) else None,
               target_neutrinos=dict(energy_min_eev=lo,energy_max_eev=hi,**stats(angles[selected])))
    write(summary,result)
    print(f'{c["id"]}: total={len(angles)}, target bin={selected.sum()}, CPU finish={native_s:.4f} s')


def collect(root,cfg):
    path=root/'results.csv'
    rows=[]
    for c in cfg['cases']:
        queue,summary=paths(root,c)
        row=dict(c,status='pending')
        if summary.is_file():
            j=read(summary)
            if j['case']!=c: raise ValueError(f'Wrong summary: {summary}')
            t=j['tracker']['tracking_timing']
            cu,gu=t['cpu']['wall_s'],t['gpu']['wall_s']
            cf=j['native_finish_s']
            row.update(status='complete',cpu_tracker_s=cu,h200_tracker_s=gu,h200_kernel_s=t['gpu']['kernel_s'],
                       h200_upload_alloc_s=t['gpu']['upload_alloc_s'],cpu_threads=t['cpu']['threads_requested'],
                       tracker_speedup=cu/gu if gu>0 else None,native_finish_s=cf,
                       tracker_plus_finish_speedup=(cu+cf)/(gu+cf) if gu+cf>0 else None,
                       parity_max_abs_delta=j['tracker']['matched_tracker_parity']['max_abs_delta'],
                       neutrino_e50_eev=(j['energy_eev_p16_p50_p84'] or [None]*3)[1],**j['parent_outcomes'])
            for key in ('all','target'):
                stats=j[key+'_neutrinos']
                row.update({key+'_'+k:v for k,v in stats.items() if k!='angle_deg_p50_p68_p95'})
                row.update({key+f'_q{x}_deg':v for x,v in zip((50,68,95),stats['angle_deg_p50_p68_p95'] or [None]*3)})
        elif queue.is_file():
            row['status']='tracked'
        rows.append(row)
    keys=list(dict.fromkeys(itertools.chain.from_iterable(rows)))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(f'{dict(Counter(r["status"] for r in rows))} -> {path}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('out/proton_matrix_extended'))
    sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('init')
    q.add_argument('--reference',type=Path,default=Path('out/proton_matrix'))
    q=sub.add_parser('submit')
    q.add_argument('tier',choices=('smoke','e2','e200','all'))
    q.add_argument('--ids',help='Comma-separated matrix.csv indexes within the tier')
    q.add_argument('--account',default=os.environ.get('MADAR_ACCOUNT','kuin0124'))
    q.add_argument('--cpu-partition',default='prod')
    q.add_argument('--gpu-partition',default='gpu')
    q.add_argument('--gres',default='gpu:nvidia_h200:1')
    q.add_argument('--gpu-limit',type=int,default=1)
    q.add_argument('--cpu-limit',type=int,default=4)
    q.add_argument('--gpu-time')
    q.add_argument('--cpu-time')
    q.add_argument('--finish-only',action='store_true')
    q.add_argument('--dry-run',action='store_true')
    q=sub.add_parser('stage')
    q.add_argument('kind',choices=('rates','track','finish'))
    q.add_argument('--index',type=int,default=0)
    q.add_argument('--energies')
    sub.add_parser('collect')
    args=p.parse_args()
    root=args.root.resolve()
    if args.cmd=='init': init(args,root); return
    cfg=read(root/'matrix.json')
    if args.cmd=='submit': submit(args,root,cfg)
    elif args.cmd=='stage': stage(args.kind,root,cfg,args.index,args.energies)
    elif args.cmd=='collect': collect(root,cfg)


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError,RuntimeError,subprocess.CalledProcessError) as err:
        sys.exit(f'proton matrix: {err}')
