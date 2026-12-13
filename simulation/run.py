#!/usr/bin/env python3
"""One-shell proton pilot: Boris CPU/CUDA + native CRPropa/SOPHIA on sampled hits."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
KAPPA = 299792458.0 * 3.0856775814913673e22 * 1e-13 / 1e18
CHANNELS = ("CMB", "Gilmore12")
# CRPropa 3.2.1 PhotoPionProduction::performInteraction early-return thresholds.
SOPHIA_THRESHOLDS_EEV = (3.72, .00583)
NEUTRINOS = frozenset((12,-12,14,-14,16,-16))


class CPU:
    def __init__(self, temp, threads):
        so = Path(temp)/"track.so"
        compiler = shlex.split(os.environ.get("CXX","g++"))
        subprocess.run(compiler + ["-O3","-march=native","-std=c++17","-fopenmp",
                       "-ffp-contract=off","-fPIC","-shared",str(HERE/"track_cpu.cpp"),
                       "-o",str(so)],check=True)
        self.threads=threads
        self.lib=ctypes.CDLL(str(so))
        self.run=self.lib.track_cpu
        p32=np.ctypeslib.ndpointer(dtype=np.float32,flags="C")
        p64=np.ctypeslib.ndpointer(dtype=np.float64,flags="C")
        self.run.argtypes=[p32,ctypes.c_int,ctypes.c_double,p64,p64,ctypes.c_longlong,
                          *([ctypes.c_double]*4),ctypes.c_int]
        self.run.restype=None

    def track(self, b, n, spacing, inputs, step, k, radius, cap):
        out=np.empty((len(inputs),8),dtype=np.float64)
        start=perf_counter()
        self.run(b,n,1/spacing,inputs,out,len(inputs),step,k,radius,cap,self.threads)
        elapsed=perf_counter()-start
        return out, {"kernel_s":elapsed,"wall_s":elapsed,"threads_requested":self.threads}


class GPU:
    def __init__(self):
        import cupy as cp
        self.cp=cp
        cp.cuda.runtime.getDevice()
        name=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
        self.name=name.decode() if isinstance(name,bytes) else str(name)
        source="#define HD __device__ __forceinline__\n"+"\n".join(
            (HERE/f).read_text() for f in ("magnetic.h","pilot_core.h","track_gpu.cu"))
        self.run=cp.RawKernel(source,"track_gpu",options=("--std=c++14","--fmad=false"))
        self.run.compile()

    def track(self, b, n, spacing, inputs, step, k, radius, cap):
        cp=self.cp
        t=perf_counter()
        f,x=cp.asarray(b),cp.asarray(inputs)
        out=cp.empty((len(inputs),8),dtype=cp.float64)
        cp.cuda.get_current_stream().synchronize()
        t1=perf_counter()
        start,end=cp.cuda.Event(),cp.cuda.Event()
        block=128
        start.record()
        self.run(((len(inputs)+block-1)//block,), (block,),
                 (f,np.int32(n),np.float64(1/spacing),x,out,np.int64(len(inputs)),
                  np.float64(step),np.float64(k),np.float64(radius),np.float64(cap)))
        end.record()
        end.synchronize()
        t2=perf_counter()
        y=cp.asnumpy(out)
        return y, {"kernel_s":cp.cuda.get_elapsed_time(start,end)/1000,
                   "upload_alloc_s":t1-t, "download_s":perf_counter()-t2,
                   "wall_s":perf_counter()-t, "device":self.name}


def cr_version(c):
    for v in ("g_GIT_DESC", "g_GIT_SHA1", "__version__"):
        for namespace in (c,getattr(c,"cvar",None)):
            value=getattr(namespace,v,None)
            if isinstance(value,str) and value:
                return value
    return "unreported"


def seed_crpropa(c, seed):
    seed=int(seed)%2**32
    static=getattr(c,"Random_seedThreads",None) or getattr(getattr(c,"Random",None),"seedThreads",None)
    if static:
        static(seed)
        return
    instance=getattr(c,"Random_instance",None) or getattr(getattr(c,"Random",None),"instance",None)
    if instance:
        rng=instance()
        setter=getattr(rng,"seed",None) or getattr(rng,"setSeed",None)
        if setter:
            setter(seed)
            return
    raise RuntimeError("CRPropa binding has no supported seed API")


class CRPropa:
    """Deliberately fail closed if native binding/data are absent or a draw is a no-op."""
    def __init__(self, energy_eev, seed):
        try:
            import crpropa as c
        except ModuleNotFoundError as e:
            if e.name != "crpropa":
                raise
            raise RuntimeError("CRPropa Python is required for physical runs; --self-test needs only NumPy/g++") from e
        self.c=c
        self.version=cr_version(c)
        self.pid=c.nucleusId(1,1)
        self.neutron_id=c.nucleusId(1,0)
        self.energy_eev=energy_eev
        self.energy=energy_eev*c.EeV
        seed_crpropa(c,seed)
        fields=(c.CMB(),c.IRB_Gilmore12())
        self.modules=tuple(c.PhotoPionProduction(f,False,True,False,False,0.1,False) for f in fields)
        self.rate_table_sha256={}
        for field in fields:
            filename="PhotoPionProduction/rate_"+field.getFieldName()+".txt"
            try:
                with open(c.getDataPath(filename),"rb") as f:
                    self.rate_table_sha256[filename]=hashlib.sha256(f.read()).hexdigest()
            except (AttributeError, OSError, RuntimeError, TypeError):
                self.rate_table_sha256[filename]=None
        zero=c.Vector3d(0.,0.,0.)
        candidate=c.Candidate(self.pid,self.energy,zero,c.Vector3d(1.,0.,0.))
        if not hasattr(candidate,"secondaries"):
            raise RuntimeError("CRPropa binding must expose Candidate.secondaries for native secondaries")
        gamma=candidate.current.getLorentzFactor()
        self.mfp_mpc=[]
        self.rates=[]
        self.threshold_suppressed=[]
        for module,threshold in zip(self.modules,SOPHIA_THRESHOLDS_EEV):
            mfp=float(module.nucleonMFP(gamma,0.,True))
            if math.isnan(mfp) or mfp<=0:
                raise RuntimeError(f"invalid native mean free path: {mfp}")
            # CRPropa returns DBL_MAX (not necessarily inf) for table out-of-range.
            valid_mfp=math.isfinite(mfp) and mfp<sys.float_info.max
            self.mfp_mpc.append(mfp/c.Mpc if valid_mfp else None)
            below=energy_eev < threshold
            self.rates.append(c.Mpc/mfp if valid_mfp and not below else 0.)
            self.threshold_suppressed.append(below)

    def event(self, row, channel):
        c=self.c
        x=c.Vector3d(*(float(a)*c.Mpc for a in row[:3]))
        u=c.Vector3d(*(float(a) for a in row[3:6]))
        # Native chooses a point along previous/current chord. Collapse it to
        # the sampled event coordinate; inherit native yields and directions.
        candidate=c.Candidate(self.pid,self.energy,x,u)
        candidate.setTrajectoryLength(float(row[6])*c.Mpc)
        self.modules[channel].performInteraction(candidate,True)
        nucleon_id=candidate.current.getId()
        nucleon_e=candidate.current.getEnergy()/c.EeV
        if nucleon_id not in (self.pid,self.neutron_id):
            raise RuntimeError(f"unexpected native leading nucleon ID {nucleon_id}")
        if nucleon_id==self.pid and nucleon_e==self.energy/c.EeV and len(candidate.secondaries)==0:
            raise RuntimeError("native SOPHIA made no state change at a sampled event; no result written")
        nu=[]
        for s in candidate.secondaries:
            # Some SWIG builds forward ref_ptr attributes; others expose get().
            if not hasattr(s,"current") and hasattr(s,"get"):
                s=s.get()
            nid=int(s.current.getId())
            if nid in NEUTRINOS:
                nu.append((nid,s.current.getEnergy()/c.EeV,int(s.created.getId()),
                           s.created.getEnergy()/c.EeV))
        if not math.isfinite(nucleon_e) or nucleon_e<=0:
            raise RuntimeError("invalid native leading nucleon energy")
        if any(not math.isfinite(e) or e<=0 for _,e,_,_ in nu):
            raise RuntimeError("invalid native neutrino energy")
        return nucleon_id,nucleon_e,nu


def cosmology_cap(radius):
    z=np.linspace(0.,4.4,100000)
    dz=z[1]-z[0]
    inv=1/np.sqrt(.315*(1+z)**3+.685)
    dc=299792.458/67.3*np.r_[0.,np.cumsum((inv[:-1]+inv[1:])*.5*dz)]
    if radius>np.interp(4.2,z,dc):
        raise ValueError("default path cap only supports z_shell <= 4.2; set --path-cap-mpc")
    zshell=np.interp(radius,dc,z)
    return float(np.interp(zshell+.2,z,dc))


def sample_inputs(total, rates, seed):
    rate=sum(rates)
    if any(r<0. or not math.isfinite(r) for r in rates) or not math.isfinite(rate):
        raise ValueError("invalid interaction rates")
    rng=np.random.default_rng(seed)
    cos=rng.uniform(-1.,1.,total)
    sin=np.sqrt(1.-cos*cos)
    phi=rng.uniform(0.,2.*np.pi,total)
    t=rng.exponential(size=total)
    inputs=np.column_stack((sin*np.cos(phi),sin*np.sin(phi),cos,
                            t/rate if rate else np.full(total,np.inf)))
    channels=(rng.random(total)>=rates[0]/rate).astype(np.int8) if rate else np.full(total,-1,dtype=np.int8)
    return inputs,channels


def get_field(field, b):
    if field=="none" or (field=="uniform" and b==0):
        return np.zeros(1,dtype=np.float32),0,None
    if field=="uniform":
        f=np.zeros((2,2,2,3),dtype=np.float32)
        f[...,2]=b
    else:
        f=np.load(field,allow_pickle=False,mmap_mode="r")
        if not isinstance(f,np.ndarray):
            f.close()
            raise ValueError("field must be a cubic .npy array (N,N,N,3), float32 or float64 in nG")
        if (not 2<=len(f)<=2048 or f.shape!=(len(f),)*3+(3,)
                or f.dtype.kind!="f"):
            raise ValueError("field must be a cubic .npy array (N,N,N,3), float32 or float64 in nG")
        f=np.ascontiguousarray(f,dtype=np.float32)
    # Slab scan avoids allocating a grid-sized boolean for the user's large grid.
    digest=hashlib.sha256()
    for x in f:
        if not np.isfinite(x).all():
            raise ValueError("field is not finite float32 nG")
        digest.update(memoryview(x).cast("B"))
    return f,len(f),digest.hexdigest()


def conclude_events(states, channels, engine, radius, cap, nu_min):
    neutrinos=[]
    counters=dict(leading_above_legacy_cut=0, generated=0, below_100tev_or_floor=0,
                  above_path_cap=0, cmb_interactions=0, gilmore12_interactions=0)
    event_ids=np.flatnonzero(states[:,7]==1)
    last_id=np.full(len(states),engine.pid,dtype=np.int32)
    last_e=np.full(len(states),engine.energy_eev)
    for i in event_ids:
        row=states[i]
        x,u,l=row[:3],row[3:6],row[6]
        channel=int(channels[i])
        pid,e,nu=engine.event(row,channel)
        last_id[i]=pid
        last_e[i]=e
        counters[("cmb_interactions","gilmore12_interactions")[channel]]+=1
        counters["leading_above_legacy_cut"]+=int(e>=.99*engine.energy_eev)
        counters["generated"]+=len(nu)
        # Same inherited current direction as CRPropa, analytic straight ray.
        b=float(x@u)
        c=float(x@x)-radius*radius
        root=math.sqrt(max(0.,b*b-c))
        remaining= -c/(root+b) if b>=0. and root+b>0. else root-b
        hit=x+remaining*u
        angle=math.degrees(math.atan2(np.linalg.norm(np.cross(hit,u)),float(hit@u)))
        for nid,ne,created_id,created_e in nu:
            if ne<nu_min:
                counters["below_100tev_or_floor"]+=1
            elif l+remaining>cap:
                counters["above_path_cap"]+=1
            else:
                neutrinos.append((int(i),channel,nid,ne,created_id,created_e,
                                  *x,*hit,*u,l,l+remaining,angle))
    dtype=[("trajectory","i8"),("channel","i1"),("id","i4"),("energy_eev","f8"),
           ("created_id","i4"),("created_energy_eev","f8")]
    dtype += [(k,"f8") for k in ("birth_x_mpc","birth_y_mpc","birth_z_mpc","hit_x_mpc",
                              "hit_y_mpc","hit_z_mpc","ux","uy","uz","parent_path_mpc",
                              "total_path_mpc","angle_deg")]
    return np.array(neutrinos,dtype=dtype),counters,last_id,last_e


def atomic_write(path, write, binary):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w+b" if binary else "w", dir=path.parent,
                                     prefix=f".{path.name}.",delete=False) as f:
        temp=Path(f.name)
        try:
            write(f)
            f.flush()
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def save_json(path, obj):
    atomic_write(path,lambda f: json.dump(obj,f,indent=2,allow_nan=False),False)


def save_npz(path, **arrays):
    atomic_write(path,lambda f: np.savez(f,**arrays),True)


def physics_config(engine):
    return {"schema":1, "energy_eev":engine.energy_eev, "redshift":0.,
            "channels":list(CHANNELS), "mfp_mpc":engine.mfp_mpc,
            "active_rate_per_mpc":engine.rates, "threshold_suppressed":engine.threshold_suppressed,
            "rate_table_sha256":engine.rate_table_sha256, "crpropa_version":engine.version}


def check_tracks(a, ch, radius, cap):
    if len(a)==0 or a.dtype!=np.float64 or a.ndim!=2 or a.shape[1]!=8 or ch.shape!=(len(a),):
        raise ValueError("queue arrays have an invalid shape or dtype")
    if (not np.isfinite(a).all() or not np.isin(a[:,7],[0,1,2]).all() or
            not np.isin(ch,[-1,0,1]).all() or not np.isin(ch[a[:,7]==1],[0,1]).all()):
        raise ValueError("invalid tracker states or sampled channels")
    tol=2e-11*max(1.,radius,cap)
    r=np.linalg.norm(a[:,:3],axis=1)
    d=a[:,6]
    if (not np.allclose(np.linalg.norm(a[:,3:6],axis=1),1.,atol=2e-12,rtol=0.) or
            np.any(d < 0) or np.any(d > cap+tol) or np.any(r > np.minimum(radius,d)+tol) or
            np.any(np.abs(r[a[:,7]==0]-radius)>tol) or
            np.any(np.abs(d[a[:,7]==2]-cap)>tol) or np.any(d[a[:,7]==1]>=cap)):
        raise ValueError("tracker state violates sphere, path, or direction invariant")


def track(args, temp, config):
    start=perf_counter()
    energy=float(config["energy_eev"])
    rates=config["active_rate_per_mpc"]
    if len(rates)!=2 or config.get("schema")!=1 or config.get("redshift")!=0 or config.get("channels")!=list(CHANNELS):
        raise ValueError("rates file is not this pilot's two-channel z=0 format")
    positive("energy",energy)
    cap=cosmology_cap(args.shell_mpc) if args.path_cap_mpc is None else args.path_cap_mpc
    if not 0.00001<=args.step_mpc<=1.:
        raise ValueError("choose --step-mpc between 0.00001 and 1 Mpc")
    if cap/args.step_mpc>10_000_000:
        raise ValueError("path/step exceeds ten million steps per proton; choose a pilot-sized case")
    f,n,field_sha256=get_field(args.field,args.b_ng)
    src,ch=sample_inputs(args.particles,rates,args.seed)
    prep=perf_counter()-start
    tracks={}
    timings={}
    metrics={}
    for name in ("cpu","gpu") if args.backend=="both" else (args.backend,):
        init=perf_counter()
        device=CPU(temp,args.threads) if name=="cpu" else GPU()
        startup=perf_counter()-init
        tracks[name],timings[name]=device.track(f,n,args.spacing_mpc,src,args.step_mpc,
                                           KAPPA/energy,args.shell_mpc,cap)
        timings[name]["setup_compile_s"]=startup
        check_tracks(tracks[name],ch,args.shell_mpc,cap)
    if args.backend=="both":
        a,g=tracks["cpu"],tracks["gpu"]
        if not np.array_equal(a[:,7],g[:,7]) or not np.allclose(a[:,:7],g[:,:7],atol=1e-8,rtol=1e-9):
            raise RuntimeError("matched input CPU/GPU tracker parity failed; no result written")
        metrics["max_abs_delta"]=float(np.abs(a[:,:7]-g[:,:7]).max())
    metrics["statuses_identical"] = True if args.backend=="both" else None
    a=tracks["gpu"] if "gpu" in tracks else tracks["cpu"]
    provenance={"particles":args.particles,"shell_mpc":args.shell_mpc,"path_cap_mpc":cap,
                "step_mpc":args.step_mpc,"seed":args.seed,"field":args.field,
                "uniform_b_ng":args.b_ng if args.field=="uniform" else None,
                "field_grid_n":n,"field_float32_bytes_sha256":field_sha256,
                "spacing_mpc":args.spacing_mpc,"backend":args.backend,
                "tracking_prep_s":prep,"tracking_timing":timings,"matched_tracker_parity":metrics}
    return a,ch,provenance


def finish(args, engine, a, ch, track_cfg, physics):
    if physics_config(engine)!=physics:
        raise ValueError("native CRPropa version, thresholds, or rates differ from tracked input")
    if args.events is not None and Path(args.events).resolve()==Path(args.output).resolve():
        raise ValueError("--output and --events must be different paths")
    radius,cap=track_cfg["shell_mpc"],track_cfg["path_cap_mpc"]
    check_tracks(a,ch,radius,cap)
    if len(a)!=track_cfg["particles"]:
        raise ValueError("tracked particle count does not match queue metadata")
    for i,rate in enumerate(engine.rates):
        if rate==0 and np.any(ch==i):
            raise ValueError(f"queue selected zero-rate channel {CHANNELS[i]}")
    start=perf_counter()
    nu,counts,leading_id,leading_e=conclude_events(a,ch,engine,radius,cap,args.min_nu_eev)
    native_finish=perf_counter()-start
    summary={
        "physics":physics,"tracker":track_cfg,"min_neutrino_eev":args.min_nu_eev,
        "event_mode":"exactly one native SOPHIA hadronic event per sampled hit",
        "first_parent_outcomes":dict(zip(("shell","interaction","cap"),
                                        (int(np.sum(a[:,7]==i)) for i in range(3)))),
        "native_finish_with_geometry_s":native_finish,"native_counts":counts,
        "neutrinos_at_shell":len(nu),
        "neutrino_per_injected_proton":len(nu)/len(a),
        "energy_eev_quantiles_p16_50_84":np.quantile(nu["energy_eev"],[.16,.5,.84]).tolist() if len(nu) else None,
        "angle_deg_quantiles_p50_68_95":np.quantile(nu["angle_deg"],[.5,.68,.95]).tolist() if len(nu) else None,
        "angle_definition":"neutrino direction vs outward radial vector at shell",
        "events_npz":str(args.events) if args.events else None,
    }
    if args.events:
        save_npz(args.events,neutrinos=nu,tracks=a,channels=ch,leading_id=leading_id,
                 leading_energy_eev=leading_e,metadata=json.dumps(summary,allow_nan=False))
    save_json(args.output,summary)
    print(json.dumps(summary,indent=2,allow_nan=False))


def self_test(temp, backend, threads):
    tests={}
    for name in ("cpu","gpu") if backend=="both" else (backend,):
        device=CPU(temp,threads) if name=="cpu" else GPU()
        inputs=np.array([[1.,0.,0.,d] for d in [.75,2.,np.inf,1.]])
        zero=np.zeros(1,np.float32)
        a,_=device.track(zero,0,.2,inputs,.125,1.,1.,1.5)
        check_tracks(a,np.zeros(len(a),dtype=np.int8),1.,1.5)
        np.testing.assert_array_equal(a[:,7],[1.,0.,0.,0.])
        np.testing.assert_allclose(a[:,6],[.75,1.,1.,1.],rtol=0,atol=1e-14)
        a,_=device.track(zero,0,.2,inputs,.125,1.,2.,1.5)
        np.testing.assert_array_equal(a[:,7],[1.,2.,2.,1.])
        # Radius 1 for Larmor radius 1: phi=pi/3 and tangent/radial angle is pi/6.
        f=np.zeros((2,2,2,3),np.float32)
        f[...,2]=1.
        directions=np.tile(np.array([1.,0.,0.,np.inf]),(259,1))
        a,_=device.track(f,2,.2,directions,.002,1.,1.,8.)
        np.testing.assert_allclose(a[:,6],np.pi/3,rtol=0,atol=3e-6)
        angle=np.rad2deg(np.arccos(np.einsum("ij,ij->i",a[:,:3],a[:,3:6])))
        np.testing.assert_allclose(angle,30.,rtol=0,atol=.056)
        a,_=device.track(f,2,.2,directions,.002,1.,2.01,8.)
        np.testing.assert_array_equal(a[:,7],2.)
        tests[name]="passed: straight event/shell race and cap; 259 helix crossings; confined helix"
    print(json.dumps(tests,indent=2))


def positive(name, v):
    if not math.isfinite(v) or v<=0.:
        raise ValueError(f"{name} must be positive and finite")


def pfloat(s):
    v=float(s)
    try:
        positive(s,v)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    return v


def pint(s):
    v=int(s)
    if v<=0:
        raise argparse.ArgumentTypeError("expected positive integer")
    return v


def configure_parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="stage",required=True)
    stages={a:sub.add_parser(a) for a in ("rates","track","finish","run","self-test")}
    for key in ("rates","run"):
        stages[key].add_argument("--energy-eev",type=pfloat,default=200.)
    for key in ("track","run","self-test"):
        s=stages[key]
        s.add_argument("--backend",choices=("cpu","gpu","both"),default="cpu" if key=="self-test" else "both")
        s.add_argument("--threads",type=pint,default=4)
        if key=="self-test":
            continue
        s.add_argument("--particles",type=pint,default=10_000)
        s.add_argument("--shell-mpc",type=pfloat,default=20.)
        s.add_argument("--path-cap-mpc",type=pfloat)
        s.add_argument("--step-mpc",type=pfloat,default=.05)
        s.add_argument("--field",default="none",help="none, uniform (along +z), or cubic periodic .npy in nG")
        s.add_argument("--b-ng",type=float,default=1.,help="uniform field only")
        s.add_argument("--spacing-mpc",type=pfloat,default=.2)
        s.add_argument("--seed",type=int,default=42)
    stages["track"].add_argument("--rates",type=Path,required=True)
    stages["finish"].add_argument("--queue",type=Path,required=True)
    for key in ("finish","run"):
        stages[key].add_argument("--events",type=Path,help="optional NPZ output of event rows and tracks")
        stages[key].add_argument("--min-nu-eev",type=pfloat,default=.0001)
    for key in ("rates","track","finish","run"):
        stages[key].add_argument("--output",type=Path,required=True)
    return p


def main(argv=None):
    p=configure_parser()
    args=p.parse_args(argv)
    try:
        with tempfile.TemporaryDirectory(prefix="proton_pilot_") as temp:
            if args.stage=="self-test":
                self_test(temp,args.backend,args.threads)
                return 0
            if args.stage=="rates":
                save_json(args.output,physics_config(CRPropa(args.energy_eev,42)))
                return 0
            if args.stage in ("track","run"):
                if not 0<=args.seed<2**32:
                    raise ValueError("--seed must be in [0, 2**32)")
                if not math.isfinite(args.b_ng):
                    raise ValueError("--b-ng must be finite")
                outputs={p.resolve() for p in (args.output,getattr(args,"events",None)) if p}
                if args.field not in ("none","uniform") and Path(args.field).resolve() in outputs:
                    raise ValueError("refusing to overwrite the input magnetic field")
                if args.stage=="track":
                    if args.rates.resolve()==args.output.resolve():
                        raise ValueError("refusing to overwrite the input rates JSON")
                    physics=json.loads(args.rates.read_text())
                else:
                    engine=CRPropa(args.energy_eev,args.seed)
                    physics=physics_config(engine)
                a,ch,track_cfg=track(args,temp,physics)
                if args.stage=="track":
                    save_npz(args.output,tracks=a,channels=ch,physics=json.dumps(physics,allow_nan=False),
                             tracker=json.dumps(track_cfg,allow_nan=False))
                    return 0
            else:
                if args.queue.resolve()==args.output.resolve() or args.events and args.queue.resolve()==args.events.resolve():
                    raise ValueError("refusing to overwrite input queue")
                with np.load(args.queue,allow_pickle=False) as pending:
                    physics=json.loads(pending["physics"].item())
                    track_cfg=json.loads(pending["tracker"].item())
                    a,ch=pending["tracks"],pending["channels"]
                engine=CRPropa(float(physics["energy_eev"]),int(track_cfg["seed"]))
            finish(args,engine,a,ch,track_cfg,physics)
        return 0
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError,
            subprocess.CalledProcessError) as e:
        print(f"proton pilot: {e}",file=sys.stderr)
        return 1


if __name__=="__main__":
    sys.exit(main())
