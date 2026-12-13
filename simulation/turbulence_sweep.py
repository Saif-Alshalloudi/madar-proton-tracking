#!/usr/bin/env python3
"""Field preparation and analysis for the existing 200 EeV Madar hybrid pilot."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

FIELDS = (("0", 0.), ("0p001", .001), ("0p01", .01), ("0p1", .1), ("1", 1.), ("10", 10.))
ROOT = Path("out/turbulence_sweep")
SPACING = .2

def interpolate(a, point):
    q = np.asarray(point)/SPACING - .5
    lo = np.floor(q).astype(int)
    f = q - lo
    y = np.zeros(3)
    for i in np.ndindex(2,2,2):
        y += np.prod(np.where(i, f, 1-f))*a[tuple((lo+i)%len(a))]
    return y

def grids(n, seed, tags):
    import crpropa as c
    if n < 202 or n % 2:
        raise SystemExit("Grid size must be even and at least 202 for this 20 Mpc shell.")
    out = ROOT/"grids"
    out.mkdir(parents=True, exist_ok=True)
    paths = {tag: out/f"B{tag}_n{n}_s{seed}.npy" for tag in tags}
    if any(p.exists() for p in paths.values()):
        raise SystemExit("A target grid already exists. Keep it and use a new seed or grid size.")
    spec = c.SimpleTurbulenceSpectrum(c.nG, .6*c.Mpc, 3.689*c.Mpc, 5/3)
    f = c.SimpleGridTurbulence(spec, c.GridProperties(c.Vector3d(0,0,0), n, SPACING*c.Mpc), seed)
    probes = [[.1,.1,.1],[.3,.5,.7],[-.071,1.11,-.48],[3.17,-.19,1.27]]
    expected = []
    for x in probes:
        v = f.getField(c.Vector3d(*(z*c.Mpc for z in x)))
        expected.append([v.x/c.nG, v.y/c.nG, v.z/c.nG])
    with TemporaryDirectory(dir=out) as tmp:
        raw = Path(tmp)/"field_nG.bin"
        c.dumpGrid(f.getGrid(), str(raw), 1/c.nG)
        del f
        if raw.stat().st_size != n**3*3*4:
            raise RuntimeError("Unexpected CRPropa binary size or format.")
        base = np.memmap(raw, dtype=np.float32, mode="r", shape=(n,n,n,3))
        np.testing.assert_allclose([interpolate(base,x) for x in probes], expected, atol=3e-5, rtol=3e-5)
        rms = np.sqrt(sum(np.einsum("i,i->",v.astype(float),v,dtype=float, optimize=False)
                          for v in (a.ravel() for a in base))/n**3)
        if not np.isclose(rms,1,rtol=.002):
            raise RuntimeError(f"Unexpected base RMS in nG: {rms}")
        for tag, b in FIELDS[1:]:
            if tag not in paths: continue
            stage = Path(tmp)/f"B{tag}.npy"
            a = np.lib.format.open_memmap(stage, mode="w+", dtype=np.float32, shape=base.shape)
            for i in range(n): np.multiply(base[i],np.float32(b),out=a[i])
            a.flush()
            del a
            stage.replace(paths[tag])
            print(f"{paths[tag]}   RMS={rms*b:.8g} nG")
    print("CRPropa and pilot-style field interpolation agree at test points.")

def angles(track, r):
    return np.degrees(np.arcsin(np.clip(np.linalg.norm(np.cross(track[:,:3],track[:,3:6]),axis=1)/r,0,1)))

def load_cases(n, seed, step):
    accum = []
    for tag,b in FIELDS:
        if b:
            stem = ROOT/f"B{tag}_n{n}_s{seed}_h{step}"
            qpath, ep, jp = (Path(str(stem)+s) for s in ("_queue.npz","_finish.npz","_finish.json"))
        else:
            qpath, ep, jp = map(Path, ("out/straight_queue.npz","out/straight_finish.npz","out/straight_finish.json"))
        j = json.loads(jp.read_text())
        with np.load(qpath,allow_pickle=False) as q:
            t = json.loads(q["tracker"].item())
            p = json.loads(q["physics"].item())
            tracks, ch = q["tracks"], q["channels"]
        if j["tracker"] != t or j["physics"] != p or p["energy_eev"] != 200 or p["redshift"] != 0:
            raise ValueError(f"Physics or metadata mismatch: {stem if b else qpath}")
        if t["shell_mpc"] != 20 or t["particles"] != 10000 or t["seed"] != 42 or not t["matched_tracker_parity"]["statuses_identical"]:
            raise ValueError(f"Queue is not the expected matched pilot: {qpath}")
        if b and (t["field_grid_n"] != n or t["spacing_mpc"] != SPACING or t["step_mpc"] != float(step) or
                  Path(t["field"]).name != f"B{tag}_n{n}_s{seed}.npy"):
            raise ValueError(f"Unexpected field or step: {qpath}")
        if not b and (t["field"] != "none" or t["field_grid_n"] != 0):
            raise ValueError("Zero-field reference is not actually zero field.")
        with np.load(ep,allow_pickle=False) as data:
            nu = data["neutrinos"]
            if json.loads(data["metadata"].item()) != j or not np.array_equal(tracks,data["tracks"]) or not np.array_equal(ch,data["channels"]):
                raise ValueError(f"Finish archive doesn't match queue/summary: {ep}")
        if b:
            base = accum[0]
            if p != base["physics"] or not np.array_equal(ch,base["channels"]) or t["path_cap_mpc"] != base["cap"] or j["min_neutrino_eev"] != base["floor"]:
                raise ValueError(f"Inputs are not comparable: {qpath}")
        hit = tracks[:,7] == 1
        ray = angles(tracks[hit],20)
        spec = nu["energy_eev"]
        nq = np.quantile(nu["angle_deg"], [.5,.68,.95]).tolist() if len(nu) else [float("nan")]*3
        geom = np.quantile(ray,[.5,.68,.95]).tolist() if len(ray) else [float("nan")]*3
        e50 = float(np.median(spec)) if len(spec) else float("nan")
        m = t["tracking_timing"]; cpu = m["cpu"]["wall_s"]; gpu = m["gpu"]["wall_s"]
        row = dict(Brms_nG=b,primaries=len(tracks),interactions=int(hit.sum()),shell=int((tracks[:,7]==0).sum()),
                   cap=int((tracks[:,7]==2).sum()),neutrinos=len(spec),yield_per_proton=len(spec)/len(tracks),
                   energy_median_EeV=e50,nu_p50_deg=nq[0],nu_p68_deg=nq[1],nu_p95_deg=nq[2],
                   ray_p50_deg=geom[0],ray_p68_deg=geom[1],ray_p95_deg=geom[2],
                   cpu_tracker_ms=1000*cpu,h200_tracker_ms=1000*gpu,h200_kernel_ms=1000*m["gpu"]["kernel_s"],
                   tracker_speedup=cpu/gpu,cpu_threads_requested=m["cpu"]["threads_requested"],
                   cpu_finish_s=j["native_finish_with_geometry_s"],tracker_max_abs_delta=t["matched_tracker_parity"]["max_abs_delta"])
        accum.append(dict(row=row,cap=t["path_cap_mpc"],floor=j["min_neutrino_eev"],physics=p,channels=ch,
                          e=spec,ray=ray,nu=nu["angle_deg"],label=f"{b:g}",
                          tag=tag))
    return accum

def plots(n, seed, step):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = load_cases(n,seed,step)
    out = ROOT/f"plots_n{n}_s{seed}_h{step}"
    out.mkdir(parents=True,exist_ok=True)
    rows = [d["row"] for d in data]
    with (out/"summary.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    x=np.arange(len(rows))
    labels=[d["label"] for d in data]
    vals=lambda key: [r[key] for r in rows]
    fig, axs=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    ax=axs[0,0]
    ax.plot(x,vals("yield_per_proton"),"o-",color="C0")
    ax.set_ylabel("Neutrinos / injected proton")
    ax=axs[0,1]
    for key,label,style in (("ray_p50_deg","First-hit ray median",":"),
                            ("nu_p50_deg","Detected neutrino median","-"),
                            ("nu_p95_deg","Detected neutrino p95","--")):
        y=np.array(vals(key)); y[np.abs(y)<1e-10]=0
        ax.plot(x,y,style,marker="o",label=label)
    ax.set_yscale("symlog",linthresh=1e-5)
    ax.set_ylabel("Arrival angle to shell normal (deg)")
    ax.legend(fontsize=8)
    ax=axs[1,0]
    for key,label in (("cpu_tracker_ms","CPU tracker"),("h200_tracker_ms","H200 incl. transfers"),
                      ("h200_kernel_ms","H200 kernel")):
        ax.plot(x,vals(key),marker="o",label=label)
    ax.set_yscale("log")
    ax.set_ylabel("Single tracking measurement (ms)")
    ax.legend(fontsize=8)
    ax=axs[1,1]
    ax.plot(x,vals("cpu_finish_s"),"o-",color="C3")
    ax.set_ylabel("CPU SOPHIA + geometry (s)")
    for ax in axs.flat:
        ax.set_xticks(x,labels)
        ax.set_xlabel("Grid RMS field (nG); 0 = field off")
        ax.grid(alpha=.2)
    fig.suptitle(f"200 EeV proton pilot | 20 Mpc | one grid seed {seed} | first interaction only")
    fig.savefig(out/"field_comparison.png", dpi=180); fig.savefig(out/"field_comparison.pdf")
    plt.close(fig)
    fig, ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    bins=np.geomspace(data[0]["floor"],200,33)
    for d in data:
        if np.any((d["e"]<bins[0])|(d["e"]>bins[-1])):
            raise ValueError("Neutrino energies outside the spectrum bins.")
        y,_=np.histogram(d["e"],bins)
        density=y/(d["row"]["primaries"]*np.diff(np.log10(bins)))
        ax.stairs(density,bins,label=d["label"]+" nG")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Neutrino energy at shell (EeV)"); ax.set_ylabel("Neutrinos / proton / energy decade")
    ax.legend(ncol=2); ax.grid(alpha=.2)
    fig.savefig(out/"neutrino_spectra.png",dpi=180); fig.savefig(out/"neutrino_spectra.pdf")
    plt.close(fig)
    print(out)

def check_step(n, seed, coarse, fine):
    def read(step):
        path = ROOT/f"B10_n{n}_s{seed}_h{step}_queue.npz"
        with np.load(path,allow_pickle=False) as q:
            return q["tracks"],q["channels"],json.loads(q["tracker"].item()),json.loads(q["physics"].item())
    a,ac,t,p = read(coarse)
    b,bc,u,q = read(fine)
    keys = ("field_float32_bytes_sha256","seed","particles","shell_mpc","path_cap_mpc","spacing_mpc")
    if p != q or not np.array_equal(ac,bc) or any(t[k]!=u[k] for k in keys):
        raise ValueError("The two queues do not use the same field and sampled inputs.")
    for state,name in ((0,"shell"),(1,"first interaction"),(2,"cap")):
        print(f"{name}: {(a[:,7]==state).sum()} -> {(b[:,7]==state).sum()}")
    print("Changed outcomes:",int(np.count_nonzero(a[:,7]!=b[:,7])))
    both=(a[:,7]==1)&(b[:,7]==1)
    if np.any(both):
        x=angles(a[both],t["shell_mpc"]); y=angles(b[both],t["shell_mpc"])
        for pctl in (.5,.95):
            print(f"Common-hit ray p{pctl*100:.0f} (deg): {np.quantile(x,pctl):.9g} -> {np.quantile(y,pctl):.9g}")
        print("Absolute paired angle change p95 (deg):",float(np.quantile(np.abs(x-y),.95)))
    print("Check step error against the angular scale of your intended analysis; the tolerance is not a physics default.")

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="mode",required=True)
    for name in ("grids","plot","check-step"):
        s=sub.add_parser(name); s.add_argument("--n",type=int,default=256); s.add_argument("--grid-seed",type=int,default=43)
        if name=="grids": s.add_argument("--tags",nargs="+",choices=[a for a,b in FIELDS[1:]],default=[a for a,b in FIELDS[1:]])
        elif name=="plot": s.add_argument("--step",default="0.05")
        else: s.add_argument("--coarse",default="0.05"); s.add_argument("--fine",default="0.025")
    a=p.parse_args()
    if a.mode=="grids": grids(a.n,a.grid_seed,a.tags)
    elif a.mode=="plot": plots(a.n,a.grid_seed,a.step)
    else: check_step(a.n,a.grid_seed,a.coarse,a.fine)
