#!/usr/bin/env python3
"""Field preparation and analysis for the existing 200 EeV Madar hybrid pilot."""
import argparse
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
    for name in ("grids","check-step"):
        s=sub.add_parser(name); s.add_argument("--n",type=int,default=256); s.add_argument("--grid-seed",type=int,default=43)
        if name=="grids": s.add_argument("--tags",nargs="+",choices=[a for a,b in FIELDS[1:]],default=[a for a,b in FIELDS[1:]])
        else: s.add_argument("--coarse",default="0.05"); s.add_argument("--fine",default="0.025")
    a=p.parse_args()
    if a.mode=="grids": grids(a.n,a.grid_seed,a.tags)
    else: check_step(a.n,a.grid_seed,a.coarse,a.fine)
