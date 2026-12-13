#!/usr/bin/env python3
"""Small independent CRPropa CK control corresponding to the uploaded CPU script."""
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile
from time import perf_counter

import numpy as np
from run import CRPropa, NEUTRINOS, cosmology_cap, physics_config, pint, pfloat, save_json


def summarize_events(path, radius):
    cols=None
    rows=[]
    with path.open() as f:
        for line in f:
            if line.startswith("#"):
                names=line[1:].split()
                if set(("D","ID","E","X","Y","Z","Px","Py","Pz")).issubset(names):
                    cols={k:names.index(k) for k in ("D","ID","E","X","Y","Z","Px","Py","Pz")}
                continue
            if line.strip():
                if cols is None:
                    raise ValueError("could not read required CRPropa Event3D header")
                values=line.split()
                rows.append([float(values[i]) for i in cols.values()])
    result={"neutrinos_at_shell":len(rows),"energy_eev_quantiles_p16_50_84":None,
            "angle_deg_quantiles_p50_68_95":None,"max_shell_radius_residual_mpc":None}
    if rows:
        arr=np.asarray(rows)
        if not np.isfinite(arr).all() or not np.isin(arr[:,1],list(NEUTRINOS)).all():
            raise ValueError("invalid neutrino observer data")
        x,u=arr[:,3:6],arr[:,6:]
        angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(x,u),axis=1),
                                  np.einsum("ij,ij->i",x,u)))
        result.update(energy_eev_quantiles_p16_50_84=np.quantile(arr[:,2],[.16,.5,.84]).tolist(),
                      angle_deg_quantiles_p50_68_95=np.quantile(angle,[.5,.68,.95]).tolist(),
                      max_shell_radius_residual_mpc=float(np.max(np.abs(np.linalg.norm(x,axis=1)-radius))))
    return result


def run_reference(args):
    if args.events.resolve()==args.output.resolve():
        raise ValueError("--events and --output must differ")
    if not np.isfinite(args.b_ng):
        raise ValueError("--b-ng must be finite")
    if not 0<=args.seed<2**32:
        raise ValueError("--seed must be in [0, 2**32)")
    engine=CRPropa(args.energy_eev,args.seed)
    c=engine.c
    radius=args.shell_mpc
    cap=cosmology_cap(radius) if args.path_cap_mpc is None else args.path_cap_mpc
    field=c.UniformMagneticField(c.Vector3d(0,0,args.b_ng*c.nG))
    mods=c.ModuleList()
    mods.add(c.PropagationCK(field,1e-4,.1*c.kpc,1.*c.Mpc))
    mods.add(c.MaximumTrajectoryLength(cap*c.Mpc))
    cut=c.MinimumEnergyPerParticleId()
    for id_ in (engine.pid,engine.neutron_id):
        cut.add(id_,.99*engine.energy)
    for id_ in NEUTRINOS:
        cut.add(id_,args.min_nu_eev*c.EeV)
    mods.add(cut)
    for m in engine.modules:
        mods.add(m)
    mods.add(c.NuclearDecay(False,False,True))
    def observer(vetoes):
        obs=c.Observer()
        for veto in vetoes:
            obs.add(veto)
        obs.add(c.ObserverSurface(c.Sphere(c.Vector3d(0,0,0),radius*c.Mpc)))
        obs.setDeactivateOnDetection(True)
        return obs

    nu=observer((c.ObserverNucleusVeto(),c.ObserverPhotonVeto(),c.ObserverElectronVeto()))
    mods.add(observer((c.ObserverNeutrinoVeto(),)))
    source=c.Source()
    source.add(c.SourcePosition(c.Vector3d(0,0,0)))
    source.add(c.SourceParticleType(engine.pid))
    source.add(c.SourceEnergy(engine.energy))
    source.add(c.SourceIsotropicEmission())
    args.events.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".native_",dir=args.events.parent) as tmp:
        f=Path(tmp)/"events.txt"
        output=c.TextOutput(str(f),c.Output.Event3D)
        output.enable(output.RedshiftColumn)
        output.enable(output.CreatedPositionColumn)
        output.enable(output.CreatedEnergyColumn)
        output.enable(output.CreatedIdColumn)
        nu.onDetection(output)
        mods.add(nu)
        mods.setShowProgress(False)
        start=perf_counter()
        mods.run(source,args.particles)
        elapsed=perf_counter()-start
        output.close()
        summary=summarize_events(f,radius)
        os.replace(f,args.events)
    summary.update(physics=physics_config(engine),particles=args.particles,
                   min_neutrino_eev=args.min_nu_eev,uniform_b_ng=args.b_ng,shell_mpc=radius,
                   path_cap_mpc=cap,seed=args.seed,native_cpu_run_s=elapsed,
                   omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
                   neutrino_per_injected_proton=summary["neutrinos_at_shell"]/args.particles)
    save_json(args.output,summary)
    print(json.dumps(summary,indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--energy-eev",type=pfloat,default=200.)
    p.add_argument("--particles",type=pint,default=10000)
    p.add_argument("--shell-mpc",type=pfloat,default=20.)
    p.add_argument("--path-cap-mpc",type=pfloat)
    p.add_argument("--min-nu-eev",type=pfloat,default=.0001)
    p.add_argument("--b-ng",type=float,default=0.)
    p.add_argument("--seed",type=int,default=314)
    p.add_argument("--events",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    try:
        run_reference(p.parse_args())
        return 0
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as e:
        print(f"native CRPropa control: {e}",file=sys.stderr)
        return 1


if __name__=="__main__":
    sys.exit(main())
