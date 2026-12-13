#!/usr/bin/env python3
"""Cloud integration tests. Injected CRPropa double verifies wiring, never physics."""
import ctypes
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from native_reference import summarize_events
from run import CPU, sample_inputs

HERE=Path(__file__).resolve().parent
FAKE="""
import os
EeV=1.
Mpc=1.
g_GIT_DESC="fake-3.2.1-test-double"
def nucleusId(a,z): return 1000000000+10000*z+10*a
def getDataPath(name): raise RuntimeError("test double")
def Vector3d(*args): return args
def Random_seedThreads(i): pass
class Particle:
    def __init__(self,i,e): self.i=i; self.e=e
    def getLorentzFactor(self): return self.e*1e9
    def getEnergy(self): return self.e
    def getId(self): return self.i
class Candidate:
    def __init__(self,i,e,x,u):
        self.current=Particle(i,e); self.created=Particle(i,e); self.secondaries=[]
    def setTrajectoryLength(self,x): self.length=x
class CMB:
    def getFieldName(self): return "CMB"
class IRB_Gilmore12:
    def getFieldName(self): return "IRB_Gilmore12"
class PhotoPionProduction:
    def __init__(self,f,ph,nu,el,anti,l,z):
        assert (ph,nu,el,anti,l,z)==(False,True,False,False,.1,False)
        self.f=f
    def nucleonMFP(self,g,z,on_p):
        assert z==0 and on_p
        return (1. if isinstance(self.f,CMB) else 3.)*float(os.getenv("TEST_RATE_MOD","1"))
    def performInteraction(self,c,on_p):
        assert c.length>0 and on_p
        if os.getenv("TEST_NOOP"): return
        c.current.e*=.8
        c.secondaries=[Candidate(14,.02,None,None),Candidate(-12,.00001,None,None)]
        for x in c.secondaries: x.created=c.created
"""


class Integration(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.d=Path(self.temp.name)
        (self.d/"crpropa.py").write_text(FAKE)
        self.env=os.environ.copy()
        self.env["PYTHONPATH"]=str(self.d)

    def cli(self,*args,ok=True,extra=None):
        out=subprocess.run([sys.executable,str(HERE/"run.py"),*map(str,args)],
                           env=self.env | (extra or {}),capture_output=True,text=True)
        if ok:
            self.assertEqual(out.returncode,0,msg=out.stderr)
        else:
            self.assertNotEqual(out.returncode,0)
        return out

    def test_analytic_cpu(self):
        self.assertIn("259 helix",self.cli("self-test").stdout)

    def test_rate_race_split_and_legacy_threshold(self):
        out,events,rates,queue,split,tmp=[self.d/name for name in
            ("summary.json","events.npz","rates.json","queue.npz","split.json","split.npz")]
        opts=("--backend","cpu","--particles",20000,"--shell-mpc",1.2,"--path-cap-mpc",2.0)
        self.cli("run","--energy-eev",200,*opts,"--output",out,"--events",events)
        d=json.loads(out.read_text())
        self.assertEqual(d["physics"]["crpropa_version"],"fake-3.2.1-test-double")
        self.assertEqual(d["physics"]["active_rate_per_mpc"],[1.,1/3])
        f=d["first_parent_outcomes"]["interaction"]/20000
        self.assertAlmostEqual(f,1-np.exp(-1.2*(1+1/3)),delta=.012)
        self.assertAlmostEqual(d["native_counts"]["cmb_interactions"]/(f*20000),.75,delta=.012)
        self.assertEqual(d["neutrinos_at_shell"],d["first_parent_outcomes"]["interaction"])
        self.assertEqual(d["native_counts"]["below_100tev_or_floor"],d["neutrinos_at_shell"])
        with np.load(events) as a:
            self.assertEqual(a["neutrinos"].dtype["id"],np.dtype(np.int32))
            nu=a["neutrinos"]
            np.testing.assert_allclose(nu["total_path_mpc"],1.2,atol=1e-14,rtol=0)
            np.testing.assert_allclose(nu["angle_deg"],0.,atol=1e-12,rtol=0)
            np.testing.assert_array_equal(a["leading_energy_eev"][nu["trajectory"]],160.)
        self.cli("rates","--energy-eev",200,"--output",rates)
        self.cli("track",*opts,"--rates",rates,"--output",queue)
        self.cli("finish","--queue",queue,"--output",split,"--events",tmp)
        with np.load(events) as a,np.load(tmp) as b:
            for key in ("tracks","channels","neutrinos"):
                np.testing.assert_array_equal(a[key],b[key])
        self.cli("rates","--energy-eev",2,"--output",rates)
        d=json.loads(rates.read_text())
        self.assertEqual(d["active_rate_per_mpc"],[0.,1/3])
        self.assertEqual(d["threshold_suppressed"],[True,False])
        self.cli("run","--energy-eev",.001,*opts,"--output",out)
        d=json.loads(out.read_text())
        self.assertEqual(d["first_parent_outcomes"],{"shell":20000,"interaction":0,"cap":0})
        self.assertIsNone(d["angle_deg_quantiles_p50_68_95"])

    def test_native_noop_and_snapshot_mismatch_fail_closed(self):
        rates,queue,out,events=[self.d/name for name in ("rates.json","queue.npz","out.json","events.npz")]
        self.cli("rates","--output",rates)
        self.cli("track","--rates",rates,"--backend","cpu","--particles",259,"--output",queue)
        result=self.cli("finish","--queue",queue,"--output",out,"--events",events,
                        ok=False,extra={"TEST_NOOP":"1"})
        self.assertIn("no state change",result.stderr)
        self.assertFalse(out.exists())
        self.assertFalse(events.exists())
        result=self.cli("finish","--queue",queue,"--output",out,"--events",events,
                        ok=False,extra={"TEST_RATE_MOD":"2"})
        self.assertIn("differ from tracked input",result.stderr)
        self.assertFalse(out.exists())

    def test_magnetized_short_path_veto(self):
        out=self.d/"veto.json"
        self.cli("run","--backend","cpu","--energy-eev",2,"--particles",259,
                  "--shell-mpc",2,"--path-cap-mpc",1,"--field","uniform","--b-ng",5,"--output",out)
        d=json.loads(out.read_text())
        self.assertGreater(d["first_parent_outcomes"]["interaction"],0)
        self.assertGreater(d["first_parent_outcomes"]["cap"],0)
        self.assertEqual(d["neutrinos_at_shell"],0)
        self.assertEqual(d["native_counts"]["above_path_cap"],d["first_parent_outcomes"]["interaction"])

    def test_cuda_host_guard_and_parity(self):
        # Executes the actual .cu body with simulated indices, not CUDA.
        source=self.d/"gpu_host.cpp"
        source.write_text("""
#include <cmath>
#define __global__
struct Index { int x; };
Index blockIdx, blockDim, threadIdx;
#include "magnetic.h"
#include "pilot_core.h"
#include "track_gpu.cu"
extern "C" void shim(const float *f,const double *x,double *out,long long n) {
    blockDim.x=128;
    for(int i=0;i<(n+127)/128*128;++i) {
        blockIdx.x=i/128; threadIdx.x=i%128;
        track_gpu(f,2,5.,x,out,n,.05,.5,1.,1.5);
    }
}
""")
        so=self.d/"gpu_host.so"
        subprocess.run(["g++","-shared","-fPIC","-O2","-ffp-contract=off","-I",str(HERE),
                        str(source),"-o",str(so)],check=True)
        shim=ctypes.CDLL(str(so)).shim
        p32=np.ctypeslib.ndpointer(dtype=np.float32,flags="C")
        p64=np.ctypeslib.ndpointer(dtype=np.float64,flags="C")
        shim.argtypes=[p32,p64,p64,ctypes.c_longlong]
        shim.restype=None
        f=np.zeros((2,2,2,3),dtype=np.float32)
        f[...,2]=1.
        src,_=sample_inputs(259,[.5,1.],41)
        ref,_=CPU(self.d,2).track(f,2,.2,src,.05,.5,1.,1.5)
        simulated=np.full((384,8),-333.)
        shim(f,src,simulated,len(src))
        np.testing.assert_allclose(simulated[:len(src)],ref,atol=1e-14,rtol=0)
        np.testing.assert_array_equal(simulated[len(src):],-333.)

    def test_native_event_header_angle_and_empty(self):
        f=self.d/"native.txt"
        f.write_text("")
        self.assertEqual(summarize_events(f,1.)["neutrinos_at_shell"],0)
        f.write_text("#\tD\tz\tID\tE\tX\tY\tZ\tPx\tPy\tPz\n1\t0\t14\t0.1\t1\t0\t0\t.5\t.8660254037844386\t0\n")
        r=summarize_events(f,1.)
        self.assertEqual(r["neutrinos_at_shell"],1)
        np.testing.assert_allclose(r["angle_deg_quantiles_p50_68_95"],60.)


if __name__=="__main__":
    unittest.main()
