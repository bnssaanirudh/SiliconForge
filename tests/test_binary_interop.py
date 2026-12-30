import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"python"))
from binary_model import encode,decode,load_text,HEADER
from graph import fixture,oracle,export
from quantization import infer,fit,quant
from interop_metrics import compare

class BinaryInteropTests(unittest.TestCase):
    def test_roundtrip_native_and_fuzz(self):
        a,x=fixture(55);blob=encode(a)
        for p,q in zip(a,decode(blob)):np.testing.assert_array_equal(p,q)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=root/"model";window=root/"window";text=root/"text"
            np.savetxt(window,x);export(text,a);model.write_bytes(blob)
            def run(path,mode="full",ok=True):
                p=subprocess.run([str(ROOT/"build/siliconforge"),str(path),str(window),mode],capture_output=True,text=True)
                if ok:self.assertEqual(p.returncode,0,p.stderr);return json.loads(p.stdout)
                self.assertEqual(p.returncode,2);self.assertFalse(p.stdout)
            for mode in ("shallow","full"):self.assertEqual(run(text,mode),run(model,mode))
            rng=random.Random(2026)
            invalid=[blob[:i] for i in (0,7,96,HEADER-1,len(blob)-1)]+[blob+b"0"]
            for _ in range(20):
                bad=bytearray(blob);bad[rng.randrange(len(bad))]^=1;invalid.append(bytes(bad))
            # Valid header checksum with unsupported architecture, dtype, malformed offset.
            for offset in (20,24,96+32):
                bad=bytearray(blob);struct.pack_into("<I",bad,offset,99);bad[64:96]=bytes(32);bad[64:96]=hashlib.sha256(bad[:HEADER]).digest();invalid.append(bytes(bad))
            for bad in invalid:
                model.write_bytes(bad)
                with self.assertRaises(ValueError):decode(bad)
                run(model,ok=False)
            self.assertEqual(encode(load_text(text)),blob)
    def test_operator_and_quant_reference(self):
        from quantization import conv,qconv
        x=np.array([[[1.,2.,3.]]],np.float32);w=np.array([[[1.,2.,3.]]],np.float32);b=np.array([1.],np.float32)
        np.testing.assert_array_equal(conv(x,w,b),[[[9.,15.,9.]]])
        q,sat=qconv(x,w,b,3/127,True);np.testing.assert_allclose(q,conv(x,w,b),atol=.2)
        a,x=fixture(3);z=np.stack([x,x*.5])
        ref,_=infer(a,z)
        for m,v in enumerate(ref):np.testing.assert_allclose(v[0],oracle(x,a)[m],rtol=3e-4,atol=3e-5)
        scales=fit(a,z);q,sat=infer(a,z,scales,True)
        self.assertTrue(all(np.isfinite(v).all() for v in q))
        self.assertEqual(quant(np.array([1000.]),1)[1],1)
        self.assertTrue(compare(ref[0],ref[0],np.array([0,1]))["logits_within_tolerance"])
