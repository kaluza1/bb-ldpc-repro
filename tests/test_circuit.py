from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import sqlite3
import unittest


HAVE_SIM = all(importlib.util.find_spec(x) for x in (
    "stim","relay_bp","qldpc","qiskit","gcol","ortools","networkx"))


@unittest.skipUnless(HAVE_SIM,"Install requirements-circuit.txt for physical simulation tests")
class Circuit(unittest.TestCase):
    def test_memory_round_trip(self):
        from bb_repro.physical_model import audit, construct, model_from_dem, noisy_circuit
        parts = construct("gross","I","long-range",1)
        data = audit(parts,"gross","I","long-range",1)
        self.assertEqual(data["body_ticks"],9)
        self.assertEqual(data["observable_count"],24)
        circuit,counts = noisy_circuit(parts,1e-7)
        self.assertEqual(counts,data["location_counts"])
        a = model_from_dem(circuit.detector_error_model(flatten_loops=True),
                           1e-7,data["raw_faults"])
        circuit2,_ = noisy_circuit(parts,2e-7)
        b = model_from_dem(circuit2.detector_error_model(flatten_loops=True),
                           2e-7,data["raw_faults"])
        self.assertEqual(a.fingerprint(),b.fingerprint())

    def test_sqlite_replay_same_fault_stream(self):
        import stim
        from bb_repro.physical_model import model_from_dem
        from bb_repro.physical_decode import decode_run

        dem = stim.DetectorErrorModel("error(0.0000001) D0 L0\nerror(0.0000001) D1")
        model = model_from_dem(dem,1e-7,3)
        receipt = {"code":"gross","instruction":"I"}
        cfg = dict(p=None,schedule=[(1,3)],shots=3,prior_p=.001,seed=6,backend="cpu",device=0)
        with TemporaryDirectory() as d:
            a,b = [Path(d)/s for s in ("first","replayed")]
            r = decode_run(model,receipt,a,replay=None,**cfg)
            equal = decode_run(model,receipt,b,replay=a/"shots.sqlite",**(cfg|{"schedule":[],"shots":None}))
            self.assertEqual(r["decoded_shots"],3)
            self.assertEqual(r["by_weight"],equal["by_weight"])
            observations = []
            for path in (a,b):
                with closing(sqlite3.connect(path/"shots.sqlite")) as db:
                    observations.append(db.execute("SELECT shot, fault_sha256 FROM shots ORDER BY shot").fetchall())
            self.assertEqual(*observations)


if __name__ == "__main__":
    unittest.main()
