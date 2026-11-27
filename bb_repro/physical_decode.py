"""Sample and decode complete circuits; retain fault IDs for exact input replay."""

from collections import Counter, defaultdict
from contextlib import closing
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import sqlite3

import numpy as np


def read_settings(code, instruction):
    # Inferred complement of the legacy Table 7 parameters, not IBM's private decoder.
    interval = (-.161,.815) if code == "two-gross" else (
        (-.16,.66) if instruction == "C" else (-.24,.66))
    return dict(alpha=1., alpha_iteration_scaling_factor=1., gamma0=.125,
                pre_iter=80, num_sets=600, set_max_iter=60, gamma_dist_interval=interval,
                stop_nconv=5, stopping_criterion="nconv")


class Relay:
    def __init__(self, model, code, instruction, q, backend, device):
        self.model, self.backend, self.device = model, backend, device
        self.h = model.h.tocsr()
        self.priors = -.5*np.expm1(model.multiplicities*math.log1p(-2*q))
        self.settings = read_settings(code,instruction)
        if backend == "cpu":
            import relay_bp as implementation
            package = "relay-bp"
        else:
            import cudaq_qec as implementation
            package = "cudaq-qec-cu12"
        self.lib = implementation
        self.version = f"{package}=={version(package)}"
        if backend == "cudaq" and self.version != "cudaq-qec-cu12==0.8.1":
            raise RuntimeError("This option is configured for cudaq-qec-cu12==0.8.1")

    def __call__(self, syndrome, seed):
        if self.backend == "cpu":
            decoder = self.lib.RelayDecoderF64(
                self.h,error_priors=self.priors,**self.settings,seed=seed,logging=False)
            raw = np.asarray(decoder.decode(syndrome))
        else:
            s = self.settings
            decoder = self.lib.get_decoder("nv-qldpc-decoder",self.h,
                cuda_device_id=self.device,use_sparsity=True,error_rate_vec=self.priors,
                use_osd=False,bp_method=3,composition=1,scale_factor=s["alpha"],
                max_iterations=s["set_max_iter"],gamma0=s["gamma0"],
                gamma_dist=list(s["gamma_dist_interval"]),
                srelay_config=dict(pre_iter=s["pre_iter"],num_sets=s["num_sets"],
                                   stopping_criterion="NConv",stop_nconv=s["stop_nconv"]),
                bp_seed=seed,proc_float="fp64",bp_batch_size=1,iter_per_check=1,
                clip_value=0.,repeatable=False,gamma_ensemble_size=1)
            raw = np.asarray(decoder.decode(syndrome.astype(float).tolist()).result)
        raw = raw.reshape(-1)
        if len(raw) != self.h.shape[1] or not np.isfinite(raw).all():
            raise ValueError("Decoder output is not a finite correction vector")
        return (raw > .5).astype(np.uint8)


class Sampler:
    def __init__(self, model):
        self.model = model
        self.ends = np.cumsum(model.multiplicities)

    def draw(self, seed, shot_id, *, p=None, weight=None):
        generator = np.random.default_rng(np.random.SeedSequence([seed,shot_id]))
        w = int(generator.binomial(self.model.raw_faults,p/15)) if weight is None else int(weight)
        if not 0 <= w <= self.model.raw_faults:
            raise ValueError("Fault weight outside the expanded universe")
        return np.sort(generator.choice(self.model.raw_faults,size=w,replace=False)).astype("<i8")

    def syndrome(self, faults):
        f = np.asarray(faults,dtype=np.int64)
        if (f.ndim!=1 or (len(f) and (f[0]<0 or f[-1]>=self.model.raw_faults))
                or np.any(f[1:]<=f[:-1])):
            raise ValueError("Expected sorted distinct expanded fault IDs")
        col = np.searchsorted(self.ends, f[f<self.ends[-1]], side="right")
        unique, count = np.unique(col,return_counts=True)
        odd = unique[count%2==1]
        return tuple(np.asarray(mat[:,odd].sum(axis=1)).ravel().astype(np.uint8) & 1
                     for mat in (self.model.h,self.model.a))


def make_db(path, config):
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS config (key INTEGER PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS shots (
                shot INTEGER PRIMARY KEY, weight INTEGER NOT NULL, fault_ids BLOB NOT NULL,
                fault_sha256 TEXT NOT NULL, logical_mismatch INTEGER NOT NULL,
                syndrome_valid INTEGER NOT NULL, failure INTEGER NOT NULL)""")
            previous = db.execute("SELECT value FROM config WHERE key=0").fetchone()
            new = json.dumps(config,sort_keys=True,allow_nan=False)
            if previous and previous[0] != new:
                raise ValueError("Run configuration differs; choose a new output directory")
            if not previous:
                db.execute("INSERT INTO config VALUES (0,?)",(new,))
    except BaseException:
        db.close()
        raise
    return db


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True)


def decoder_seed(seed, shot_id):
    # The supported bindings accept a stable, non-negative machine-size seed.
    return int(np.random.SeedSequence([seed,shot_id,0xBB]).generate_state(1)[0]) & 0x7fffffff


def decode_run(model, receipt, output, *, p, schedule, shots, prior_p, seed, backend, device, replay):
    cycle = None
    fingerprint = model.fingerprint()
    config = dict(model_fingerprint=fingerprint, model_receipt=receipt,
                  physical_p=p, weight_plan=schedule, prior_p=prior_p,
                  shots=shots, seed=seed, backend=backend, device=device)
    try:
        if replay:
            if replay.resolve() == (output/"shots.sqlite").resolve():
                raise ValueError("Replay source and output must differ")
            cycle = readonly(replay)
            row = cycle.execute("SELECT value FROM config WHERE key=0").fetchone()
            old = json.loads(row[0])
            if old["model_fingerprint"] != fingerprint:
                raise ValueError("Replay model differs (including the column order)")
            count = cycle.execute("SELECT COUNT(*) FROM shots").fetchone()[0]
            if count != old["shots"]:
                raise ValueError("Replay requires a finished input run")
            shots = count
            with replay.open("rb") as stream:
                digest = file_digest(stream,"sha256").hexdigest()
            config.update(shots=count, replay={"sha256": digest, "original_p": old["physical_p"]})
        solver = Relay(model,receipt["code"],receipt["instruction"],prior_p/15,backend,device)
        config.update(decoder=solver.version,decoder_settings=solver.settings)
        output.mkdir(parents=True,exist_ok=True)
        sampler = Sampler(model)
        with closing(make_db(output/"shots.sqlite",config)) as db:
            done = {i for (i,) in db.execute("SELECT shot FROM shots")}
            if done and (min(done)<0 or max(done)>=shots):
                raise ValueError("Invalid checkpoint shot indices")
            if schedule:
                splits = np.cumsum([count for weight,count in schedule])
                weights = [weight for weight,count in schedule]
            for shot_id in range(shots):
                if shot_id in done:
                    continue
                if cycle:
                    raw, digest = cycle.execute("SELECT fault_ids,fault_sha256 FROM shots WHERE shot=?",
                                               (shot_id,)).fetchone()
                    if sha256(raw).hexdigest() != digest:
                        raise ValueError("Replay fault IDs do not match their fingerprint")
                    f = np.frombuffer(raw,dtype="<i8")
                else:
                    w = weights[int(np.searchsorted(splits,shot_id,side="right"))] if schedule else None
                    f = sampler.draw(seed,shot_id,p=p,weight=w)
                    raw = f.tobytes()
                    digest = sha256(raw).hexdigest()
                d,a = sampler.syndrome(f)
                estimate = solver(d,decoder_seed(seed,shot_id))
                valid = np.array_equal((model.h @ estimate)&1,d)
                mismatch = not np.array_equal((model.a @ estimate)&1,a)
                with db:
                    db.execute("INSERT INTO shots VALUES (?,?,?,?,?,?,?)",
                               (shot_id,len(f),raw,digest,int(mismatch),int(valid),
                                int(mismatch or not valid)))
                if (shot_id+1)%25==0 or shot_id+1==shots:
                    print(f"decoded {shot_id+1}/{shots}",flush=True)
            counts = defaultdict(Counter)
            for w,k,valid,mismatch in db.execute(
                "SELECT weight,failure,syndrome_valid,logical_mismatch FROM shots"):
                counts[w].update(shots=1,failures=k,syndrome_invalid=1-valid,
                                 valid_logical_mismatch=valid*mismatch)
        failures = sum(c["failures"] for c in counts.values())
        summary = dict(config=config,complete=True,decoded_shots=shots,failures=failures,
                       observed_failure_fraction=failures/shots if p is not None else None,
                       by_weight=dict(sorted(counts.items())))
        dst = output/"summary.json"
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        tmp.replace(dst)
        return summary
    finally:
        if cycle is not None:
            cycle.close()
