"""Run the registered two-image subset serially with direct wall and GPU measurements."""
import gc
import io
from time import perf_counter as now
import torch
import psutil
from PIL import Image
from scripts.phase5b_factorial import load
from src.models.edit_device import predict_edit
from src.models.edit_ensemble import edit_registry
from .study import Study, BASE, save, sha


def main():
    study = Study()
    family = next(iter(study.controls))[0]
    subset = [r for r in study.records if r["family"]==family and r["arm"]=="500_jpeg"]
    if len(subset)!=2:
        raise ValueError("expected one registered source/edit pair")
    torch.set_num_threads(4)
    torch.manual_seed(2028)
    available = {m["feature"] for m in edit_registry()["models"] if m["available"]}
    rows = []
    for policy in ("single","always_two","dual"):
        nets = {}
        try:
            for repeat in range(2):
                for row in subset:
                    _,_,control = study.case(row)
                    path = BASE/control["path"]
                    if sha(path)!=control["sha256"]:
                        raise ValueError("input digest changed")
                    reference = study.replay(row,policy)
                    timing = []
                    torch.cuda.reset_peak_memory_stats()
                    start = now()
                    with Image.open(io.BytesIO(path.read_bytes())) as im:
                        rgb = im.convert("RGB")
                    decode = now()-start

                    def reveal(head):
                        cold = head not in nets
                        tick = now()
                        if cold:
                            nets[head] = load(head)
                            torch.cuda.synchronize()
                        loaded = now()
                        score = predict_edit(nets[head],rgb)["score"]
                        torch.cuda.synchronize()
                        timing.append(dict(head=head,cold=cold,load_s=loaded-tick,
                                           predict_s=now()-loaded,score=float(score)))
                        return score

                    trace = study.replay(row,policy,reveal,available)
                    elapsed = now()-start
                    completed = [a["head"] for a in timing]
                    delta = max((abs(a["score"]-row["scores"][a["head"]]) for a in timing),default=None)
                    rows.append(dict(policy=policy,key=control["sha256"],role=row["role"],repeat=repeat,
                                     gpu=torch.cuda.get_device_name(),actions=timing,trace=trace,
                                     decode_s=decode,elapsed_s=elapsed,
                                     route_and_fusion_s=elapsed-decode-sum(a["load_s"]+a["predict_s"] for a in timing),
                                     allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                                     rss=psutil.Process().memory_info().rss,raw_max_delta=delta,
                                     matched=completed==[a["head"] for a in reference["actions"]]
                                         and trace["final"]==reference["final"]))
                    save("genuine.json",rows)
        finally:
            for net in nets.values():
                net.offload()
            nets.clear()
            gc.collect()
            torch.cuda.empty_cache()
    print(len(rows),"serial runs;",sum(r["matched"] for r in rows),"matched")


if __name__=="__main__":
    main()
