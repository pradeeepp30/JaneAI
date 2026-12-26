"""Offline model checks, run inside an isolated CPU image with no state mount."""
import gc,json
from deploy.readiness import check
from src.models.registry import load_app_config
from src.models.checkpoints import inventory
from src.models.wrapper import ModelWrapper
from src.models.source_attribution import _load
from src.models.edit_ensemble import read_edit_ensemble

rows=check()
models={}
for spec in load_app_config().models:
    if spec.enabled:
        assert inventory(spec)["available"]
        if spec.architecture.startswith("gend"):
            wrapper=ModelWrapper(spec)
            wrapper.load()
            wrapper.evict()
            del wrapper
            gc.collect()
        models[spec.architecture]="loaded" if spec.architecture.startswith("gend") else "available"
_load()
print(json.dumps(dict(files=rows,models=models,openfake="loaded",profile=read_edit_ensemble()["profile_id"])))
