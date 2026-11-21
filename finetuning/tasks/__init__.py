from .hc import HCTask
from .lab import LACBTask
from .lam import LACMTask
from .ner import NERTask
from .rte import RTETask
from .sa import SATask
from .sid import SIDTask
from .tc import TCTask
from .ic import ICTask
from .pos import POSTask


def _entry(task_cls):
    return {
        "module": task_cls,
        "build_task": task_cls,
        "data_files": task_cls.DATA_FILES,
        "training_overrides": task_cls.TRAINING_OVERRIDES,
        "task_name": task_cls.TASK_NAME,
        "classification_report": task_cls.classification_report,
    }


TASK_REGISTRY = {
    "hc": _entry(HCTask),
    "lab": _entry(LACBTask),
    "lam": _entry(LACMTask),
    "ner": _entry(NERTask),
    "rte": _entry(RTETask),
    "sa": _entry(SATask),
    "sid": _entry(SIDTask),
    "tc": _entry(TCTask),
    "ic": _entry(ICTask),
    "pos": _entry(POSTask),
}
