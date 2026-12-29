"""A CUDA-enabled wheel must not panic when the driver is unavailable."""
import json
from pathlib import Path
import pytest

def test_cuda_session_is_recoverable_on_cpu_only_host():
    from glazier import _native
    if not hasattr(_native,"GpuSession"):
        pytest.skip("CPU-only wheel has no CUDA session")
    p=Path(__file__).resolve().parents[1]/"blueprints"/"monolayer.json"
    m=json.loads(p.read_text()); m.update(width=8,height=8,depth=1,steps=2)
    m["initial"]={"side":4,"nx":2,"ny":2,"nz":1}
    try:
        session=_native.GpuSession(json.dumps(m))
    except ValueError as e:
        assert str(e)
    else:
        session.step(2)
        assert len(session.labels())==64
    # A PyO3 PanicException derives from BaseException, not ValueError, and
    # fails this test. CPU execution still works after an unavailable device.
    labels,w,h,d=_native.run(json.dumps(m),1)
    assert len(labels)==w*h*d==64
