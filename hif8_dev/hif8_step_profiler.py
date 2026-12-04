"""hif8_step_profiler - op 级 denoise step 剖析（HIF8_PROF=1 时启用）。"""
import os

try:
    from hif8_dev import hif8_v9_attn as _attn_mod
except Exception:
    import hif8_v9_attn as _attn_mod

_state = {"calls": 0, "prof": None}
WARMUP_CALLS = int(os.environ.get("HIF8_PROF_WARMUP", "200"))
STOP_CALLS = int(os.environ.get("HIF8_PROF_STOP", "300"))


def _dump(p):
    try:
        d = "/home/h00638954/hif8_infer/prof"
        os.makedirs(d, exist_ok=True)
        fn = os.path.join(d, "hif8_trace_%d.json" % os.getpid())
        p.export_chrome_trace(fn)
        print("[hif8_prof] trace exported: %s" % fn, flush=True)
    except Exception as e:
        print("[hif8_prof] export failed: %r" % e, flush=True)


def _forward_wrapper(orig):
    def wrapper(self, *a, **kw):
        _state["calls"] += 1
        c = _state["calls"]
        if c == WARMUP_CALLS and _state["prof"] is None:
            try:
                from torch_npu.profiler import profile, ProfilerActivity
                _state["prof"] = profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.NPU])
                _state["prof"].start()
                print("[hif8_prof] profiler started at attn call %d" % c, flush=True)
            except Exception as e:
                print("[hif8_prof] start failed: %r" % e, flush=True)
        if c == STOP_CALLS and _state["prof"] is not None:
            try:
                _state["prof"].stop()
                _dump(_state["prof"])
                _state["prof"] = None
            except Exception as e:
                print("[hif8_prof] stop failed: %r" % e, flush=True)
        return orig(self, *a, **kw)
    return wrapper


def install():
    if not os.environ.get("HIF8_PROF"):
        return
    impl = _attn_mod.Hif8V9AttentionImpl
    if getattr(impl, "_prof_wrapped", False):
        return
    impl.forward_npu = _forward_wrapper(impl.forward_npu)
    impl._prof_wrapped = True
    print("[hif8_prof] installed warmup=%d stop=%d" % (WARMUP_CALLS, STOP_CALLS), flush=True)
