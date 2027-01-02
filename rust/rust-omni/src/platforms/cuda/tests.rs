// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::{c_int, c_uint, c_ulonglong, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::scope::DeviceScope;
use super::{
    CoreApi, CudaBackend, CudaRuntime, D2dApi, EventHandle, GraphApi, Handle, IpcEventApi,
    IpcMemApi, MemHandle, NcclApi, OptionalApis, PinnedApi,
};
use crate::platforms::{Capability, DeviceBackend, DeviceError, DeviceId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Call {
    GetDev,
    SetDev(c_int),
    SyncStream,
    DelStream,
    DelEvent,
    LastErr,
    BeginCap(c_int),
    EndCap,
    InstGraph,
    DelGraph,
    LaunchGraph,
    DelExec,
    NcclGroupStart,
    NcclGroupEnd,
    NcclAllReduce(usize),
    NcclDestroy(usize),
    NcclAbort(usize),
}

#[derive(Default)]
pub(super) struct FakeState {
    pub(super) count: c_int,
    pub(super) count_rc: c_int,
    pub(super) current: c_int,
    pub(super) next_handle: usize,
    pub(super) calls: Vec<Call>,
    pub(super) set_rcs: VecDeque<c_int>,
    pub(super) last_errs: VecDeque<c_int>,
    pub(super) destroy_rc: c_int,
    pub(super) record_rc: c_int,
    pub(super) query_rc: c_int,
    pub(super) alloc_rc: c_int,
    pub(super) free_rc: c_int,
    pub(super) memcpy_rcs: VecDeque<c_int>,
    pub(super) copies: Vec<(usize, usize, usize, c_int)>,
    pub(super) frees: Vec<usize>,
    pub(super) enable_peer_rc: c_int,
    pub(super) ipc_open_mem_rc: c_int,
    pub(super) ipc_open_mem_null: bool,
    pub(super) ipc_open_ev_null: bool,
    pub(super) ipc_closes: Vec<usize>,
    pub(super) memsets: Vec<(usize, c_int, usize)>,
    pub(super) ro_attr_rc: c_int,
    pub(super) ro_attr_val: c_int,
    pub(super) host_reg_rc: c_int,
    pub(super) host_unreg_rcs: VecDeque<c_int>,
    pub(super) host_regs: Vec<(usize, usize, c_uint)>,
    pub(super) host_unregs: Vec<usize>,
    pub(super) sync_rc: c_int,
    pub(super) begin_cap_rc: c_int,
    pub(super) end_cap_rc: c_int,
    pub(super) end_cap_null: bool,
    pub(super) inst_rc: c_int,
    pub(super) launch_rc: c_int,
    pub(super) del_exec_rc: c_int,
    pub(super) compute_major: c_int,
    pub(super) nccl_version: c_int,
    pub(super) nccl_init_rc: c_int,
    pub(super) nccl_init_partial: usize,
    pub(super) nccl_start_rc: c_int,
    pub(super) nccl_end_rc: c_int,
    pub(super) nccl_ar_rcs: VecDeque<c_int>,
    pub(super) nccl_async_errs: VecDeque<c_int>,
}

thread_local! {
    pub(super) static FAKE: RefCell<FakeState> = RefCell::new(FakeState::default());
}

pub(super) fn with_fake<R>(f: impl FnOnce(&mut FakeState) -> R) -> R {
    FAKE.with(|c| f(&mut c.borrow_mut()))
}
pub(super) fn reset_fake() {
    with_fake(|s| {
        *s = FakeState {
            count: 2,
            next_handle: 0x1000,
            ro_attr_val: 1,
            compute_major: 8,
            nccl_version: 22000,
            ..FakeState::default()
        }
    });
}

unsafe extern "C" fn ok1<A>(_: A) -> c_int {
    0
}
unsafe extern "C" fn ok3<A, B, C>(_: A, _: B, _: C) -> c_int {
    0
}
unsafe extern "C" fn get_cnt(o: *mut c_int) -> c_int {
    with_fake(|s| {
        unsafe { o.write(s.count) };
        s.count_rc
    })
}
unsafe extern "C" fn get_dev(o: *mut c_int) -> c_int {
    with_fake(|s| {
        s.calls.push(Call::GetDev);
        unsafe { o.write(s.current) };
        0
    })
}
unsafe extern "C" fn set_dev(d: c_int) -> c_int {
    with_fake(|s| {
        s.calls.push(Call::SetDev(d));
        let rc = s.set_rcs.pop_front().unwrap_or(0);
        if rc == 0 {
            s.current = d;
        }
        rc
    })
}
unsafe extern "C" fn peer(o: *mut c_int, _: c_int, _: c_int) -> c_int {
    unsafe { o.write(1) };
    0
}
unsafe extern "C" fn last_err() -> c_int {
    with_fake(|s| {
        s.calls.push(Call::LastErr);
        s.last_errs.pop_front().unwrap_or(0)
    })
}
unsafe extern "C" fn alloc_h(o: *mut Handle, _: c_uint) -> c_int {
    with_fake(|s| {
        s.next_handle += 16;
        unsafe { o.write(s.next_handle as Handle) };
        0
    })
}
unsafe extern "C" fn del<const EV: bool>(_: Handle) -> c_int {
    with_fake(|s| {
        s.calls
            .push(if EV { Call::DelEvent } else { Call::DelStream });
        s.destroy_rc
    })
}
unsafe extern "C" fn sync_st(_: Handle) -> c_int {
    with_fake(|s| {
        s.calls.push(Call::SyncStream);
        s.sync_rc
    })
}
unsafe extern "C" fn rec(_: Handle, _: Handle) -> c_int {
    with_fake(|s| s.record_rc)
}
unsafe extern "C" fn qry(_: Handle) -> c_int {
    with_fake(|s| s.query_rc)
}
unsafe extern "C" fn cu_dev(o: *mut c_int, ord: c_int) -> c_int {
    unsafe { o.write(ord + 10) };
    0
}
unsafe extern "C" fn cu_uuid(o: *mut [u8; 16], d: c_int) -> c_int {
    unsafe { o.write([d as u8; 16]) };
    0
}

pub(super) fn fake_core_api() -> CoreApi {
    CoreApi {
        get_device_count: get_cnt,
        get_device: get_dev,
        set_device: set_dev,
        can_access_peer: peer,
        last_error: last_err,
        stream_create: alloc_h,
        stream_destroy: del::<false>,
        stream_synchronize: sync_st,
        stream_wait: ok3,
        event_create: alloc_h,
        event_destroy: del::<true>,
        event_record: rec,
        event_query: qry,
        event_synchronize: ok1,
        cu_init: ok1,
        cu_device_get: cu_dev,
        cu_device_get_uuid: cu_uuid,
    }
}

pub(super) fn fake_d2d_api() -> D2dApi {
    unsafe extern "C" fn malloc(out: *mut Handle, bytes: usize) -> c_int {
        with_fake(|s| {
            if s.alloc_rc != 0 {
                return s.alloc_rc;
            }
            s.next_handle = (s.next_handle + 0x1000) & !0xfff;
            unsafe { out.write(s.next_handle as Handle) };
            s.next_handle += bytes;
            0
        })
    }
    unsafe extern "C" fn free(ptr: Handle) -> c_int {
        with_fake(|s| {
            s.frees.push(ptr as usize);
            s.free_rc
        })
    }
    unsafe extern "C" fn memcpy_async(
        dst: Handle,
        src: *const c_void,
        bytes: usize,
        kind: c_int,
        _: Handle,
    ) -> c_int {
        with_fake(|s| {
            let rc = s.memcpy_rcs.pop_front().unwrap_or(0);
            if rc == 0 {
                s.copies.push((dst as usize, src as usize, bytes, kind));
            }
            rc
        })
    }
    D2dApi {
        malloc,
        free,
        memcpy_async,
    }
}

pub(super) fn fake_ipc_mem_api() -> IpcMemApi {
    unsafe extern "C" fn enable(_: c_int, _: c_uint) -> c_int {
        with_fake(|s| s.enable_peer_rc)
    }
    unsafe extern "C" fn memset(p: Handle, v: c_int, n: usize, _: Handle) -> c_int {
        with_fake(|s| {
            s.memsets.push((p as usize, v, n));
            0
        })
    }
    unsafe extern "C" fn get_mem(out: *mut MemHandle, _: Handle) -> c_int {
        unsafe { out.write(MemHandle([0xAB; 64])) };
        0
    }
    unsafe extern "C" fn open_mem(out: *mut Handle, _: MemHandle, _: c_uint) -> c_int {
        with_fake(|s| {
            if s.ipc_open_mem_rc != 0 {
                return s.ipc_open_mem_rc;
            }
            let h = if s.ipc_open_mem_null {
                std::ptr::null_mut()
            } else {
                s.next_handle += 0x1000;
                s.next_handle as Handle
            };
            unsafe { out.write(h) };
            0
        })
    }
    unsafe extern "C" fn close_mem(p: Handle) -> c_int {
        with_fake(|s| {
            s.ipc_closes.push(p as usize);
            0
        })
    }
    IpcMemApi {
        enable_peer: enable,
        memset_async: memset,
        get_mem_handle: get_mem,
        open_mem_handle: open_mem,
        close_mem_handle: close_mem,
    }
}

pub(super) fn fake_ipc_event_api() -> IpcEventApi {
    unsafe extern "C" fn get_ev(out: *mut EventHandle, _: Handle) -> c_int {
        unsafe { out.write(EventHandle([0xCD; 64])) };
        0
    }
    unsafe extern "C" fn open_ev(out: *mut Handle, _: EventHandle) -> c_int {
        with_fake(|s| {
            let h = if s.ipc_open_ev_null {
                std::ptr::null_mut()
            } else {
                s.next_handle += 16;
                s.next_handle as Handle
            };
            unsafe { out.write(h) };
            0
        })
    }
    IpcEventApi {
        get_event_handle: get_ev,
        open_event_handle: open_ev,
    }
}

unsafe extern "C" fn fake_get_attr(out: *mut c_int, attr: c_int, _dev: c_int) -> c_int {
    with_fake(|s| {
        if attr == 113 {
            if s.ro_attr_rc == 0 {
                unsafe { out.write(s.ro_attr_val) };
            }
            return s.ro_attr_rc;
        }
        if attr == 75 {
            unsafe { out.write(s.compute_major) };
            return 0;
        }
        unsafe { out.write(0) };
        0
    })
}

pub(super) fn fake_pinned_api() -> PinnedApi {
    unsafe extern "C" fn host_reg(ptr: Handle, bytes: usize, flags: c_uint) -> c_int {
        with_fake(|s| {
            if s.host_reg_rc == 0 {
                s.host_regs.push((ptr as usize, bytes, flags));
            }
            s.host_reg_rc
        })
    }
    unsafe extern "C" fn host_unreg(ptr: Handle) -> c_int {
        with_fake(|s| {
            s.host_unregs.push(ptr as usize);
            s.host_unreg_rcs.pop_front().unwrap_or(0)
        })
    }
    PinnedApi {
        host_register: host_reg,
        host_unregister: host_unreg,
        device_get_attribute: fake_get_attr,
    }
}

pub(super) fn fake_graph_api() -> GraphApi {
    unsafe extern "C" fn begin_cap(_: Handle, mode: c_int) -> c_int {
        with_fake(|s| {
            s.calls.push(Call::BeginCap(mode));
            s.begin_cap_rc
        })
    }
    unsafe extern "C" fn end_cap(_: Handle, out: *mut Handle) -> c_int {
        with_fake(|s| {
            s.calls.push(Call::EndCap);
            let h = if s.end_cap_null || s.end_cap_rc != 0 {
                std::ptr::null_mut()
            } else {
                s.next_handle += 16;
                s.next_handle as Handle
            };
            unsafe { out.write(h) };
            s.end_cap_rc
        })
    }
    unsafe extern "C" fn inst(out: *mut Handle, _: Handle, _: c_ulonglong) -> c_int {
        with_fake(|s| {
            s.calls.push(Call::InstGraph);
            if s.inst_rc != 0 {
                return s.inst_rc;
            }
            s.next_handle += 16;
            unsafe { out.write(s.next_handle as Handle) };
            0
        })
    }
    unsafe extern "C" fn del_g(_: Handle) -> c_int {
        with_fake(|s| {
            s.calls.push(Call::DelGraph);
            0
        })
    }
    unsafe extern "C" fn launch(_: Handle, _: Handle) -> c_int {
        with_fake(|s| {
            s.calls.push(Call::LaunchGraph);
            s.launch_rc
        })
    }
    unsafe extern "C" fn del_exec(_: Handle) -> c_int {
        with_fake(|s| {
            s.calls.push(Call::DelExec);
            s.del_exec_rc
        })
    }
    GraphApi {
        stream_begin_capture: begin_cap,
        stream_end_capture: end_cap,
        graph_instantiate: inst,
        graph_destroy: del_g,
        graph_launch: launch,
        graph_exec_destroy: del_exec,
    }
}

pub(super) fn fake_nccl_api() -> NcclApi {
    unsafe extern "C" fn get_ver(out: *mut c_int) -> c_int {
        with_fake(|s| {
            unsafe { out.write(s.nccl_version) };
            0
        })
    }
    unsafe extern "C" fn init_all(out: *mut Handle, ndev: c_int, _devs: *const c_int) -> c_int {
        with_fake(|s| {
            s.current = 1; // Simulate NCCL changing current device internally.
            let n = if s.nccl_init_rc != 0 {
                s.nccl_init_partial.min(ndev as usize)
            } else {
                ndev as usize
            };
            for i in 0..n {
                s.next_handle += 16;
                unsafe { out.add(i).write(s.next_handle as Handle) };
            }
            s.nccl_init_rc
        })
    }
    unsafe extern "C" fn destroy(c: Handle) -> c_int {
        with_fake(|s| {
            s.calls.push(Call::NcclDestroy(c as usize));
            0
        })
    }
    unsafe extern "C" fn abort(c: Handle) -> c_int {
        with_fake(|s| {
            s.calls.push(Call::NcclAbort(c as usize));
            0
        })
    }
    unsafe extern "C" fn async_err(_: Handle, out: *mut c_int) -> c_int {
        with_fake(|s| {
            let e = s.nccl_async_errs.pop_front().unwrap_or(0);
            unsafe { out.write(e) };
            0
        })
    }
    unsafe extern "C" fn grp_start() -> c_int {
        with_fake(|s| {
            s.calls.push(Call::NcclGroupStart);
            s.nccl_start_rc
        })
    }
    unsafe extern "C" fn grp_end() -> c_int {
        with_fake(|s| {
            s.calls.push(Call::NcclGroupEnd);
            s.nccl_end_rc
        })
    }
    unsafe extern "C" fn all_reduce(
        _: *const c_void,
        _: Handle,
        count: usize,
        _: c_int,
        _: c_int,
        _: Handle,
        _: Handle,
    ) -> c_int {
        with_fake(|s| {
            s.calls.push(Call::NcclAllReduce(count));
            s.nccl_ar_rcs.pop_front().unwrap_or(0)
        })
    }
    NcclApi {
        get_version: get_ver,
        comm_init_all: init_all,
        comm_destroy: destroy,
        comm_abort: abort,
        comm_get_async_error: async_err,
        group_start: grp_start,
        group_end: grp_end,
        all_reduce,
        _lib: None,
    }
}

pub(super) fn fake_optional_apis() -> OptionalApis {
    OptionalApis {
        d2d: Ok(fake_d2d_api()),
        ipc_mem: Ok(fake_ipc_mem_api()),
        ipc_event: Ok(fake_ipc_event_api()),
        pinned: Ok(fake_pinned_api()),
        graph: Ok(fake_graph_api()),
        nccl: Ok(fake_nccl_api()),
        device_get_attribute: Some(fake_get_attr),
    }
}

pub(super) fn fake_runtime() -> crate::platforms::DeviceResult<std::sync::Arc<CudaRuntime>> {
    CudaRuntime::from_api(fake_core_api(), fake_optional_apis(), None)
}

pub(super) fn fake_backend() -> CudaBackend {
    reset_fake();
    CudaBackend::from_runtime(fake_runtime().unwrap())
}

#[test]
fn device_count_zero_vs_error_and_metadata() {
    reset_fake();
    with_fake(|s| s.count = 0);
    let z = CudaBackend::from_runtime(fake_runtime().unwrap());
    assert!(
        z.device_count() == 0 && z.current_device().is_err() && z.caps(DeviceId::cuda(0)).is_err()
    );

    reset_fake();
    with_fake(|s| {
        s.count_rc = 100;
        s.last_errs.push_back(700);
    });
    let err = fake_runtime().err().unwrap();
    assert!(matches!(
        err,
        DeviceError::Cuda {
            code: 100,
            last: Some(700),
            ..
        }
    ));

    let b = fake_backend();
    let caps = b.caps(DeviceId::cuda(1)).unwrap();
    assert!(b.device_count() == 2 && b.current_device().unwrap() == DeviceId::cuda(0));
    assert!(caps.supports(Capability::Streams) && caps.supports(Capability::Events));
    assert_eq!(b.uuid(DeviceId::cuda(1)).unwrap(), [11u8; 16]);
    assert!(
        b.can_access_peer(DeviceId::cuda(0), DeviceId::cuda(1))
            .unwrap()
    );
}

#[test]
fn device_scope_nested_switch_failures_cleanup_and_panic_restore() {
    let b = fake_backend();
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    DeviceScope::run(&b.rt, d1, false, || {
        assert_eq!(with_fake(|s| s.current), 1);
        DeviceScope::run(&b.rt, d0, false, || {
            assert_eq!(with_fake(|s| s.current), 0);
            Ok(())
        })?;
        assert_eq!(with_fake(|s| s.current), 1);
        Ok(())
    })
    .unwrap();
    assert_eq!(with_fake(|s| s.current), 0);

    let p = catch_unwind(AssertUnwindSafe(|| {
        let _ = DeviceScope::run(&b.rt, d1, false, || -> Result<(), _> { panic!("boom") });
    }));
    assert!(p.is_err() && with_fake(|s| s.current) == 0 && !b.rt.is_poisoned());

    with_fake(|s| {
        s.calls.clear();
        s.set_rcs.extend([101, 0]);
    });
    let e = DeviceScope::run(&b.rt, d1, false, || Ok(())).unwrap_err();
    assert!(matches!(e, DeviceError::Cuda { code: 101, .. }) && !b.rt.is_poisoned());
    let log = with_fake(|s| s.calls.clone());
    assert_eq!(
        log,
        [
            Call::GetDev,
            Call::SetDev(1),
            Call::LastErr,
            Call::SetDev(0)
        ]
    );

    with_fake(|s| s.set_rcs.extend([0, 202]));
    let op = || -> Result<(), _> { Err(DeviceError::InvalidState("op")) };
    let e = DeviceScope::run(&b.rt, d1, false, op).unwrap_err();
    assert!(matches!(
        e,
        DeviceError::Cleanup {
            phase: "restore",
            ..
        }
    ));
    assert!(b.rt.is_poisoned() && matches!(b.stream(d0), Err(DeviceError::Poisoned)));
}
