// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{c_int, c_void};
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;

use super::tests::{Call, fake_backend, fake_core_api, fake_optional_apis, with_fake};
use super::{CopySpan, CudaBackend, CudaRuntime, Direction, Handle, HostMode, LibMissing};
use crate::platforms::{Capability, DeviceBackend, DeviceError, DeviceId};

fn count_call(target: Call) -> usize {
    with_fake(|s| s.calls.iter().filter(|&&c| c == target).count())
}

#[test]
fn graph_capture_panic_dual_failure_instantiate_failure_and_destroy_counts() {
    let b = fake_backend();
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    assert!(b.caps(d0).unwrap().supports(Capability::Graph));

    // 1. Normal capture, replay, wait_input, event_after_replay, and exact close order:
    //    drain -> exec_destroy -> stream_destroy.
    let s0 = b.stream(d0).unwrap();
    let mut ev_in = b.event(d0).unwrap();
    let mut ev_out = b.event(d0).unwrap();
    let prep = b.stream(d0).unwrap();
    ev_in.record(prep.as_ref()).unwrap();

    with_fake(|s| s.calls.clear());
    let mut g = unsafe {
        s0.capture(|st| {
            st.submit_native("fakeOp", |raw| {
                assert!(!raw.is_null());
                0
            })
        })
    }
    .unwrap();
    assert_eq!(g.device(), d0);
    // Template graph MUST be destroyed immediately after instantiate!
    assert_eq!(
        (
            count_call(Call::BeginCap(1)),
            count_call(Call::EndCap),
            count_call(Call::InstGraph),
            count_call(Call::DelGraph),
            count_call(Call::DelExec),
            count_call(Call::DelStream),
        ),
        (1, 1, 1, 1, 0, 0)
    );

    g.wait_input(&ev_in).unwrap();
    unsafe { g.replay() }.unwrap();
    g.event_after_replay(&mut ev_out).unwrap();
    assert_eq!(count_call(Call::LaunchGraph), 1);

    with_fake(|s| s.calls.clear());
    g.close().unwrap();
    let order: Vec<Call> = with_fake(|s| {
        s.calls
            .iter()
            .copied()
            .filter(|c| matches!(c, Call::SyncStream | Call::DelExec | Call::DelStream))
            .collect()
    });
    assert_eq!(
        order,
        vec![Call::SyncStream, Call::DelExec, Call::DelStream]
    );

    // 2. Panic during capture -> end_capture runs EXACTLY once, template graph destroyed,
    //    device restored, stream destroyed, runtime healthy!
    let s_panic = b.stream(d1).unwrap();
    with_fake(|s| {
        s.calls.clear();
        s.current = 0;
    });
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = unsafe { s_panic.capture(|_| -> Result<(), _> { panic!("capture boom") }) };
    }));
    assert!(res.is_err());
    assert_eq!(with_fake(|s| s.current), 0);
    assert!(!b.rt.is_poisoned());
    assert_eq!(
        (
            count_call(Call::BeginCap(1)),
            count_call(Call::EndCap),
            count_call(Call::DelGraph),
            count_call(Call::DelStream),
        ),
        (1, 1, 1, 1)
    );

    // 3. Submit failure + end_capture failure -> Cleanup { phase: "end_capture", primary, secondary }.
    let s_dual = b.stream(d0).unwrap();
    with_fake(|s| {
        s.calls.clear();
        s.end_cap_rc = 901;
    });
    let err = unsafe { s_dual.capture(|st| st.submit_native("badOp", |_| 900)) }
        .err()
        .unwrap();
    assert!(matches!(
        err,
        DeviceError::Cleanup {
            phase: "end_capture",
            primary,
            secondary,
        } if matches!(*primary, DeviceError::Cuda { op: "badOp", code: 900, .. })
          && matches!(*secondary, DeviceError::Cuda { op: "cudaStreamEndCapture", code: 901, .. })
    ));
    assert_eq!(
        (count_call(Call::EndCap), count_call(Call::DelStream)),
        (1, 1)
    );
    with_fake(|s| s.end_cap_rc = 0);

    // 4. Instantiate failure -> template graph still destroyed once, stream destroyed once, zero exec destroys.
    let s_inst = b.stream(d0).unwrap();
    with_fake(|s| {
        s.calls.clear();
        s.inst_rc = 700;
    });
    let inst_err = unsafe { s_inst.capture(|_| Ok(())) }.err().unwrap();
    assert!(matches!(
        inst_err,
        DeviceError::Cuda {
            op: "cudaGraphInstantiateWithFlags",
            code: 700,
            ..
        }
    ));
    assert_eq!(
        (
            count_call(Call::EndCap),
            count_call(Call::InstGraph),
            count_call(Call::DelGraph),
            count_call(Call::DelExec),
            count_call(Call::DelStream),
        ),
        (1, 1, 1, 0, 1)
    );
    with_fake(|s| s.inst_rc = 0);

    // 5. Replayed GraphExec dropped without close -> does NOT destroy exec or stream!
    let s_inf = b.stream(d0).unwrap();
    let mut g_inf = unsafe { s_inf.capture(|_| Ok(())) }.unwrap();
    unsafe { g_inf.replay() }.unwrap();
    with_fake(|s| s.calls.clear());
    drop(g_inf);
    assert_eq!(
        (count_call(Call::DelExec), count_call(Call::DelStream)),
        (0, 0)
    );

    // 6. Never-replayed GraphExec dropped without close -> destroys exec once and stream once.
    let s_idle = b.stream(d0).unwrap();
    let g_idle = unsafe { s_idle.capture(|_| Ok(())) }.unwrap();
    with_fake(|s| s.calls.clear());
    drop(g_idle);
    assert_eq!(
        (count_call(Call::DelExec), count_call(Call::DelStream)),
        (1, 1)
    );

    // 7. Failed drain during close -> does NOT destroy exec or stream!
    let s_drain = b.stream(d0).unwrap();
    let mut g_drain = unsafe { s_drain.capture(|_| Ok(())) }.unwrap();
    unsafe { g_drain.replay() }.unwrap();
    with_fake(|s| {
        s.calls.clear();
        s.sync_rc = 719;
    });
    assert!(matches!(
        g_drain.close(),
        Err(DeviceError::Cuda {
            op: "cudaStreamSynchronize",
            code: 719,
            ..
        })
    ));
    assert_eq!(
        (count_call(Call::DelExec), count_call(Call::DelStream)),
        (0, 0)
    );
    assert!(b.rt.is_poisoned());
    with_fake(|s| s.sync_rc = 0);

    // 8. Missing graph symbols clear Capability::Graph without blocking streams.
    let mut opt = fake_optional_apis();
    opt.graph = Err(LibMissing::from_err(DeviceError::Library {
        lib: "libcudart".into(),
        symbol: Some("cudaGraphLaunch".into()),
        detail: "missing".into(),
    }));
    let b_no_g =
        CudaBackend::from_runtime(CudaRuntime::from_api(fake_core_api(), opt, None).unwrap());
    assert!(b_no_g.caps(d0).unwrap().supports(Capability::Streams));
    assert!(!b_no_g.caps(d0).unwrap().supports(Capability::Graph));
    let s_ng = b_no_g.stream(d0).unwrap();
    assert!(matches!(
        unsafe { s_ng.capture(|_| Ok(())) },
        Err(DeviceError::Library { .. })
    ));

    ev_in.close().unwrap();
    ev_out.close().unwrap();
    prep.close().unwrap();
}

#[test]
#[ignore = "requires two visible CUDA devices"]
fn hardware_two_dedicated_streams_fixed_addr_replay_swap() {
    type MemcpyAsync = unsafe extern "C" fn(Handle, *const c_void, usize, c_int, Handle) -> c_int;

    let cuda = CudaBackend::load().unwrap();
    assert!(cuda.device_count() >= 2);
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    assert!(cuda.caps(d0).unwrap().supports(Capability::Graph));

    let lib = &cuda.rt._libs.as_ref().unwrap().0;
    let memcpy_async: MemcpyAsync = unsafe { lib.load_fn(c"cudaMemcpyAsync").unwrap() };

    let len = 4096usize;
    let nz = NonZeroUsize::new(len).unwrap();
    let in_a = cuda.alloc(d0, nz).unwrap();
    let mid_a = cuda.alloc(d0, nz).unwrap();
    let out_a = cuda.alloc(d0, nz).unwrap();
    let in_b = cuda.alloc(d0, nz).unwrap();
    let out_b = cuda.alloc(d0, nz).unwrap();

    // Capture two independent graphs on two dedicated streams (with current device set to d1).
    cuda.rt.raw_set_device(1).unwrap();
    let s_a = cuda.stream(d0).unwrap();
    let s_b = cuda.stream(d0).unwrap();

    let mut g_a = unsafe {
        s_a.capture(|st| {
            let span = CopySpan {
                src: in_a.view(),
                src_offset: 0,
                dst_offset: 0,
                bytes: len,
            };
            st.copy_d2d(mid_a.view(), &[span])?;
            st.submit_native("cudaMemcpyAsync", |raw| {
                memcpy_async(
                    out_a.view().as_ptr().as_ptr().cast(),
                    mid_a.view().as_ptr().as_ptr().cast(),
                    len,
                    3,
                    raw,
                )
            })
        })
    }
    .unwrap();
    let mut g_b = unsafe {
        s_b.capture(|st| {
            st.submit_native("cudaMemcpyAsync", |raw| {
                memcpy_async(
                    out_b.view().as_ptr().as_ptr().cast(),
                    in_b.view().as_ptr().as_ptr().cast(),
                    len,
                    3,
                    raw,
                )
            })
        })
    }
    .unwrap();
    assert_eq!(cuda.current_device().unwrap(), d1);

    let prep = cuda.stream(d0).unwrap();
    let read = cuda.stream(d0).unwrap();
    let mut in_ready_a = cuda.event(d0).unwrap();
    let mut in_ready_b = cuda.event(d0).unwrap();
    let mut out_done_a = cuda.event(d0).unwrap();
    let mut out_done_b = cuda.event(d0).unwrap();

    let mut host_in_a = vec![0u8; len];
    let mut host_in_b = vec![0u8; len];
    let mut host_out_a = vec![0u8; len];
    let mut host_out_b = vec![0u8; len];

    let reg_wr = |v: &mut Vec<u8>| {
        unsafe {
            cuda.register_host(
                d0,
                NonNull::new(v.as_mut_ptr()).unwrap(),
                nz,
                HostMode::Writable,
            )
        }
        .unwrap()
    };
    let mut reg_in_a = reg_wr(&mut host_in_a);
    let mut reg_in_b = reg_wr(&mut host_in_b);
    let mut reg_out_a = reg_wr(&mut host_out_a);
    let mut reg_out_b = reg_wr(&mut host_out_b);

    for round in 1u8..=3 {
        for i in 0..len {
            host_in_a[i] = round.wrapping_mul(31).wrapping_add((i & 0xff) as u8);
            host_in_b[i] = round.wrapping_mul(53).wrapping_add(((i * 3) & 0xff) as u8);
        }
        host_out_a.fill(0);
        host_out_b.fill(0);

        unsafe {
            reg_in_a
                .copy(prep.as_ref(), 0..len, in_a.view(), Direction::H2D)
                .unwrap();
        }
        in_ready_a.record(prep.as_ref()).unwrap();
        unsafe {
            reg_in_b
                .copy(prep.as_ref(), 0..len, in_b.view(), Direction::H2D)
                .unwrap();
        }
        in_ready_b.record(prep.as_ref()).unwrap();

        g_a.wait_input(&in_ready_a).unwrap();
        unsafe { g_a.replay() }.unwrap();
        g_a.event_after_replay(&mut out_done_a).unwrap();

        g_b.wait_input(&in_ready_b).unwrap();
        unsafe { g_b.replay() }.unwrap();
        g_b.event_after_replay(&mut out_done_b).unwrap();

        read.as_ref().wait(&out_done_a).unwrap();
        unsafe {
            reg_out_a
                .copy(read.as_ref(), 0..len, out_a.view(), Direction::D2H)
                .unwrap();
        }
        read.as_ref().wait(&out_done_b).unwrap();
        unsafe {
            reg_out_b
                .copy(read.as_ref(), 0..len, out_b.view(), Direction::D2H)
                .unwrap();
        }
        read.as_ref().drain().unwrap();

        assert_eq!(host_out_a, host_in_a);
        assert_eq!(host_out_b, host_in_b);
        assert_eq!(cuda.current_device().unwrap(), d1);
    }

    g_a.close().unwrap();
    g_b.close().unwrap();
    unsafe {
        reg_in_a.close().unwrap();
        reg_in_b.close().unwrap();
        reg_out_a.close().unwrap();
        reg_out_b.close().unwrap();
    }
    in_ready_a.close().unwrap();
    in_ready_b.close().unwrap();
    out_done_a.close().unwrap();
    out_done_b.close().unwrap();
    prep.close().unwrap();
    read.close().unwrap();
    unsafe {
        in_a.close().unwrap();
        mid_a.close().unwrap();
        out_a.close().unwrap();
        in_b.close().unwrap();
        out_b.close().unwrap();
    }
}

#[test]
#[ignore = "requires CUDA device"]
fn hardware_intentional_capture_failure_leaves_zero_sticky_errors() {
    let cuda = CudaBackend::load().unwrap();
    let d0 = DeviceId::cuda(0);

    // Synchronizing a capturing stream is illegal in CUDA and invalidates capture.
    let bad_stream = cuda.stream(d0).unwrap();
    let sync_fn = cuda.rt.api.stream_synchronize;
    let err = unsafe {
        bad_stream.capture(|st| st.submit_native("cudaStreamSynchronize", |raw| sync_fn(raw)))
    }
    .err()
    .unwrap();
    assert!(matches!(
        err,
        DeviceError::Cuda { .. } | DeviceError::Cleanup { .. }
    ));

    // Must leave ZERO sticky CUDA errors on the thread.
    let sticky = unsafe { (cuda.rt.api.last_error)() };
    assert_eq!(
        sticky, 0,
        "unexpected sticky CUDA error after failed capture"
    );

    // Backend stays healthy and a fresh dedicated stream can capture & replay cleanly.
    let len = 1024usize;
    let nz = NonZeroUsize::new(len).unwrap();
    let src = cuda.alloc(d0, nz).unwrap();
    let dst = cuda.alloc(d0, nz).unwrap();
    let mut h_in = vec![0x6Au8; len];
    let mut h_out = vec![0u8; len];
    let reg_wr = |v: &mut Vec<u8>| {
        unsafe {
            cuda.register_host(
                d0,
                NonNull::new(v.as_mut_ptr()).unwrap(),
                nz,
                HostMode::Writable,
            )
        }
        .unwrap()
    };
    let mut r_in = reg_wr(&mut h_in);
    let mut r_out = reg_wr(&mut h_out);
    let io = cuda.stream(d0).unwrap();
    unsafe { r_in.copy(io.as_ref(), 0..len, src.view(), Direction::H2D) }.unwrap();
    io.as_ref().drain().unwrap();

    let good_stream = cuda.stream(d0).unwrap();
    let mut graph = unsafe {
        good_stream.capture(|st| {
            let span = CopySpan {
                src: src.view(),
                src_offset: 0,
                dst_offset: 0,
                bytes: len,
            };
            st.copy_d2d(dst.view(), &[span]).map(|_| ())
        })
    }
    .unwrap();
    unsafe { graph.replay() }.unwrap();
    let mut done = cuda.event(d0).unwrap();
    graph.event_after_replay(&mut done).unwrap();
    io.as_ref().wait(&done).unwrap();
    unsafe { r_out.copy(io.as_ref(), 0..len, dst.view(), Direction::D2H) }.unwrap();
    io.as_ref().drain().unwrap();
    assert_eq!(h_out, h_in);

    graph.close().unwrap();
    done.close().unwrap();
    io.close().unwrap();
    unsafe {
        r_in.close().unwrap();
        r_out.close().unwrap();
        src.close().unwrap();
        dst.close().unwrap();
    }
}
