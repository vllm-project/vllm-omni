// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::num::NonZeroUsize;
use std::ptr::NonNull;
use std::thread;
use std::time::{Duration, Instant};

use super::tests::{
    Call, fake_backend, fake_core_api, fake_optional_apis, fake_runtime, reset_fake, with_fake,
};
use super::{CudaBackend, CudaRuntime, DType, Direction, HostMode, LibMissing, RankIo, ReduceOp};
use crate::platforms::memory::DeviceSlice;
use crate::platforms::{Capability, DeviceBackend, DeviceError, DeviceId};

fn slice(dev: DeviceId, addr: usize, bytes: usize) -> DeviceSlice<'static> {
    unsafe { DeviceSlice::from_raw(dev, NonNull::new(addr as *mut u8).unwrap(), bytes) }.unwrap()
}

fn count_matching(pred: impl Fn(Call) -> bool) -> usize {
    with_fake(|s| s.calls.iter().copied().filter(|&c| pred(c)).count())
}

#[test]
fn nccl_three_rank_validation_partial_init_group_errors_async_and_single_release() {
    reset_fake();
    with_fake(|s| s.count = 3);
    let b = CudaBackend::from_runtime(fake_runtime().unwrap());
    let (d0, d1, d2) = (DeviceId::cuda(0), DeviceId::cuda(1), DeviceId::cuda(2));
    assert!(b.caps(d0).unwrap().supports(Capability::Nccl));

    // Duplicate devices, < 2 devices, invalid device rejected without NCCL calls.
    assert!(matches!(
        b.nccl_group(&[]),
        Err(DeviceError::InvalidRange(_))
    ));
    assert!(matches!(
        b.nccl_group(&[d0]),
        Err(DeviceError::InvalidRange(_))
    ));
    assert!(matches!(
        b.nccl_group(&[d0, d1, d0]),
        Err(DeviceError::InvalidState(_))
    ));
    assert!(matches!(
        b.nccl_group(&[d0, DeviceId::cuda(9)]),
        Err(DeviceError::InvalidDevice { .. })
    ));

    // Partial init failure aborts all partially initialized comms once; zero destroys.
    with_fake(|s| {
        s.calls.clear();
        s.current = 0;
        s.nccl_init_rc = 2;
        s.nccl_init_partial = 2;
    });
    assert!(matches!(
        b.nccl_group(&[d0, d1, d2]),
        Err(DeviceError::Nccl {
            op: "ncclCommInitAll",
            code: 2,
            rank: None,
        })
    ));
    assert_eq!(with_fake(|s| s.current), 0); // Device restored even though fake init changed it!
    assert_eq!(
        (
            count_matching(|c| matches!(c, Call::NcclAbort(_))),
            count_matching(|c| matches!(c, Call::NcclDestroy(_))),
        ),
        (2, 0)
    );
    with_fake(|s| {
        s.nccl_init_rc = 0;
        s.nccl_init_partial = 0;
    });

    // Normal 3-rank group: validate count overflow, alignment, size, order, single in-flight,
    // poll (ncclInProgress / event pending -> false, then true), and single destroy per rank!
    let (s0, s1, s2) = (
        b.stream(d0).unwrap(),
        b.stream(d1).unwrap(),
        b.stream(d2).unwrap(),
    );
    let mut g = b.nccl_group(&[d0, d1, d2]).unwrap();
    assert_eq!(g.devices(), &[d0, d1, d2]);
    assert_eq!(with_fake(|s| s.current), 0);

    let nz = |n| NonZeroUsize::new(n).unwrap();
    let rio = |stream, dev, addr| RankIo {
        stream,
        buffer: slice(dev, addr, 64),
    };
    let ok_ranks = [
        rio(s0.as_ref(), d0, 0x1000),
        rio(s1.as_ref(), d1, 0x2000),
        rio(s2.as_ref(), d2, 0x3000),
    ];

    // Overflow, too small, misaligned F32 (+2), misaligned BF16 (+1), wrong rank order.
    let mis_f32 = [rio(s0.as_ref(), d0, 0x1002), ok_ranks[1], ok_ranks[2]];
    let mis_bf16 = [ok_ranks[0], rio(s1.as_ref(), d1, 0x2001), ok_ranks[2]];
    for (r, cnt, dt, op) in [
        (&ok_ranks, NonZeroUsize::MAX, DType::F32, ReduceOp::Sum),
        (&ok_ranks, nz(17), DType::F32, ReduceOp::Sum),
        (&mis_f32, nz(4), DType::F32, ReduceOp::Sum),
        (&mis_bf16, nz(4), DType::BF16, ReduceOp::Max),
    ] {
        assert!(matches!(
            unsafe { g.all_reduce(r, cnt, dt, op) },
            Err(DeviceError::InvalidRange(_))
        ));
    }
    let swapped = [ok_ranks[1], ok_ranks[0], ok_ranks[2]];
    assert!(matches!(
        unsafe { g.all_reduce(&swapped, nz(4), DType::F16, ReduceOp::Sum) },
        Err(DeviceError::DeviceMismatch { .. })
    ));

    // Launch valid 3-rank BF16 all-reduce.
    with_fake(|s| s.calls.clear());
    unsafe {
        g.all_reduce(
            &ok_ranks,
            NonZeroUsize::new(8).unwrap(),
            DType::BF16,
            ReduceOp::Sum,
        )
    }
    .unwrap();
    assert_eq!(
        (
            count_matching(|c| c == Call::NcclGroupStart),
            count_matching(|c| c == Call::NcclAllReduce(8)),
            count_matching(|c| c == Call::NcclGroupEnd),
        ),
        (1, 3, 1)
    );

    // Second concurrent batch rejected (single in-flight batch!).
    assert!(matches!(
        unsafe {
            g.all_reduce(
                &ok_ranks,
                NonZeroUsize::new(8).unwrap(),
                DType::BF16,
                ReduceOp::Sum,
            )
        },
        Err(DeviceError::InvalidState(_))
    ));

    // Poll returns false on ncclInProgress (7) and on event not ready (600), then true.
    with_fake(|s| s.nccl_async_errs.extend([0, 7, 0]));
    assert!(!g.poll().unwrap());
    with_fake(|s| s.query_rc = 600);
    assert!(!g.poll().unwrap());
    with_fake(|s| s.query_rc = 0);
    assert!(g.poll().unwrap());

    // Close destroys each of the 3 comms ONCE, zero aborts.
    with_fake(|s| s.calls.clear());
    g.close().unwrap();
    assert_eq!(
        (
            count_matching(|c| matches!(c, Call::NcclDestroy(_))),
            count_matching(|c| matches!(c, Call::NcclAbort(_))),
        ),
        (3, 0)
    );

    // Mid-group all_reduce failure on rank 1 MUST still call ncclGroupEnd once!
    // Drop of failed group aborts all 3 ranks once (zero destroys).
    let mut g_mid = b.nccl_group(&[d0, d1, d2]).unwrap();
    with_fake(|s| {
        s.calls.clear();
        s.nccl_ar_rcs.extend([0, 3]);
    });
    assert!(matches!(
        unsafe {
            g_mid.all_reduce(
                &ok_ranks,
                NonZeroUsize::new(4).unwrap(),
                DType::F32,
                ReduceOp::Sum,
            )
        },
        Err(DeviceError::Nccl {
            op: "ncclAllReduce",
            code: 3,
            rank: Some(1),
        })
    ));
    assert_eq!(
        (
            count_matching(|c| c == Call::NcclGroupStart),
            count_matching(|c| c == Call::NcclGroupEnd),
        ),
        (1, 1)
    );
    with_fake(|s| s.calls.clear());
    drop(g_mid);
    assert_eq!(
        (
            count_matching(|c| matches!(c, Call::NcclAbort(_))),
            count_matching(|c| matches!(c, Call::NcclDestroy(_))),
        ),
        (3, 0)
    );

    // Mid-group failure + group_end failure -> Cleanup { phase: "ncclGroupEnd" }.
    let mut g_dual = b.nccl_group(&[d0, d1, d2]).unwrap();
    with_fake(|s| {
        s.nccl_ar_rcs.extend([4]);
        s.nccl_end_rc = 5;
    });
    assert!(matches!(
        unsafe {
            g_dual.all_reduce(
                &ok_ranks,
                NonZeroUsize::new(4).unwrap(),
                DType::F32,
                ReduceOp::Sum,
            )
        },
        Err(DeviceError::Cleanup {
            phase: "ncclGroupEnd",
            ..
        })
    ));
    with_fake(|s| {
        s.nccl_end_rc = 0;
        s.calls.clear();
    });
    g_dual.abort().unwrap();
    assert_eq!(count_matching(|c| matches!(c, Call::NcclAbort(_))), 3);

    // GroupEnd failure alone -> abort once, zero destroys.
    let mut g_end = b.nccl_group(&[d0, d1, d2]).unwrap();
    with_fake(|s| s.nccl_end_rc = 6);
    assert!(matches!(
        unsafe {
            g_end.all_reduce(
                &ok_ranks,
                NonZeroUsize::new(4).unwrap(),
                DType::F16,
                ReduceOp::Max,
            )
        },
        Err(DeviceError::Nccl {
            op: "ncclGroupEnd",
            code: 6,
            rank: None,
        })
    ));
    with_fake(|s| {
        s.nccl_end_rc = 0;
        s.calls.clear();
    });
    g_end.abort().unwrap();
    assert_eq!(count_matching(|c| matches!(c, Call::NcclAbort(_))), 3);

    // Async error during poll marks group failed; close() refuses destroy and aborts instead!
    let mut g_async = b.nccl_group(&[d0, d1, d2]).unwrap();
    unsafe {
        g_async.all_reduce(
            &ok_ranks,
            NonZeroUsize::new(4).unwrap(),
            DType::F32,
            ReduceOp::Sum,
        )
    }
    .unwrap();
    with_fake(|s| s.nccl_async_errs.extend([0, 5, 0]));
    assert!(matches!(
        g_async.poll(),
        Err(DeviceError::Nccl {
            op: "ncclCommGetAsyncError",
            code: 5,
            rank: Some(1),
        })
    ));
    with_fake(|s| s.calls.clear());
    assert!(matches!(g_async.close(), Err(DeviceError::InvalidState(_))));
    assert_eq!(
        (
            count_matching(|c| matches!(c, Call::NcclDestroy(_))),
            count_matching(|c| matches!(c, Call::NcclAbort(_))),
            count_matching(|c| c == Call::DelEvent),
        ),
        (0, 3, 0)
    );

    // BF16 rejected when NCCL version < 21000 or compute capability < 8.
    for (ver, maj) in [(20909, 8), (22000, 7)] {
        reset_fake();
        with_fake(|s| {
            s.count = 2;
            s.nccl_version = ver;
            s.compute_major = maj;
        });
        let bn = CudaBackend::from_runtime(fake_runtime().unwrap());
        let (sa, sb) = (bn.stream(d0).unwrap(), bn.stream(d1).unwrap());
        let mut gn = bn.nccl_group(&[d0, d1]).unwrap();
        let r = [
            RankIo {
                stream: sa.as_ref(),
                buffer: slice(d0, 0x1000, 32),
            },
            RankIo {
                stream: sb.as_ref(),
                buffer: slice(d1, 0x2000, 32),
            },
        ];
        assert!(matches!(
            unsafe {
                gn.all_reduce(
                    &r,
                    NonZeroUsize::new(4).unwrap(),
                    DType::BF16,
                    ReduceOp::Sum,
                )
            },
            Err(DeviceError::Unsupported {
                cap: Some(Capability::Nccl),
                ..
            })
        ));
        gn.close().unwrap();
        sa.close().unwrap();
        sb.close().unwrap();
    }

    // Missing pinned symbols do NOT break NCCL BF16 compute-capability probing.
    let _ = fake_backend();
    let mut opt_np = fake_optional_apis();
    opt_np.pinned = Err(LibMissing::from_err(DeviceError::Library {
        lib: "libcudart".into(),
        symbol: Some("cudaHostRegister".into()),
        detail: "missing".into(),
    }));
    let b_np =
        CudaBackend::from_runtime(CudaRuntime::from_api(fake_core_api(), opt_np, None).unwrap());
    let (sa, sb) = (b_np.stream(d0).unwrap(), b_np.stream(d1).unwrap());
    let mut g_np = b_np.nccl_group(&[d0, d1]).unwrap();
    let r_np = [rio(sa.as_ref(), d0, 0x1000), rio(sb.as_ref(), d1, 0x2000)];
    unsafe { g_np.all_reduce(&r_np, nz(4), DType::BF16, ReduceOp::Sum) }.unwrap();
    assert!(g_np.poll().unwrap());
    g_np.close().unwrap();
    sa.close().unwrap();
    sb.close().unwrap();

    // Missing libnccl clears Capability::Nccl without blocking streams.
    let _ = fake_backend();
    let mut opt = fake_optional_apis();
    opt.nccl = Err(LibMissing::from_err(DeviceError::Library {
        lib: "libnccl.so.2".into(),
        symbol: None,
        detail: "missing".into(),
    }));
    let b_no_nccl =
        CudaBackend::from_runtime(CudaRuntime::from_api(fake_core_api(), opt, None).unwrap());
    assert!(b_no_nccl.caps(d0).unwrap().supports(Capability::Streams));
    assert!(!b_no_nccl.caps(d0).unwrap().supports(Capability::Nccl));
    assert!(matches!(
        b_no_nccl.nccl_group(&[d0, d1]),
        Err(DeviceError::Library { .. })
    ));

    s0.close().unwrap();
    s1.close().unwrap();
    s2.close().unwrap();
}

// Encode exact small values in F16 / BF16 / F32 bit patterns without rounding.
fn f32_to_bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0 {
        return sign;
    }
    let h_exp = (exp - 127 + 15) as u16;
    let h_frac = (frac >> 13) as u16;
    sign | (h_exp << 10) | h_frac
}

fn encode_values(vals: &[f32], dtype: DType) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * dtype.elem_bytes());
    for &v in vals {
        match dtype {
            DType::F16 => out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes()),
            DType::BF16 => out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes()),
            DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
        }
    }
    out
}

#[test]
#[ignore = "requires two visible CUDA devices and libnccl.so.2"]
fn hardware_two_gpu_nccl_all_reduce_dtypes_ops_and_reversed_order() {
    let cuda = CudaBackend::load().unwrap();
    assert!(cuda.device_count() >= 2);
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    assert!(cuda.caps(d0).unwrap().supports(Capability::Nccl));
    let ver = cuda.rt.nccl_version();
    eprintln!("NCCL version on hardware: {ver}");
    assert!(ver >= 21000);

    // Exact binary-representable values in F16, BF16, and F32.
    let r0_vals: Vec<f32> = [1.5, -2.0, 4.25, 0.5, -3.5, 8.0, 0.0, 2.25]
        .into_iter()
        .cycle()
        .take(256)
        .collect();
    let r1_vals: Vec<f32> = [2.5, 3.0, -1.25, -0.5, -1.5, -4.0, 0.0, 1.75]
        .into_iter()
        .cycle()
        .take(256)
        .collect();
    let count = NonZeroUsize::new(r0_vals.len()).unwrap();

    for order in [[d0, d1], [d1, d0]] {
        cuda.rt.raw_set_device(order[1].index as i32).unwrap();
        let mut group = cuda.nccl_group(&order).unwrap();
        assert_eq!(cuda.current_device().unwrap(), order[1]);

        let s0 = cuda.stream(order[0]).unwrap();
        let s1 = cuda.stream(order[1]).unwrap();
        let max_bytes = NonZeroUsize::new(r0_vals.len() * 4).unwrap();
        let b0 = cuda.alloc(order[0], max_bytes).unwrap();
        let b1 = cuda.alloc(order[1], max_bytes).unwrap();

        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let byte_len = count.get() * dtype.elem_bytes();
            let nz_bytes = NonZeroUsize::new(byte_len).unwrap();
            for op in [ReduceOp::Sum, ReduceOp::Max] {
                let mut h0 = encode_values(&r0_vals, dtype);
                let mut h1 = encode_values(&r1_vals, dtype);
                let exp_vals: Vec<f32> = r0_vals
                    .iter()
                    .zip(&r1_vals)
                    .map(|(&a, &b)| match op {
                        ReduceOp::Sum => a + b,
                        ReduceOp::Max => a.max(b),
                    })
                    .collect();
                let expected = encode_values(&exp_vals, dtype);

                let mut reg0 = unsafe {
                    cuda.register_host(
                        order[0],
                        NonNull::new(h0.as_mut_ptr()).unwrap(),
                        nz_bytes,
                        HostMode::Writable,
                    )
                }
                .unwrap();
                let mut reg1 = unsafe {
                    cuda.register_host(
                        order[1],
                        NonNull::new(h1.as_mut_ptr()).unwrap(),
                        nz_bytes,
                        HostMode::Writable,
                    )
                }
                .unwrap();

                let sub0 = b0.view().sub(0..byte_len).unwrap();
                let sub1 = b1.view().sub(0..byte_len).unwrap();
                unsafe {
                    reg0.copy(s0.as_ref(), 0..byte_len, sub0, Direction::H2D)
                        .unwrap();
                    reg1.copy(s1.as_ref(), 0..byte_len, sub1, Direction::H2D)
                        .unwrap();
                }

                let ranks = [
                    RankIo {
                        stream: s0.as_ref(),
                        buffer: sub0,
                    },
                    RankIo {
                        stream: s1.as_ref(),
                        buffer: sub1,
                    },
                ];
                unsafe { group.all_reduce(&ranks, count, dtype, op) }.unwrap();
                assert_eq!(cuda.current_device().unwrap(), order[1]);

                let deadline = Instant::now() + Duration::from_secs(30);
                while !group.poll().unwrap() {
                    if Instant::now() > deadline {
                        let _ = group.abort();
                        panic!("NCCL all_reduce timed out for {dtype:?} {op:?}");
                    }
                    thread::sleep(Duration::from_millis(1));
                }

                h0.fill(0);
                h1.fill(0);
                unsafe {
                    reg0.copy(s0.as_ref(), 0..byte_len, sub0, Direction::D2H)
                        .unwrap();
                    reg1.copy(s1.as_ref(), 0..byte_len, sub1, Direction::D2H)
                        .unwrap();
                }
                s0.as_ref().drain().unwrap();
                s1.as_ref().drain().unwrap();
                unsafe {
                    reg0.close().unwrap();
                    reg1.close().unwrap();
                }

                assert_eq!(
                    h0, expected,
                    "rank 0 mismatch for {order:?} {dtype:?} {op:?}"
                );
                assert_eq!(
                    h1, expected,
                    "rank 1 mismatch for {order:?} {dtype:?} {op:?}"
                );
            }
        }

        group.close().unwrap();
        assert_eq!(cuda.current_device().unwrap(), order[1]);
        s0.close().unwrap();
        s1.close().unwrap();
        unsafe {
            b0.close().unwrap();
            b1.close().unwrap();
        }
    }
}
