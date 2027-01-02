// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{c_int, c_void};
use std::num::NonZeroUsize;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;

use super::stream_tests::block_stream;
use super::tests::{fake_backend, with_fake};
use super::{CopySpan, CudaBackend, Handle};
use crate::platforms::memory::DeviceSlice;
use crate::platforms::{Capability, DeviceBackend, DeviceError, DeviceId};

fn slice(dev: DeviceId, addr: usize, bytes: usize) -> DeviceSlice<'static> {
    unsafe { DeviceSlice::from_raw(dev, NonNull::new(addr as *mut u8).unwrap(), bytes) }.unwrap()
}

fn span(src: DeviceSlice<'_>, src_offset: usize, dst_offset: usize, bytes: usize) -> CopySpan<'_> {
    CopySpan {
        src,
        src_offset,
        dst_offset,
        bytes,
    }
}

#[test]
fn copy_d2d_validation_coalescing_order_and_partial_poison() {
    let b = fake_backend();
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    assert!(b.caps(d0).unwrap().supports(Capability::D2d));
    let s0 = b.stream(d0).unwrap();

    // DeviceBuffer alloc/view/close single-free and drop free.
    let buf = b.alloc(d0, NonZeroUsize::new(64).unwrap()).unwrap();
    assert_eq!(
        (buf.device(), buf.bytes(), buf.view().bytes()),
        (d0, 64, 64)
    );
    unsafe { buf.close() }.unwrap();
    assert_eq!(with_fake(|s| s.frees.len()), 1);
    drop(b.alloc(d0, NonZeroUsize::new(32).unwrap()).unwrap());
    assert_eq!(with_fake(|s| s.frees.len()), 2);

    let src_a = slice(d0, 0x1000, 64);
    let src_b = slice(d0, 0x1040, 64); // adjacent in address space, distinct view!
    let dst = slice(d0, 0x2000, 64);

    // Invalid trailing span -> ZERO submissions and runtime remains healthy.
    let bad_tail = [span(src_a, 0, 0, 16), span(src_a, 60, 16, 16)];
    assert!(matches!(
        unsafe { s0.as_ref().copy_d2d(dst, &bad_tail) },
        Err(DeviceError::InvalidRange(_))
    ));
    assert!(with_fake(|s| s.copies.is_empty()) && !b.rt.is_poisoned());

    // Out-of-order overlap, overflow, invalid empty offset, src-dst alias, cross-device.
    let overlap = [span(src_a, 8, 8, 8), span(src_a, 0, 4, 8)];
    let overflow = [span(src_a, usize::MAX, 0, 1)];
    let bad_empty = [span(src_a, 65, 0, 0)];
    let self_alias = [span(dst, 0, 8, 16)];
    let raw_alias = [span(dst, 0, 16, 16), span(dst, 16, 32, 16)];
    let wrong_src = [span(slice(d1, 0x3000, 64), 0, 0, 8)];
    for batch in [
        &overlap[..],
        &overflow,
        &bad_empty,
        &self_alias,
        &raw_alias,
        &wrong_src,
    ] {
        assert!(unsafe { s0.as_ref().copy_d2d(dst, batch) }.is_err());
    }
    assert!(matches!(
        unsafe {
            s0.as_ref()
                .copy_d2d(slice(d1, 0x3000, 64), &[span(src_a, 0, 0, 8)])
        },
        Err(DeviceError::DeviceMismatch { .. })
    ));
    assert!(with_fake(|s| s.copies.is_empty()) && !b.rt.is_poisoned());

    // Disjoint sub-slices of same allocation are allowed.
    let sub_src = dst.sub(0..16).unwrap();
    let sub_dst = dst.sub(16..32).unwrap();
    assert_eq!(
        unsafe { s0.as_ref().copy_d2d(sub_dst, &[span(sub_src, 0, 0, 16)]) }.unwrap(),
        1
    );
    with_fake(|s| s.copies.clear());

    // Empty spans ignored -> 0 submissions without CUDA calls.
    assert_eq!(
        unsafe { s0.as_ref().copy_d2d(dst, &[span(src_a, 0, 0, 0)]) }.unwrap(),
        0
    );
    assert!(with_fake(|s| s.copies.is_empty()));

    // Coalesces contiguous same-source spans, preserves order, does NOT coalesce distinct views.
    let batch = [
        span(src_a, 16, 32, 8),
        span(src_a, 24, 40, 8), // coalesces with previous -> (0x1010 -> 0x2020, 16)
        span(src_a, 0, 0, 0),   // empty ignored
        span(src_a, 48, 0, 16), // out-of-order, kept in original position
        span(src_b, 0, 16, 16), // distinct view adjacent to src_a -> NOT coalesced
    ];
    assert_eq!(unsafe { s0.as_ref().copy_d2d(dst, &batch) }.unwrap(), 3);
    assert_eq!(
        with_fake(|s| s.copies.clone()),
        vec![
            (0x2020, 0x1010, 16, 3),
            (0x2000, 0x1030, 16, 3),
            (0x2010, 0x1040, 16, 3)
        ]
    );

    // Partial failure on op 0 poisons runtime even though submitted == 0.
    with_fake(|s| s.memcpy_rcs.extend([700]));
    let e0 = unsafe { s0.as_ref().copy_d2d(dst, &[span(src_a, 0, 0, 8)]) }.unwrap_err();
    assert!(matches!(e0, DeviceError::Partial { submitted: 0, .. }) && b.rt.is_poisoned());
    assert!(matches!(
        unsafe { s0.as_ref().copy_d2d(dst, &[span(src_a, 0, 0, 8)]) },
        Err(DeviceError::Poisoned)
    ));
    s0.close().unwrap();

    // Partial failure on op 1 + restore failure merges into Cleanup(restore, Partial, Cuda).
    let b2 = fake_backend();
    let s2 = b2.stream(d1).unwrap();
    let (sa1, dst1) = (slice(d1, 0x1000, 64), slice(d1, 0x2000, 64));
    with_fake(|s| {
        s.memcpy_rcs.extend([0, 719]);
        s.set_rcs.extend([0, 202]);
    });
    let two = [span(sa1, 0, 0, 8), span(sa1, 16, 16, 8)];
    let err = unsafe { s2.as_ref().copy_d2d(dst1, &two) }.unwrap_err();
    assert!(matches!(
        err,
        DeviceError::Cleanup { phase: "restore", primary, secondary }
            if matches!(*primary, DeviceError::Partial { submitted: 1, .. })
            && matches!(*secondary, DeviceError::Cuda { code: 202, .. })
    ));
    assert!(b2.rt.is_poisoned());
    s2.close().unwrap();
}

type SyncCopy = unsafe extern "C" fn(Handle, *const c_void, usize, c_int) -> c_int;
type MemsetAsync = unsafe extern "C" fn(Handle, c_int, usize, Handle) -> c_int;

#[test]
#[ignore = "requires two visible CUDA devices"]
fn hardware_d2d_sentinel_gaps_out_of_order_and_cross_stream() {
    let cuda = CudaBackend::load().unwrap();
    assert!(cuda.device_count() >= 2);
    let lib = &cuda.rt._libs.as_ref().unwrap().0;
    let copy: SyncCopy = unsafe { lib.load_fn(c"cudaMemcpy").unwrap() };
    let memset: MemsetAsync = unsafe { lib.load_fn(c"cudaMemsetAsync").unwrap() };
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));

    for dev in [d0, d1] {
        let other = if dev == d0 { d1 } else { d0 };
        cuda.rt.raw_set_device(dev.index as c_int).unwrap();
        let src = cuda.alloc(dev, NonZeroUsize::new(256).unwrap()).unwrap();
        let dst = cuda.alloc(dev, NonZeroUsize::new(256).unwrap()).unwrap();
        let (prod, cons) = (cuda.stream(dev).unwrap(), cuda.stream(dev).unwrap());
        let (mut ready, mut done) = (cuda.event(dev).unwrap(), cuda.event(dev).unwrap());

        let mut input = std::array::from_fn::<u8, 256, _>(|i| i as u8);
        let mut expected = [0xAAu8; 256];
        assert_eq!(
            unsafe {
                copy(
                    src.view().as_ptr().as_ptr().cast(),
                    input.as_ptr().cast(),
                    256,
                    1,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                copy(
                    dst.view().as_ptr().as_ptr().cast(),
                    expected.as_ptr().cast(),
                    256,
                    1,
                )
            },
            0
        );

        let release = block_stream(prod.as_ref());
        assert_eq!(
            unsafe {
                memset(
                    src.view().as_ptr().as_ptr().cast(),
                    0x55,
                    16,
                    prod.as_ref().raw().as_ptr(),
                )
            },
            0
        );
        input[..16].fill(0x55);
        ready.record(prod.as_ref()).unwrap();

        // Switch current device away to verify DeviceScope restores it.
        cuda.rt.raw_set_device(other.index as c_int).unwrap();
        cons.as_ref().wait(&ready).unwrap();
        let sv = src.view();
        let spans = [
            span(sv, 128, 160, 48), // out-of-order first
            span(sv, 0, 8, 16),     // contiguous pair -> coalesced
            span(sv, 16, 24, 24),
            span(sv, 0, 0, 0),    // empty ignored
            span(sv, 64, 80, 32), // leaves sentinel gaps [0..8), [48..80), [112..160), [208..256)
        ];
        assert_eq!(
            unsafe { cons.as_ref().copy_d2d(dst.view(), &spans) }.unwrap(),
            3
        );
        assert_eq!(cuda.current_device().unwrap(), other);
        done.record(cons.as_ref()).unwrap();
        assert!(!done.query().unwrap() && !release.0.timed_out.load(Ordering::Acquire));

        drop(release);
        cons.as_ref().drain().unwrap();
        assert!(done.query().unwrap() && cuda.current_device().unwrap() == other);

        cuda.rt.raw_set_device(dev.index as c_int).unwrap();
        let mut actual = [0u8; 256];
        assert_eq!(
            unsafe {
                copy(
                    actual.as_mut_ptr().cast(),
                    dst.view().as_ptr().as_ptr().cast(),
                    256,
                    2,
                )
            },
            0
        );
        expected[160..208].copy_from_slice(&input[128..176]);
        expected[8..48].copy_from_slice(&input[0..40]);
        expected[80..112].copy_from_slice(&input[64..96]);
        assert_eq!(actual, expected);

        done.close().unwrap();
        ready.close().unwrap();
        cons.close().unwrap();
        prod.close().unwrap();
        unsafe { dst.close() }.unwrap();
        unsafe { src.close() }.unwrap();
    }
}

#[test]
#[ignore = "requires two visible CUDA devices"]
fn hardware_d2d_borrowed_stream_writes_only_target_range() {
    let cuda = CudaBackend::load().unwrap();
    let lib = &cuda.rt._libs.as_ref().unwrap().0;
    let copy: SyncCopy = unsafe { lib.load_fn(c"cudaMemcpy").unwrap() };
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    cuda.rt.raw_set_device(1).unwrap();
    let src = cuda.alloc(d1, NonZeroUsize::new(128).unwrap()).unwrap();
    let dst = cuda.alloc(d1, NonZeroUsize::new(128).unwrap()).unwrap();
    let input = [0x3Cu8; 128];
    let mut expected = [0xCCu8; 128];
    assert_eq!(
        unsafe {
            copy(
                src.view().as_ptr().as_ptr().cast(),
                input.as_ptr().cast(),
                128,
                1,
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            copy(
                dst.view().as_ptr().as_ptr().cast(),
                expected.as_ptr().cast(),
                128,
                1,
            )
        },
        0
    );

    let owned = cuda.stream(d1).unwrap();
    let raw = owned.as_ref().raw().as_ptr();
    cuda.rt.raw_set_device(0).unwrap();
    unsafe {
        cuda.with_borrowed_stream(d1, raw, |st| {
            let target = dst.view().sub(32..80)?;
            assert_eq!(st.copy_d2d(target, &[span(src.view(), 16, 8, 24)])?, 1);
            st.drain()
        })
    }
    .unwrap();
    assert_eq!(cuda.current_device().unwrap(), d0);
    owned.as_ref().drain().unwrap();

    cuda.rt.raw_set_device(1).unwrap();
    let mut actual = [0u8; 128];
    assert_eq!(
        unsafe {
            copy(
                actual.as_mut_ptr().cast(),
                dst.view().as_ptr().as_ptr().cast(),
                128,
                2,
            )
        },
        0
    );
    expected[40..64].copy_from_slice(&input[16..40]);
    assert_eq!(actual, expected);

    owned.close().unwrap();
    unsafe { dst.close() }.unwrap();
    unsafe { src.close() }.unwrap();
}
