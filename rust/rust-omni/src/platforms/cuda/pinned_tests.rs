// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::CString;
use std::num::NonZeroUsize;
use std::ptr::NonNull;

use super::tests::{fake_backend, fake_core_api, fake_optional_apis, fake_runtime, with_fake};
use super::{CudaBackend, CudaRuntime, Direction, HostMode, LibMissing};
use crate::platforms::memory::DeviceSlice;
use crate::platforms::{Capability, DeviceBackend, DeviceError, DeviceId};

fn dev_slice(dev: DeviceId, addr: usize, bytes: usize) -> DeviceSlice<'static> {
    unsafe { DeviceSlice::from_raw(dev, NonNull::new(addr as *mut u8).unwrap(), bytes) }.unwrap()
}

#[test]
fn pinned_attrs_modes_bounds_last_page_and_unregister_state() {
    let b = fake_backend();
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    let caps = b.caps(d0).unwrap();
    assert!(caps.supports(Capability::HostRegister) && caps.supports(Capability::ReadOnlyHost));

    // Read-only registration uses flag 0x08, exact range, allows H2D, rejects D2H.
    let base = NonNull::new(0x10_0123usize as *mut u8).unwrap();
    let bytes = NonZeroUsize::new(4096 + 37).unwrap();
    let s0 = b.stream(d0).unwrap();
    let s1 = b.stream(d1).unwrap();
    let gpu0 = dev_slice(d0, 0x20_0000, 4096 + 37);
    let gpu1 = dev_slice(d1, 0x30_0000, 4096 + 37);

    let mut ro = unsafe { b.register_host(d0, base, bytes, HostMode::ReadOnly) }.unwrap();
    assert_eq!(
        (
            ro.device(),
            ro.base(),
            ro.bytes(),
            ro.mode(),
            ro.is_registered()
        ),
        (d0, base, 4096 + 37, HostMode::ReadOnly, true)
    );
    assert_eq!(
        with_fake(|s| s.host_regs.clone()),
        vec![(0x10_0123, 4133, 0x08)]
    );

    // D2H rejected on ReadOnly without touching CUDA or poisoning.
    assert!(matches!(
        unsafe { ro.copy(s0.as_ref(), 0..4133, gpu0, Direction::D2H) },
        Err(DeviceError::InvalidState(_))
    ));
    assert!(with_fake(|s| s.copies.is_empty()) && !b.rt.is_poisoned());

    // Exact last byte on trailing partial page succeeds via H2D.
    let last_gpu = dev_slice(d0, 0x20_1000, 1);
    unsafe { ro.copy(s0.as_ref(), 4132..4133, last_gpu, Direction::H2D) }.unwrap();
    assert_eq!(
        with_fake(|s| s.copies.clone()),
        vec![(0x20_1000, 0x10_0123 + 4132, 1, 1)]
    );
    with_fake(|s| s.copies.clear());

    // Out-of-bounds, length mismatch, empty copy, wrong device on non-portable.
    assert!(matches!(
        unsafe {
            ro.copy(
                s0.as_ref(),
                4132..4134,
                dev_slice(d0, 0x20_1000, 2),
                Direction::H2D,
            )
        },
        Err(DeviceError::InvalidRange(_))
    ));
    assert!(matches!(
        unsafe {
            ro.copy(
                s0.as_ref(),
                0..16,
                dev_slice(d0, 0x20_1000, 8),
                Direction::H2D,
            )
        },
        Err(DeviceError::InvalidRange(_))
    ));
    assert!(matches!(
        unsafe { ro.copy(s1.as_ref(), 0..4133, gpu1, Direction::H2D) },
        Err(DeviceError::DeviceMismatch { .. })
    ));
    unsafe {
        ro.copy(
            s0.as_ref(),
            4133..4133,
            dev_slice(d0, 0x20_1000, 0),
            Direction::H2D,
        )
    }
    .unwrap();
    assert!(with_fake(|s| s.copies.is_empty()));

    // Overflow on register_host rejected before CUDA call.
    let hi = NonNull::new((usize::MAX - 8) as *mut u8).unwrap();
    assert!(matches!(
        unsafe { b.register_host(d0, hi, NonZeroUsize::new(16).unwrap(), HostMode::Writable) },
        Err(DeviceError::InvalidRange(_))
    ));

    // Close succeeds once; second close returns InvalidState and NEVER double-unregisters.
    unsafe { ro.close() }.unwrap();
    assert!(!ro.is_registered());
    assert_eq!(with_fake(|s| s.host_unregs.len()), 1);
    assert!(matches!(
        unsafe { ro.close() },
        Err(DeviceError::InvalidState(_))
    ));
    assert_eq!(with_fake(|s| s.host_unregs.len()), 1);
    assert!(matches!(
        unsafe { ro.copy(s0.as_ref(), 0..1, last_gpu, Direction::H2D) },
        Err(DeviceError::InvalidState(_))
    ));

    // PortableWritable uses flag 0x01, works on d0 and d1, still rejects stream/gpu mismatch.
    let mut port = unsafe { b.register_host(d0, base, bytes, HostMode::PortableWritable) }.unwrap();
    assert_eq!(
        with_fake(|s| s.host_regs.last().copied()),
        Some((0x10_0123, 4133, 0x01))
    );
    assert!(matches!(
        unsafe { port.copy(s1.as_ref(), 0..4133, gpu0, Direction::D2H) },
        Err(DeviceError::DeviceMismatch { .. })
    ));
    unsafe {
        port.copy(
            s1.as_ref(),
            0..16,
            dev_slice(d1, 0x30_0000, 16),
            Direction::D2H,
        )
    }
    .unwrap();
    assert_eq!(
        with_fake(|s| s.copies.clone()),
        vec![(0x10_0123, 0x30_0000, 16, 2)]
    );

    // Unregister failure keeps registration non-active (copy blocked) and allows explicit retry!
    with_fake(|s| {
        s.host_unregs.clear();
        s.host_unreg_rcs.extend([700, 0]);
    });
    assert!(matches!(
        unsafe { port.close() },
        Err(DeviceError::Cuda {
            op: "cudaHostUnregister",
            code: 700,
            ..
        })
    ));
    assert!(port.is_registered());
    assert!(matches!(
        unsafe { port.copy(s0.as_ref(), 0..1, last_gpu, Direction::H2D) },
        Err(DeviceError::InvalidState(_))
    ));
    // Explicit retry after drain succeeds.
    unsafe { port.close() }.unwrap();
    assert!(!port.is_registered() && with_fake(|s| s.host_unregs.len()) == 2);

    // Unregister succeeds then restore fails -> marked closed, NO second unregister!
    let b_rest = fake_backend();
    let mut wr = unsafe { b_rest.register_host(d1, base, bytes, HostMode::Writable) }.unwrap();
    assert_eq!(
        with_fake(|s| s.host_regs.last().copied()),
        Some((0x10_0123, 4133, 0))
    );
    with_fake(|s| {
        s.host_unregs.clear();
        s.set_rcs.extend([0, 202]);
    });
    assert!(matches!(
        unsafe { wr.close() },
        Err(DeviceError::Cuda {
            op: "cudaSetDevice",
            code: 202,
            ..
        })
    ));
    assert!(!wr.is_registered() && b_rest.rt.is_poisoned());
    assert!(matches!(
        unsafe { wr.close() },
        Err(DeviceError::InvalidState(_))
    ));
    assert_eq!(with_fake(|s| s.host_unregs.len()), 1);

    // Drop without close does NOT call cudaHostUnregister.
    let b_drop = fake_backend();
    let w_drop = unsafe { b_drop.register_host(d0, base, bytes, HostMode::Writable) }.unwrap();
    with_fake(|s| s.host_unregs.clear());
    drop(w_drop);
    assert!(with_fake(|s| s.host_unregs.is_empty()));

    // Missing attr 113 (val == 0 and error rc == 1) clears ReadOnlyHost and rejects ReadOnly.
    for (rc, val) in [(0, 0), (1, 1)] {
        let _ = fake_backend();
        with_fake(|s| {
            s.ro_attr_rc = rc;
            s.ro_attr_val = val;
        });
        let b_no_ro = CudaBackend::from_runtime(fake_runtime().unwrap());
        let c = b_no_ro.caps(d0).unwrap();
        assert!(c.supports(Capability::HostRegister) && !c.supports(Capability::ReadOnlyHost));
        assert!(matches!(
            unsafe { b_no_ro.register_host(d0, base, bytes, HostMode::ReadOnly) },
            Err(DeviceError::Unsupported {
                device: Some(d),
                cap: Some(Capability::ReadOnlyHost),
            }) if d == d0
        ));
    }

    // Missing pinned symbols clear HostRegister/ReadOnlyHost without blocking streams.
    let _ = fake_backend();
    let mut opt = fake_optional_apis();
    opt.pinned = Err(LibMissing::from_err(DeviceError::Library {
        lib: "libcudart".into(),
        symbol: Some("cudaHostRegister".into()),
        detail: "missing".into(),
    }));
    let b_no_pin =
        CudaBackend::from_runtime(CudaRuntime::from_api(fake_core_api(), opt, None).unwrap());
    let c = b_no_pin.caps(d0).unwrap();
    assert!(c.supports(Capability::Streams) && !c.supports(Capability::HostRegister));
    assert!(matches!(
        unsafe { b_no_pin.register_host(d0, base, bytes, HostMode::Writable) },
        Err(DeviceError::Library { .. })
    ));

    s0.close().unwrap();
    s1.close().unwrap();
}

struct MmapGuard {
    ptr: NonNull<u8>,
    len: usize,
}
impl Drop for MmapGuard {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

struct ShmGuard(CString);
impl Drop for ShmGuard {
    fn drop(&mut self) {
        unsafe {
            libc::shm_unlink(self.0.as_ptr());
        }
    }
}

#[test]
#[ignore = "requires CUDA device with read-only host registration support"]
fn hardware_readonly_mmap_h2d_exact_last_page() {
    let cuda = CudaBackend::load().unwrap();
    let d0 = DeviceId::cuda(0);
    assert!(cuda.caps(d0).unwrap().supports(Capability::HostRegister));
    assert!(cuda.caps(d0).unwrap().supports(Capability::ReadOnlyHost));

    let len = 4096 + 37;
    let payload: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
    let path = CString::new(format!("/tmp/omni_ro_mmap_{}.bin", std::process::id())).unwrap();
    let fd = unsafe {
        libc::open(
            path.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_TRUNC,
            0o600,
        )
    };
    assert!(fd >= 0);
    unsafe {
        libc::unlink(path.as_ptr());
    }
    let written = unsafe { libc::write(fd, payload.as_ptr().cast(), len) };
    assert_eq!(written as usize, len);

    let mapped = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            fd,
            0,
        )
    };
    unsafe {
        libc::close(fd);
    }
    assert_ne!(mapped, libc::MAP_FAILED);
    let ro_map = MmapGuard {
        ptr: NonNull::new(mapped.cast::<u8>()).unwrap(),
        len,
    };

    let mut reg = unsafe {
        cuda.register_host(
            d0,
            ro_map.ptr,
            NonZeroUsize::new(len).unwrap(),
            HostMode::ReadOnly,
        )
    }
    .unwrap();
    let stream = cuda.stream(d0).unwrap();
    let gpu = cuda.alloc(d0, NonZeroUsize::new(len).unwrap()).unwrap();

    // ReadOnly D2H must be rejected.
    assert!(matches!(
        unsafe { reg.copy(stream.as_ref(), 0..len, gpu.view(), Direction::D2H) },
        Err(DeviceError::InvalidState(_))
    ));

    // H2D copy including partial last page, then read back via writable registration.
    unsafe { reg.copy(stream.as_ref(), 0..len, gpu.view(), Direction::H2D) }.unwrap();
    let mut readback = vec![0u8; len];
    let mut rb_reg = unsafe {
        cuda.register_host(
            d0,
            NonNull::new(readback.as_mut_ptr()).unwrap(),
            NonZeroUsize::new(len).unwrap(),
            HostMode::Writable,
        )
    }
    .unwrap();
    unsafe { rb_reg.copy(stream.as_ref(), 0..len, gpu.view(), Direction::D2H) }.unwrap();
    stream.as_ref().drain().unwrap();
    assert_eq!(readback, payload);

    unsafe { rb_reg.close() }.unwrap();
    unsafe { reg.close() }.unwrap();
    stream.close().unwrap();
    unsafe { gpu.close() }.unwrap();
}

#[test]
#[ignore = "requires CUDA device and POSIX /dev/shm"]
fn hardware_non_page_aligned_shm_bf16_bit_exact_d2h() {
    let cuda = CudaBackend::load().unwrap();
    let d0 = DeviceId::cuda(0);

    let shm_name = CString::new(format!("/omni_bf16_shm_{}", std::process::id())).unwrap();
    let _unlink = ShmGuard(shm_name.clone());
    let total = 8192usize;
    let fd = unsafe {
        libc::shm_open(
            shm_name.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_TRUNC,
            0o600,
        )
    };
    assert!(fd >= 0);
    assert_eq!(unsafe { libc::ftruncate(fd, total as libc::off_t) }, 0);
    let mapped = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    unsafe {
        libc::close(fd);
    }
    assert_ne!(mapped, libc::MAP_FAILED);
    let shm = MmapGuard {
        ptr: NonNull::new(mapped.cast::<u8>()).unwrap(),
        len: total,
    };

    // Fill SHM with distinct leading/trailing sentinels around a non-page-aligned subrange.
    let offset = 384usize;
    let bf16_count = 2113usize; // 4226 bytes (crosses page boundary, non-multiple of page size)
    let bytes = bf16_count * 2;
    let shm_slice = unsafe { std::slice::from_raw_parts_mut(shm.ptr.as_ptr(), total) };
    shm_slice[..offset].fill(0xDE);
    shm_slice[offset..offset + bytes].fill(0x00);
    shm_slice[offset + bytes..].fill(0xAD);

    // Construct exact BF16 bit patterns: normals, subnormals, -0.0, +/-inf, quiet NaN payloads.
    let special: [u16; 8] = [
        0x0000, 0x8000, 0x0001, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7FC1,
    ];
    let mut src_bytes = vec![0u8; bytes];
    for i in 0..bf16_count {
        let bits = if i < special.len() {
            special[i]
        } else {
            ((i as u16).wrapping_mul(257)).wrapping_add(0x1357)
        };
        src_bytes[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
    }

    let gpu = cuda.alloc(d0, NonZeroUsize::new(bytes).unwrap()).unwrap();
    let stream = cuda.stream(d0).unwrap();
    let mut src_reg = unsafe {
        cuda.register_host(
            d0,
            NonNull::new(src_bytes.as_mut_ptr()).unwrap(),
            NonZeroUsize::new(bytes).unwrap(),
            HostMode::Writable,
        )
    }
    .unwrap();
    let shm_sub = NonNull::new(unsafe { shm.ptr.as_ptr().add(offset) }).unwrap();
    let mut shm_reg = unsafe {
        cuda.register_host(
            d0,
            shm_sub,
            NonZeroUsize::new(bytes).unwrap(),
            HostMode::Writable,
        )
    }
    .unwrap();

    unsafe { src_reg.copy(stream.as_ref(), 0..bytes, gpu.view(), Direction::H2D) }.unwrap();
    unsafe { shm_reg.copy(stream.as_ref(), 0..bytes, gpu.view(), Direction::D2H) }.unwrap();
    stream.as_ref().drain().unwrap();

    unsafe { shm_reg.close() }.unwrap();
    unsafe { src_reg.close() }.unwrap();
    stream.close().unwrap();
    unsafe { gpu.close() }.unwrap();

    assert!(shm_slice[..offset].iter().all(|&b| b == 0xDE));
    assert_eq!(&shm_slice[offset..offset + bytes], &src_bytes[..]);
    assert!(shm_slice[offset + bytes..].iter().all(|&b| b == 0xAD));
}

#[test]
#[ignore = "requires two visible CUDA devices"]
fn hardware_portable_two_gpu_multi_stream_drain_and_unregister() {
    let cuda = CudaBackend::load().unwrap();
    assert!(cuda.device_count() >= 2);
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));

    let total = 16384usize;
    let mapped = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(mapped, libc::MAP_FAILED);
    let host = MmapGuard {
        ptr: NonNull::new(mapped.cast::<u8>()).unwrap(),
        len: total,
    };
    let buf = unsafe { std::slice::from_raw_parts_mut(host.ptr.as_ptr(), total) };
    for i in 0..4096 {
        buf[i] = (i.wrapping_mul(3) & 0xff) as u8;
        buf[4096 + i] = (i.wrapping_mul(7).wrapping_add(11) & 0xff) as u8;
    }

    let mut reg = unsafe {
        cuda.register_host(
            d0,
            host.ptr,
            NonZeroUsize::new(total).unwrap(),
            HostMode::PortableWritable,
        )
    }
    .unwrap();
    let (s0, s1) = (cuda.stream(d0).unwrap(), cuda.stream(d1).unwrap());
    let (b0, b1) = (
        cuda.alloc(d0, NonZeroUsize::new(4096).unwrap()).unwrap(),
        cuda.alloc(d1, NonZeroUsize::new(4096).unwrap()).unwrap(),
    );

    // Stream and GPU slice must still match device even for PortableWritable.
    assert!(matches!(
        unsafe { reg.copy(s0.as_ref(), 0..4096, b1.view(), Direction::H2D) },
        Err(DeviceError::DeviceMismatch { .. })
    ));

    cuda.rt.raw_set_device(1).unwrap();
    unsafe {
        reg.copy(s0.as_ref(), 0..4096, b0.view(), Direction::H2D)
            .unwrap();
        reg.copy(s1.as_ref(), 4096..8192, b1.view(), Direction::H2D)
            .unwrap();
        reg.copy(s0.as_ref(), 8192..12288, b0.view(), Direction::D2H)
            .unwrap();
        reg.copy(s1.as_ref(), 12288..16384, b1.view(), Direction::D2H)
            .unwrap();
    }
    assert_eq!(cuda.current_device().unwrap(), d1);

    s0.as_ref().drain().unwrap();
    s1.as_ref().drain().unwrap();
    unsafe { reg.close() }.unwrap();
    assert!(matches!(
        unsafe { reg.close() },
        Err(DeviceError::InvalidState(_))
    ));
    assert_eq!(cuda.current_device().unwrap(), d1);
    assert_eq!(&buf[8192..12288], &buf[0..4096]);
    assert_eq!(&buf[12288..16384], &buf[4096..8192]);

    s0.close().unwrap();
    s1.close().unwrap();
    unsafe { b0.close() }.unwrap();
    unsafe { b1.close() }.unwrap();
}
