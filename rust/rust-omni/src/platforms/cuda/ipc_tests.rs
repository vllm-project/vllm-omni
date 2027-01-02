// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::env;
use std::ffi::{c_int, c_void};
use std::io::{Read, Write};
use std::num::NonZeroUsize;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use super::ipc::ipc_page_bytes;
use super::stream_tests::block_stream;
use super::tests::{Call, fake_backend, fake_core_api, fake_optional_apis, with_fake};
use super::{CopySpan, CudaBackend, CudaRuntime, EventHandle, Handle, LibMissing, MemHandle};
use crate::platforms::{Capability, DeviceBackend, DeviceError, DeviceId};

#[test]
fn ipc_abi_overflow_peer_704_and_unacked_drop_safety() {
    assert_eq!((size_of::<MemHandle>(), align_of::<MemHandle>()), (64, 1));
    assert_eq!(
        (size_of::<EventHandle>(), align_of::<EventHandle>()),
        (64, 1)
    );
    assert_eq!(ipc_page_bytes(NonZeroUsize::MIN).unwrap().get(), 2_097_152);
    assert!(matches!(
        ipc_page_bytes(NonZeroUsize::MAX),
        Err(DeviceError::InvalidRange(_))
    ));

    let b = fake_backend();
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    let caps = b.caps(d0).unwrap();
    assert!(caps.supports(Capability::IpcMemory) && caps.supports(Capability::IpcEvent));

    // enable_peer: 704 accepted ONLY when last_error is 0 or 704.
    b.enable_peer(d0, d0).unwrap();
    assert!(b.enable_peer(d0, DeviceId::cuda(9)).is_err());
    for (rc, last, ok) in [
        (0, 0, true),
        (704, 0, true),
        (704, 704, true),
        (704, 700, false),
        (217, 217, false),
    ] {
        with_fake(|s| {
            s.enable_peer_rc = rc;
            s.last_errs.clear();
            s.last_errs.push_back(last);
        });
        let res = b.enable_peer(d0, d1);
        if ok {
            res.unwrap();
        } else if rc == 704 {
            assert!(matches!(
                res,
                Err(DeviceError::Cuda {
                    code: 704,
                    last: Some(700),
                    ..
                })
            ));
        } else {
            assert!(matches!(
                res,
                Err(DeviceError::Cuda {
                    code: 217,
                    last: None,
                    ..
                })
            ));
        }
    }
    with_fake(|s| s.enable_peer_rc = 0);

    // Unexported IpcBuffer frees on drop; exported IpcBuffer suppresses drop cudaFree!
    let unexported = b.ipc_buffer(d0, NonZeroUsize::MIN).unwrap();
    assert_eq!(with_fake(|s| s.memsets.len()), 1);
    drop(unexported);
    assert_eq!(with_fake(|s| s.frees.len()), 1);

    let mut exported = b.ipc_buffer(d0, NonZeroUsize::MIN).unwrap();
    let mh = exported.export().unwrap();
    drop(exported);
    assert_eq!(with_fake(|s| s.frees.len()), 1); // NO cudaFree on dropped exported buffer!

    // Exported IpcBuffer explicitly closed frees exactly once.
    let mut exp2 = b.ipc_buffer(d0, NonZeroUsize::MIN).unwrap();
    let _ = exp2.export().unwrap();
    unsafe { exp2.close() }.unwrap();
    assert_eq!(with_fake(|s| s.frees.len()), 2);

    // Mapping: partial open failure, dropped Mapping never closes/frees, close uses cudaIpcCloseMemHandle ONLY.
    with_fake(|s| s.ipc_open_mem_null = true);
    assert!(matches!(
        unsafe { b.open_ipc(d1, mh, NonZeroUsize::MIN) },
        Err(DeviceError::InvalidHandle(_))
    ));
    with_fake(|s| {
        s.ipc_open_mem_null = false;
        s.ipc_open_mem_rc = 217;
    });
    assert!(matches!(
        unsafe { b.open_ipc(d1, mh, NonZeroUsize::MIN) },
        Err(DeviceError::Cuda {
            op: "cudaIpcOpenMemHandle",
            code: 217,
            ..
        })
    ));
    with_fake(|s| s.ipc_open_mem_rc = 0);
    let m_drop = unsafe { b.open_ipc(d1, mh, NonZeroUsize::new(4096).unwrap()) }.unwrap();
    drop(m_drop);
    assert_eq!(
        (
            with_fake(|s| s.ipc_closes.len()),
            with_fake(|s| s.frees.len())
        ),
        (0, 2)
    );
    let m_close = unsafe { b.open_ipc(d1, mh, NonZeroUsize::new(4096).unwrap()) }.unwrap();
    assert_eq!(
        (m_close.device(), m_close.bytes(), m_close.view().bytes()),
        (d1, 4096, 4096)
    );
    unsafe { m_close.close() }.unwrap();
    assert_eq!(
        (
            with_fake(|s| s.ipc_closes.len()),
            with_fake(|s| s.frees.len())
        ),
        (1, 2)
    );

    // ProducerEvent & ReaderEvent: exported/imported drop suppresses destroy; explicit close destroys once.
    with_fake(|s| s.calls.clear());
    let mut pe = b.ipc_event(d0).unwrap();
    let eh = pe.export().unwrap();
    drop(pe);
    assert_eq!(
        with_fake(|s| s.calls.iter().filter(|&&c| c == Call::DelEvent).count()),
        0
    );
    let mut pe2 = b.ipc_event(d0).unwrap();
    let _ = pe2.export().unwrap();
    unsafe { pe2.close() }.unwrap();
    assert_eq!(
        with_fake(|s| s.calls.iter().filter(|&&c| c == Call::DelEvent).count()),
        1
    );

    with_fake(|s| s.ipc_open_ev_null = true);
    assert!(matches!(
        unsafe { b.open_event(d1, eh) },
        Err(DeviceError::InvalidHandle(_))
    ));
    with_fake(|s| s.ipc_open_ev_null = false);
    let re_drop = unsafe { b.open_event(d1, eh) }.unwrap();
    drop(re_drop);
    assert_eq!(
        with_fake(|s| s.calls.iter().filter(|&&c| c == Call::DelEvent).count()),
        1
    );
    let re_close = unsafe { b.open_event(d1, eh) }.unwrap();
    let s1 = b.stream(d1).unwrap();
    unsafe { re_close.wait(s1.as_ref()) }.unwrap();
    unsafe { re_close.close() }.unwrap();
    assert_eq!(
        with_fake(|s| s.calls.iter().filter(|&&c| c == Call::DelEvent).count()),
        2
    );
    s1.close().unwrap();

    // Export succeeds but restore fails -> still disarms inner DeviceBuffer (no cudaFree on drop!).
    let b_rest = fake_backend();
    let mut exp_rest = b_rest.ipc_buffer(d1, NonZeroUsize::MIN).unwrap();
    with_fake(|s| {
        s.frees.clear();
        s.set_rcs.extend([0, 202]);
    });
    assert!(matches!(
        exp_rest.export(),
        Err(DeviceError::Cuda { code: 202, .. })
    ));
    drop(exp_rest);
    assert!(with_fake(|s| s.frees.is_empty()) && b_rest.rt.is_poisoned());

    // Missing optional IPC symbols do not block streams/D2D and clear IPC capabilities.
    let miss = || {
        LibMissing::from_err(DeviceError::Library {
            lib: "libcudart".into(),
            symbol: Some("cudaIpcGetMemHandle".into()),
            detail: "missing".into(),
        })
    };
    let mut opt = fake_optional_apis();
    opt.ipc_mem = Err(miss());
    opt.ipc_event = Err(miss());
    let rt_no_ipc = CudaRuntime::from_api(fake_core_api(), opt, None).unwrap();
    let b_no_ipc = CudaBackend::from_runtime(rt_no_ipc);
    let c = b_no_ipc.caps(d0).unwrap();
    assert!(c.supports(Capability::Streams) && c.supports(Capability::D2d));
    assert!(!c.supports(Capability::IpcMemory) && !c.supports(Capability::IpcEvent));
    assert!(matches!(
        b_no_ipc.ipc_buffer(d0, NonZeroUsize::MIN),
        Err(DeviceError::Library { .. })
    ));
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn recv<const N: usize>(s: &mut UnixStream) -> [u8; N] {
    let mut buf = [0u8; N];
    s.read_exact(&mut buf).unwrap();
    buf
}

fn run_producer_rounds(
    cuda: &CudaBackend,
    dev: DeviceId,
    s: &mut UnixStream,
    vals: &[u8],
    expect_ack: bool,
) {
    type Memset = unsafe extern "C" fn(Handle, c_int, usize, Handle) -> c_int;
    cuda.rt.raw_set_device(dev.index as c_int).unwrap();
    let memset: Memset = unsafe {
        cuda.rt
            ._libs
            .as_ref()
            .unwrap()
            .0
            .load_fn(c"cudaMemsetAsync")
            .unwrap()
    };
    let stream = cuda.stream(dev).unwrap();
    let mut buf = cuda.ipc_buffer(dev, NonZeroUsize::MIN).unwrap();
    let mut ev = cuda.ipc_event(dev).unwrap();
    s.write_all(&buf.export().unwrap().0).unwrap();
    s.write_all(&ev.export().unwrap().0).unwrap();

    if !expect_ack {
        // Crash case: wait for child EOF without ACK, then drop WITHOUT calling close().
        let mut tmp = [0u8; 1];
        assert_eq!(s.read(&mut tmp).unwrap(), 0);
        drop(ev);
        drop(buf);
        stream.close().unwrap();
        return;
    }

    for &v in vals {
        assert_eq!(&recv::<1>(s), b"R");
        let release = block_stream(stream.as_ref());
        assert_eq!(
            unsafe {
                memset(
                    buf.view().as_ptr().as_ptr().cast(),
                    v.into(),
                    4096,
                    stream.as_ref().raw().as_ptr(),
                )
            },
            0
        );
        ev.record(stream.as_ref()).unwrap();
        s.write_all(&[v]).unwrap();
        assert_eq!(&recv::<1>(s), b"B");
        assert!(!release.0.timed_out.load(Ordering::Acquire));
        drop(release);
        stream.as_ref().drain().unwrap();
        assert_eq!(&recv::<1>(s), b"A"); // delayed ACK after reader drains
    }
    assert_eq!(&recv::<1>(s), b"C");
    unsafe { ev.close() }.unwrap();
    unsafe { buf.close() }.unwrap();
    stream.close().unwrap();
    s.write_all(b"C").unwrap();
}

fn run_reader_rounds(cuda: &CudaBackend, dev: DeviceId, s: &mut UnixStream, vals: &[u8]) {
    type SyncCopy = unsafe extern "C" fn(Handle, *const c_void, usize, c_int) -> c_int;
    cuda.rt.raw_set_device(dev.index as c_int).unwrap();
    let copy: SyncCopy = unsafe {
        cuda.rt
            ._libs
            .as_ref()
            .unwrap()
            .0
            .load_fn(c"cudaMemcpy")
            .unwrap()
    };
    let mh = MemHandle(recv(s));
    let eh = EventHandle(recv(s));
    let mapping = unsafe { cuda.open_ipc(dev, mh, NonZeroUsize::new(2 << 20).unwrap()) }.unwrap();
    let ev = unsafe { cuda.open_event(dev, eh) }.unwrap();
    let local = cuda.alloc(dev, NonZeroUsize::new(4096).unwrap()).unwrap();
    let stream = cuda.stream(dev).unwrap();
    let control = cuda.stream(dev).unwrap();
    let mut done = cuda.event(dev).unwrap();

    for &v in vals {
        s.write_all(b"R").unwrap();
        assert_eq!(recv::<1>(s), [v]);
        unsafe { ev.wait(stream.as_ref()) }.unwrap();
        let span = CopySpan {
            src: mapping.view(),
            src_offset: 0,
            dst_offset: 0,
            bytes: 4096,
        };
        assert_eq!(
            unsafe { stream.as_ref().copy_d2d(local.view(), &[span]) }.unwrap(),
            1
        );
        done.record(stream.as_ref()).unwrap();

        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(30) {
            control.as_ref().drain().unwrap();
            assert!(!done.query().unwrap(), "reader bypassed IPC wait");
        }
        s.write_all(b"B").unwrap();
        stream.as_ref().drain().unwrap();
        let mut out = [0u8; 4096];
        assert_eq!(
            unsafe {
                copy(
                    out.as_mut_ptr().cast(),
                    local.view().as_ptr().as_ptr().cast(),
                    4096,
                    2,
                )
            },
            0
        );
        assert!(out.iter().all(|&b| b == v));
        // Deliberately delay ACK slightly to confirm producer waits for ACK before next generation.
        thread::sleep(Duration::from_millis(15));
        s.write_all(b"A").unwrap();
    }

    done.close().unwrap();
    control.close().unwrap();
    stream.close().unwrap();
    unsafe { local.close() }.unwrap();
    unsafe { ev.close() }.unwrap();
    unsafe { mapping.close() }.unwrap();
    s.write_all(b"C").unwrap();
    assert_eq!(&recv::<1>(s), b"C");
}

#[test]
#[ignore = "requires two visible CUDA devices with peer access"]
fn hardware_two_process_two_gpu_ipc_bidirectional_generations_and_crash() {
    let cuda = CudaBackend::load().unwrap();
    let vals = [0x5Au8, 0xA5];
    if let Ok(mode) = env::var("OMNI_IPC_CHILD") {
        let fd = std::io::stdin().as_fd().try_clone_to_owned().unwrap();
        let mut s = UnixStream::from(fd);
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        match mode.as_str() {
            "read_gpu1" => run_reader_rounds(&cuda, DeviceId::cuda(1), &mut s, &vals),
            "prod_gpu1" => run_producer_rounds(&cuda, DeviceId::cuda(1), &mut s, &vals, true),
            "crash_gpu1" => {
                let mh = MemHandle(recv(&mut s));
                let eh = EventHandle(recv(&mut s));
                let _m = unsafe {
                    cuda.open_ipc(DeviceId::cuda(1), mh, NonZeroUsize::new(2 << 20).unwrap())
                }
                .unwrap();
                let _e = unsafe { cuda.open_event(DeviceId::cuda(1), eh) }.unwrap();
                std::process::exit(42);
            }
            other => panic!("unknown child mode {other}"),
        }
        return;
    }

    assert!(cuda.device_count() >= 2);
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    cuda.enable_peer(d0, d1).unwrap();
    cuda.enable_peer(d0, d1).unwrap(); // idempotent 704
    cuda.enable_peer(d1, d0).unwrap();

    let spawn = |mode: &str| {
        let (p, c) = UnixStream::pair().unwrap();
        p.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let child = Command::new(env::current_exe().unwrap())
            .args(["--ignored", "--exact", thread::current().name().unwrap()])
            .env("OMNI_IPC_CHILD", mode)
            .stdin(Stdio::from(OwnedFd::from(c)))
            .spawn()
            .unwrap();
        (p, ChildGuard(child))
    };

    // 1. Direction 0 -> 1 (2 generations + delayed ACK).
    let (mut s, mut ch) = spawn("read_gpu1");
    run_producer_rounds(&cuda, d0, &mut s, &vals, true);
    assert!(ch.0.wait().unwrap().success());

    // 2. Reverse direction 1 -> 0 (2 generations + delayed ACK).
    let (mut s, mut ch) = spawn("prod_gpu1");
    run_reader_rounds(&cuda, d0, &mut s, &vals);
    assert!(ch.0.wait().unwrap().success());

    // 3. Reader crash without ACK -> producer drops exported resources cleanly (no double-free).
    let (mut s, mut ch) = spawn("crash_gpu1");
    run_producer_rounds(&cuda, d0, &mut s, &vals, false);
    assert_eq!(ch.0.wait().unwrap().code(), Some(42));
}
