// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{c_int, c_uint, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use super::tests::{Call, fake_backend, fake_core_api, fake_d2d_api, with_fake};
use super::{CudaBackend, CudaRuntime, Handle, StreamRef};
use crate::platforms::{DeviceBackend, DeviceError, DeviceId};

#[test]
fn stream_event_lifecycle_errors_and_borrowed_rules() {
    let b = fake_backend();
    let other = CudaBackend::from_runtime(
        CudaRuntime::from_api(fake_core_api(), Ok(fake_d2d_api()), None).unwrap(),
    );
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    let (s0, s1) = (b.stream(d0).unwrap(), b.stream(d1).unwrap());
    let mut ev = b.event(d0).unwrap();

    assert!(ev.query().is_err() && ev.synchronize().is_err() && s1.as_ref().wait(&ev).is_err());
    assert!(matches!(
        ev.record(s1.as_ref()),
        Err(DeviceError::DeviceMismatch { .. })
    ));
    let os = other.stream(d0).unwrap();
    assert!(matches!(
        ev.record(os.as_ref()),
        Err(DeviceError::ForeignRuntime)
    ));

    ev.record(s0.as_ref()).unwrap();
    s1.as_ref().wait(&ev).unwrap();
    assert!(ev.query().unwrap());
    ev.synchronize().unwrap();

    for (last, ok) in [(0, true), (600, true), (700, false)] {
        with_fake(|s| {
            s.query_rc = 600;
            s.last_errs.clear();
            s.last_errs.push_back(last);
        });
        match ev.query() {
            Ok(ready) => assert!(ok && !ready),
            Err(DeviceError::Cuda {
                code: 600,
                last: Some(700),
                ..
            }) => assert!(!ok),
            r => panic!("unexpected: {r:?}"),
        }
    }
    with_fake(|s| {
        s.query_rc = 0;
        s.record_rc = 700;
    });
    assert!(matches!(
        ev.record(s0.as_ref()),
        Err(DeviceError::Cuda { code: 700, .. })
    ));
    with_fake(|s| s.record_rc = 0);
    assert!(ev.query().is_err() && s1.as_ref().wait(&ev).is_err());

    for n in [0usize, 1, 2] {
        let r = unsafe { b.with_borrowed_stream(d0, n as *mut c_void, |_| Ok(())) };
        assert!(matches!(r, Err(DeviceError::InvalidHandle(_))));
    }
    let raw = 0xdead_beefusize as *mut c_void;
    assert!(unsafe { b.with_borrowed_stream(DeviceId::cuda(9), raw, |_| Ok(())) }.is_err());
    with_fake(|s| s.calls.clear());
    unsafe {
        b.with_borrowed_stream(d0, raw, |st| {
            ev.record(st)?;
            st.wait(&ev)?;
            st.drain()
        })
    }
    .unwrap();
    assert!(!with_fake(|s| s.calls.contains(&Call::DelStream)));

    with_fake(|s| {
        s.calls.clear();
        s.destroy_rc = 400;
    });
    assert!(matches!(
        ev.close(),
        Err(DeviceError::Cuda { code: 400, .. })
    ));
    assert!(matches!(
        s0.close(),
        Err(DeviceError::Cuda { code: 400, .. })
    ));
    let cnt = |k| with_fake(|s| s.calls.iter().filter(|&&c| c == k).count());
    assert_eq!((cnt(Call::DelEvent), cnt(Call::DelStream)), (1, 1));

    with_fake(|s| s.destroy_rc = 0);
    b.rt.poison();
    assert!(matches!(s1.as_ref().drain(), Err(DeviceError::Poisoned)));
    s1.close().unwrap();
    os.close().unwrap();
}

#[derive(Default)]
pub(super) struct Gate {
    entered: AtomicBool,
    release: AtomicBool,
    pub(super) timed_out: AtomicBool,
}
pub(super) struct Release(pub(super) Arc<Gate>);
impl Drop for Release {
    fn drop(&mut self) {
        self.0.release.store(true, Ordering::Release);
    }
}

extern "C" fn hold_stream(ptr: Handle) {
    let gate = unsafe { Arc::from_raw(ptr.cast::<Gate>()) };
    let start = Instant::now();
    gate.entered.store(true, Ordering::Release);
    while !gate.release.load(Ordering::Acquire) {
        if start.elapsed() > Duration::from_secs(5) {
            gate.timed_out.store(true, Ordering::Release);
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
}

pub(super) fn block_stream(stream: StreamRef<'_>) -> Release {
    type Launch = unsafe extern "C" fn(Handle, extern "C" fn(Handle), Handle) -> c_int;
    let rt = stream.runtime();
    let lib = &rt._libs.as_ref().unwrap().0;
    let launch: Launch = unsafe { lib.load_fn(c"cudaLaunchHostFunc").unwrap() };
    let prev = rt.raw_current_device().unwrap();
    rt.raw_set_device(stream.device().index as c_int).unwrap();
    let gate = Arc::new(Gate::default());
    let data = Arc::into_raw(Arc::clone(&gate)).cast_mut().cast();
    assert_eq!(
        unsafe { launch(stream.raw().as_ptr(), hold_stream, data) },
        0
    );
    rt.raw_set_device(prev).unwrap();
    let start = Instant::now();
    while !gate.entered.load(Ordering::Acquire) {
        assert!(start.elapsed() < Duration::from_secs(3));
        thread::yield_now();
    }
    Release(gate)
}

#[test]
#[ignore = "requires two visible CUDA devices"]
fn hardware_bidirectional_cross_device_events_and_control_stream() {
    let cuda = CudaBackend::load().unwrap();
    assert!(cuda.device_count() >= 2);
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    let (u0, u1) = (cuda.uuid(d0).unwrap(), cuda.uuid(d1).unwrap());
    assert!(u0 != [0u8; 16] && u0 != u1);
    let _ = (
        cuda.can_access_peer(d0, d1).unwrap(),
        cuda.can_access_peer(d1, d0).unwrap(),
    );
    for (src, dst) in [(d0, d1), (d1, d0)] {
        cuda.rt.raw_set_device(src.index as c_int).unwrap();
        let (prod, cons, ctrl) = (
            cuda.stream(src).unwrap(),
            cuda.stream(dst).unwrap(),
            cuda.stream(dst).unwrap(),
        );
        let (mut pe, mut cd) = (cuda.event(src).unwrap(), cuda.event(dst).unwrap());
        let release = block_stream(prod.as_ref());
        pe.record(prod.as_ref()).unwrap();
        cons.as_ref().wait(&pe).unwrap();
        cd.record(cons.as_ref()).unwrap();
        ctrl.as_ref().drain().unwrap();
        assert!(!cd.query().unwrap() && !release.0.timed_out.load(Ordering::Acquire));
        drop(release);
        cons.as_ref().drain().unwrap();
        assert!(cd.query().unwrap() && cuda.current_device().unwrap() == src);
        pe.synchronize().unwrap();
        cd.close().unwrap();
        pe.close().unwrap();
        ctrl.close().unwrap();
        cons.close().unwrap();
        prod.close().unwrap();
    }
}

#[test]
#[ignore = "requires two visible CUDA devices"]
fn hardware_borrowed_stream_survives_and_restores_device() {
    type Flags = unsafe extern "C" fn(Handle, *mut c_uint) -> c_int;
    let cuda = CudaBackend::load().unwrap();
    let (d0, d1) = (DeviceId::cuda(0), DeviceId::cuda(1));
    cuda.rt.raw_set_device(0).unwrap();
    let owned = cuda.stream(d1).unwrap();
    let (raw, mut ev) = (owned.as_ref().raw().as_ptr(), cuda.event(d1).unwrap());
    unsafe {
        cuda.with_borrowed_stream(d1, raw, |st| {
            ev.record(st)?;
            st.wait(&ev)?;
            st.drain()
        })
    }
    .unwrap();
    assert_eq!(cuda.current_device().unwrap(), d0);
    let lib = &cuda.rt._libs.as_ref().unwrap().0;
    let get_flags: Flags = unsafe { lib.load_fn(c"cudaStreamGetFlags").unwrap() };
    let mut flags: c_uint = 0;
    assert!(unsafe { get_flags(raw, &mut flags) } == 0 && (flags & 1) != 0);
    ev.record(owned.as_ref()).unwrap();
    owned.as_ref().drain().unwrap();
    assert!(ev.query().unwrap() && cuda.current_device().unwrap() == d0);
    ev.close().unwrap();
    owned.close().unwrap();
}
