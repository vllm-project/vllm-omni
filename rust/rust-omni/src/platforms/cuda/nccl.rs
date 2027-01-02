// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use super::scope::DeviceScope;
use super::stream::{CudaEvent, StreamRef};
use super::{CudaRuntime, Handle};
use crate::platforms::memory::DeviceSlice;
use crate::platforms::{Capability, DeviceError, DeviceId, DeviceResult};

pub(super) const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const NCCL_IN_PROGRESS: c_int = 7;
const NCCL_BF16_MIN_VERSION: c_int = 21000;
const BF16_MIN_COMPUTE_MAJOR: c_int = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F16,
    BF16,
    F32,
}

impl DType {
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::F32 => 4,
        }
    }

    const fn nccl_type(self) -> c_int {
        match self {
            Self::F16 => 6,
            Self::F32 => 7,
            Self::BF16 => 9,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Max,
}

impl ReduceOp {
    const fn nccl_op(self) -> c_int {
        match self {
            Self::Sum => 0,
            Self::Max => 2,
        }
    }
}

#[derive(Clone, Copy)]
pub struct RankIo<'a> {
    pub stream: StreamRef<'a>,
    pub buffer: DeviceSlice<'a>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupState {
    Idle,
    InFlight,
    Failed,
    Closed,
}

/// Single-process local NCCL communicator group initialized via `ncclCommInitAll`.
///
/// Independent of stream lifetimes; owns per-rank tail events and allows at most
/// one in-flight collective batch at a time. Callers must poll until completion
/// before calling [`NcclGroup::close`], or call [`NcclGroup::abort`] on timeout/error.
pub struct NcclGroup {
    rt: Arc<CudaRuntime>,
    devices: Vec<DeviceId>,
    comms: Vec<NonNull<c_void>>,
    events: Vec<CudaEvent>,
    state: GroupState,
    _nosend: PhantomData<*const ()>,
}

impl NcclGroup {
    pub(super) fn new(rt: Arc<CudaRuntime>, devices: &[DeviceId]) -> DeviceResult<Self> {
        rt.ensure_healthy()?;
        let nccl = rt.nccl()?;
        if devices.len() < 2 {
            return Err(DeviceError::InvalidRange(
                "NCCL group requires at least 2 distinct devices",
            ));
        }
        let ndev = c_int::try_from(devices.len())
            .map_err(|_| DeviceError::InvalidRange("NCCL rank count overflow"))?;

        let mut ords: Vec<c_int> = Vec::with_capacity(devices.len());
        for &d in devices {
            let ord = rt.ordinal(d)?;
            if ords.contains(&ord) {
                return Err(DeviceError::InvalidState("duplicate device in NCCL group"));
            }
            ords.push(ord);
        }

        let mut events = Vec::with_capacity(devices.len());
        for &d in devices {
            events.push(CudaEvent::new(Arc::clone(&rt), d)?);
        }

        let comms = DeviceScope::run(&rt, devices[0], false, || {
            let mut raw: Vec<Handle> = vec![ptr::null_mut(); devices.len()];
            let rc = unsafe { (nccl.comm_init_all)(raw.as_mut_ptr(), ndev, ords.as_ptr()) };
            if rc != 0 {
                for h in &mut raw {
                    if !h.is_null() {
                        let _ = unsafe { (nccl.comm_abort)(*h) };
                        *h = ptr::null_mut();
                    }
                }
                return Err(DeviceError::Nccl {
                    op: "ncclCommInitAll",
                    code: rc,
                    rank: None,
                });
            }
            let mut out = Vec::with_capacity(raw.len());
            for (rank, &h) in raw.iter().enumerate() {
                if let Some(nn) = NonNull::new(h) {
                    out.push(nn);
                } else {
                    for &prev in &raw {
                        if !prev.is_null() {
                            let _ = unsafe { (nccl.comm_abort)(prev) };
                        }
                    }
                    return Err(DeviceError::InvalidHandle(if rank == 0 {
                        "ncclCommInitAll returned null communicator"
                    } else {
                        "ncclCommInitAll returned partial null communicator"
                    }));
                }
            }
            Ok(out)
        })?;

        Ok(Self {
            rt,
            devices: devices.to_vec(),
            comms,
            events,
            state: GroupState::Idle,
            _nosend: PhantomData,
        })
    }

    pub fn devices(&self) -> &[DeviceId] {
        &self.devices
    }

    /// Launch an in-place all-reduce across all ranks in this group.
    ///
    /// # Safety
    /// All rank streams and buffers must remain valid and free of conflicting
    /// accesses until [`NcclGroup::poll`] returns `Ok(true)`.
    pub unsafe fn all_reduce(
        &mut self,
        ranks: &[RankIo<'_>],
        count: NonZeroUsize,
        dtype: DType,
        op: ReduceOp,
    ) -> DeviceResult<()> {
        if self.state == GroupState::InFlight {
            return Err(DeviceError::InvalidState(
                "NCCL group already has an in-flight collective",
            ));
        }
        if self.state != GroupState::Idle {
            return Err(DeviceError::InvalidState("NCCL group is not idle"));
        }
        self.rt.ensure_healthy()?;
        let nccl = self.rt.nccl()?;

        if dtype == DType::BF16 {
            if self.rt.nccl_version() < NCCL_BF16_MIN_VERSION {
                return Err(DeviceError::Unsupported {
                    device: None,
                    cap: Some(Capability::Nccl),
                });
            }
            for &d in &self.devices {
                let ord = self.rt.ordinal(d)?;
                if self.rt.compute_major(ord) < BF16_MIN_COMPUTE_MAJOR {
                    return Err(DeviceError::Unsupported {
                        device: Some(d),
                        cap: Some(Capability::Nccl),
                    });
                }
            }
        }

        if ranks.len() != self.devices.len() {
            return Err(DeviceError::InvalidRange("NCCL rank count mismatch"));
        }
        let elem_bytes = dtype.elem_bytes();
        let byte_len = count
            .get()
            .checked_mul(elem_bytes)
            .ok_or(DeviceError::InvalidRange("all_reduce byte count overflow"))?;

        for (i, rio) in ranks.iter().enumerate() {
            if !Arc::ptr_eq(&self.rt, rio.stream.runtime()) {
                return Err(DeviceError::ForeignRuntime);
            }
            let expected = self.devices[i];
            if rio.stream.device() != expected {
                return Err(DeviceError::DeviceMismatch {
                    expected,
                    actual: rio.stream.device(),
                });
            }
            if rio.buffer.device() != expected {
                return Err(DeviceError::DeviceMismatch {
                    expected,
                    actual: rio.buffer.device(),
                });
            }
            if rio.buffer.bytes() < byte_len {
                return Err(DeviceError::InvalidRange(
                    "rank buffer smaller than all_reduce byte count",
                ));
            }
            if !(rio.buffer.as_ptr().as_ptr() as usize).is_multiple_of(elem_bytes) {
                return Err(DeviceError::InvalidRange(
                    "rank buffer misaligned for dtype",
                ));
            }
        }

        let dev0 = self.devices[0];
        let mut entered_group = false;
        let res = DeviceScope::run(&self.rt, dev0, false, || {
            let start_rc = unsafe { (nccl.group_start)() };
            if start_rc != 0 {
                return Err(DeviceError::Nccl {
                    op: "ncclGroupStart",
                    code: start_rc,
                    rank: None,
                });
            }
            entered_group = true;

            let mut submit_err: Option<DeviceError> = None;
            for (i, rio) in ranks.iter().enumerate() {
                let ptr = rio.buffer.as_ptr().as_ptr().cast::<c_void>();
                let rc = unsafe {
                    (nccl.all_reduce)(
                        ptr.cast_const(),
                        ptr,
                        count.get(),
                        dtype.nccl_type(),
                        op.nccl_op(),
                        self.comms[i].as_ptr(),
                        rio.stream.raw().as_ptr(),
                    )
                };
                if rc != 0 {
                    submit_err = Some(DeviceError::Nccl {
                        op: "ncclAllReduce",
                        code: rc,
                        rank: Some(i),
                    });
                    break;
                }
            }

            let end_rc = unsafe { (nccl.group_end)() };
            match (submit_err, end_rc) {
                (Some(primary), 0) => return Err(primary),
                (Some(primary), code) => {
                    return Err(DeviceError::Cleanup {
                        phase: "ncclGroupEnd",
                        primary: Box::new(primary),
                        secondary: Box::new(DeviceError::Nccl {
                            op: "ncclGroupEnd",
                            code,
                            rank: None,
                        }),
                    });
                }
                (None, code) if code != 0 => {
                    return Err(DeviceError::Nccl {
                        op: "ncclGroupEnd",
                        code,
                        rank: None,
                    });
                }
                (None, _) => {}
            }

            for (i, rio) in ranks.iter().enumerate() {
                self.events[i].record(rio.stream)?;
            }
            Ok(())
        });

        match res {
            Ok(()) => {
                self.state = GroupState::InFlight;
                Ok(())
            }
            Err(err) => {
                if entered_group {
                    self.state = GroupState::Failed;
                }
                Err(err)
            }
        }
    }

    /// Poll both NCCL asynchronous communicator errors and per-rank tail events.
    ///
    /// Returns `Ok(true)` only when every rank has no async error and every tail
    /// event has completed.
    pub fn poll(&mut self) -> DeviceResult<bool> {
        match self.state {
            GroupState::Failed | GroupState::Closed => {
                return Err(DeviceError::InvalidState("NCCL group is failed or closed"));
            }
            GroupState::Idle | GroupState::InFlight => {}
        }
        self.rt.ensure_healthy()?;
        let nccl = self.rt.nccl()?;
        let dev0 = self.devices[0];
        let mut all_done = true;

        let async_res = DeviceScope::run(&self.rt, dev0, false, || {
            for (rank, comm) in self.comms.iter().enumerate() {
                let mut async_err: c_int = 0;
                let rc = unsafe { (nccl.comm_get_async_error)(comm.as_ptr(), &mut async_err) };
                if rc != 0 {
                    return Err(DeviceError::Nccl {
                        op: "ncclCommGetAsyncError",
                        code: rc,
                        rank: Some(rank),
                    });
                }
                if async_err == NCCL_IN_PROGRESS {
                    all_done = false;
                } else if async_err != 0 {
                    return Err(DeviceError::Nccl {
                        op: "ncclCommGetAsyncError",
                        code: async_err,
                        rank: Some(rank),
                    });
                }
            }
            Ok(())
        });
        if let Err(err) = async_res {
            self.state = GroupState::Failed;
            return Err(err);
        }

        if self.state == GroupState::Idle {
            return Ok(all_done);
        }

        for ev in &self.events {
            match ev.query() {
                Ok(true) => {}
                Ok(false) => all_done = false,
                Err(err) => {
                    self.state = GroupState::Failed;
                    return Err(err);
                }
            }
        }
        if all_done {
            self.state = GroupState::Idle;
        }
        Ok(all_done)
    }

    fn finish_comms(&mut self, destroy: bool) -> DeviceResult<()> {
        self.state = GroupState::Closed;
        let comms = std::mem::take(&mut self.comms);
        if comms.is_empty() {
            return Ok(());
        }
        let nccl = self.rt.nccl()?;
        let dev0 = self.devices[0];
        let (op, func) = if destroy {
            ("ncclCommDestroy", nccl.comm_destroy)
        } else {
            ("ncclCommAbort", nccl.comm_abort)
        };
        DeviceScope::run(&self.rt, dev0, true, || {
            let mut first_err: Option<DeviceError> = None;
            for (rank, comm) in comms.into_iter().enumerate() {
                let rc = unsafe { func(comm.as_ptr()) };
                if rc != 0 && first_err.is_none() {
                    first_err = Some(DeviceError::Nccl {
                        op,
                        code: rc,
                        rank: Some(rank),
                    });
                }
            }
            match first_err {
                Some(err) => Err(err),
                None => Ok(()),
            }
        })
    }

    /// Destroy all communicators in a completed (idle) group.
    ///
    /// If the group is incomplete or failed, communicators are aborted instead
    /// of destroyed and an `InvalidState` error is returned.
    pub fn close(mut self) -> DeviceResult<()> {
        if self.state != GroupState::Idle {
            for ev in &mut self.events {
                ev.disarm();
            }
            let _ = self.finish_comms(false);
            return Err(DeviceError::InvalidState(
                "cannot close incomplete or failed NCCL group",
            ));
        }
        let comm_res = self.finish_comms(true);
        let mut ev_err: Option<DeviceError> = None;
        for ev in std::mem::take(&mut self.events) {
            if let Err(err) = ev.close()
                && ev_err.is_none()
            {
                ev_err = Some(err);
            }
        }
        match (comm_res, ev_err) {
            (Ok(()), None) => Ok(()),
            (Err(p), None) => Err(p),
            (Ok(()), Some(s)) => Err(s),
            (Err(p), Some(s)) => Err(DeviceError::Cleanup {
                phase: "event_destroy",
                primary: Box::new(p),
                secondary: Box::new(s),
            }),
        }
    }

    /// Abort all communicators in this group. Does not prove DMA has stopped.
    pub fn abort(mut self) -> DeviceResult<()> {
        for ev in &mut self.events {
            ev.disarm();
        }
        self.finish_comms(false)
    }
}

impl Drop for NcclGroup {
    fn drop(&mut self) {
        if self.state == GroupState::Closed || self.comms.is_empty() {
            return;
        }
        let destroy = self.state == GroupState::Idle && !self.rt.is_poisoned();
        if !destroy {
            for ev in &mut self.events {
                ev.disarm();
            }
        }
        let _ = self.finish_comms(destroy);
    }
}
