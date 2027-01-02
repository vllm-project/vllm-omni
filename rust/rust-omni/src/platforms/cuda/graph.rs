// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{c_int, c_void};
use std::ptr::{self, NonNull};
use std::sync::Arc;

use super::scope::DeviceScope;
use super::stream::{CudaEvent, CudaStream, StreamRef};
use super::{CudaRuntime, Handle};
use crate::platforms::{DeviceError, DeviceId, DeviceResult};

const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

struct EndGuard<'a> {
    rt: &'a CudaRuntime,
    end_fn: unsafe extern "C" fn(Handle, *mut Handle) -> c_int,
    destroy_fn: unsafe extern "C" fn(Handle) -> c_int,
    stream_raw: Handle,
    active: bool,
}

impl<'a> EndGuard<'a> {
    fn end_now(&mut self) -> (Handle, DeviceResult<()>) {
        self.active = false;
        let mut raw_graph: Handle = ptr::null_mut();
        let rc = unsafe { (self.end_fn)(self.stream_raw, &mut raw_graph) };
        let res = self.rt.check_rt("cudaStreamEndCapture", rc);
        (raw_graph, res)
    }
}

impl Drop for EndGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let mut raw_graph: Handle = ptr::null_mut();
            let end_rc = unsafe { (self.end_fn)(self.stream_raw, &mut raw_graph) };
            if end_rc != 0 {
                let _ = unsafe { (self.rt.api.last_error)() };
            }
            if !raw_graph.is_null() {
                let d_rc = unsafe { (self.destroy_fn)(raw_graph) };
                if d_rc != 0 {
                    let _ = unsafe { (self.rt.api.last_error)() };
                }
            }
        }
    }
}

/// Executable CUDA graph exclusively owning its dedicated capture/replay stream.
pub struct GraphExec {
    stream: Option<CudaStream>,
    exec: NonNull<c_void>,
    device: DeviceId,
    armed: bool,
    in_flight: bool,
}

impl GraphExec {
    pub(super) unsafe fn capture(
        stream: CudaStream,
        f: impl FnOnce(StreamRef<'_>) -> DeviceResult<()>,
    ) -> DeviceResult<Self> {
        let rt = Arc::clone(stream.as_ref().runtime());
        let dev = stream.device();
        let stream_raw = stream.as_ref().raw().as_ptr();
        rt.ensure_healthy()?;
        let graph = rt.graph()?;

        let exec = DeviceScope::run(&rt, dev, false, || {
            let begin_rc = unsafe {
                (graph.stream_begin_capture)(stream_raw, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            };
            rt.check_rt("cudaStreamBeginCapture", begin_rc)?;

            let mut guard = EndGuard {
                rt: &rt,
                end_fn: graph.stream_end_capture,
                destroy_fn: graph.graph_destroy,
                stream_raw,
                active: true,
            };

            let cb_res = f(stream.as_ref());
            let (raw_graph, end_res) = guard.end_now();

            let destroy_template = |g: Handle| -> DeviceResult<()> {
                if g.is_null() {
                    return Ok(());
                }
                let rc = unsafe { (graph.graph_destroy)(g) };
                rt.check_rt("cudaGraphDestroy", rc)
            };

            match (cb_res, end_res) {
                (Err(primary), Err(secondary)) => {
                    let _ = destroy_template(raw_graph);
                    return Err(DeviceError::Cleanup {
                        phase: "end_capture",
                        primary: Box::new(primary),
                        secondary: Box::new(secondary),
                    });
                }
                (Err(primary), Ok(())) => {
                    if let Err(secondary) = destroy_template(raw_graph) {
                        return Err(DeviceError::Cleanup {
                            phase: "graph_destroy",
                            primary: Box::new(primary),
                            secondary: Box::new(secondary),
                        });
                    }
                    return Err(primary);
                }
                (Ok(()), Err(err)) => {
                    let _ = destroy_template(raw_graph);
                    return Err(err);
                }
                (Ok(()), Ok(())) => {}
            }

            let graph_nn = NonNull::new(raw_graph).ok_or(DeviceError::InvalidHandle(
                "cudaStreamEndCapture returned null graph",
            ))?;

            let mut raw_exec: Handle = ptr::null_mut();
            let inst_rc = unsafe { (graph.graph_instantiate)(&mut raw_exec, graph_nn.as_ptr(), 0) };
            let inst_res = rt.check_rt("cudaGraphInstantiateWithFlags", inst_rc);
            let destroy_res = destroy_template(graph_nn.as_ptr());

            match (inst_res, destroy_res) {
                (Err(primary), Ok(())) => return Err(primary),
                (Err(primary), Err(secondary)) => {
                    return Err(DeviceError::Cleanup {
                        phase: "graph_destroy",
                        primary: Box::new(primary),
                        secondary: Box::new(secondary),
                    });
                }
                (Ok(()), Err(err)) => {
                    if !raw_exec.is_null() {
                        let _ = unsafe { (graph.graph_exec_destroy)(raw_exec) };
                    }
                    return Err(err);
                }
                (Ok(()), Ok(())) => {}
            }

            NonNull::new(raw_exec).ok_or(DeviceError::InvalidHandle(
                "cudaGraphInstantiateWithFlags returned null exec",
            ))
        })?;

        Ok(Self {
            stream: Some(stream),
            exec,
            device: dev,
            armed: true,
            in_flight: false,
        })
    }

    fn stream_ref(&self) -> DeviceResult<StreamRef<'_>> {
        self.stream
            .as_ref()
            .map(CudaStream::as_ref)
            .ok_or(DeviceError::InvalidState("graph exec already closed"))
    }

    pub const fn device(&self) -> DeviceId {
        self.device
    }

    pub fn wait_input(&self, event: &CudaEvent) -> DeviceResult<()> {
        self.stream_ref()?.wait(event)
    }

    /// Launch the executable graph on its dedicated stream.
    ///
    /// # Safety
    /// All fixed-address buffers and workspaces captured into this graph must remain
    /// valid and free of unsynchronized accesses until this graph completes.
    pub unsafe fn replay(&mut self) -> DeviceResult<()> {
        let (rt, raw_stream) = {
            let stream = self.stream_ref()?;
            (Arc::clone(stream.runtime()), stream.raw().as_ptr())
        };
        rt.ensure_healthy()?;
        let launch = rt.graph()?.graph_launch;
        self.in_flight = true;
        DeviceScope::run(&rt, self.device, false, || {
            let rc = unsafe { launch(self.exec.as_ptr(), raw_stream) };
            if let Err(err) = rt.check_rt("cudaGraphLaunch", rc) {
                rt.poison();
                return Err(err);
            }
            Ok(())
        })
    }

    pub fn event_after_replay(&self, event: &mut CudaEvent) -> DeviceResult<()> {
        event.record(self.stream_ref()?)
    }

    /// Drain the dedicated stream, destroy the executable graph, and destroy the stream.
    pub fn close(mut self) -> DeviceResult<()> {
        self.armed = false;
        let mut stream = self
            .stream
            .take()
            .ok_or(DeviceError::InvalidState("graph exec already closed"))?;
        let rt = Arc::clone(stream.as_ref().runtime());
        let raw_stream = stream.as_ref().raw().as_ptr();

        let drain_res = DeviceScope::run(&rt, self.device, true, || {
            let rc = unsafe { (rt.api.stream_synchronize)(raw_stream) };
            rt.check_rt("cudaStreamSynchronize", rc)
        });
        if let Err(err) = drain_res {
            stream.disarm();
            rt.poison();
            return Err(err);
        }

        let destroy_exec = rt.graph()?.graph_exec_destroy;
        let exec_res = DeviceScope::run(&rt, self.device, true, || {
            let rc = unsafe { destroy_exec(self.exec.as_ptr()) };
            rt.check_rt("cudaGraphExecDestroy", rc)
        });
        let stream_res = stream.close();
        match (exec_res, stream_res) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(p), Ok(())) => Err(p),
            (Ok(()), Err(s)) => Err(s),
            (Err(p), Err(s)) => Err(DeviceError::Cleanup {
                phase: "stream_destroy",
                primary: Box::new(p),
                secondary: Box::new(s),
            }),
        }
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let Some(mut stream) = self.stream.take() else {
            return;
        };
        let rt = Arc::clone(stream.as_ref().runtime());
        if self.in_flight || rt.is_poisoned() {
            stream.disarm();
            return;
        }
        if let Ok(graph) = rt.graph() {
            let _ = DeviceScope::run(&rt, self.device, true, || {
                let rc = unsafe { (graph.graph_exec_destroy)(self.exec.as_ptr()) };
                rt.check_rt("cudaGraphExecDestroy", rc)
            });
        }
        drop(stream);
    }
}
