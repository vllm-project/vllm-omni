// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{c_int, c_void};

use super::scope::DeviceScope;
use super::stream::StreamRef;
use crate::platforms::memory::DeviceSlice;
use crate::platforms::{DeviceError, DeviceResult};

const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

#[derive(Debug, Clone, Copy)]
pub struct CopySpan<'a> {
    pub src: DeviceSlice<'a>,
    pub src_offset: usize,
    pub dst_offset: usize,
    pub bytes: usize,
}

struct Coalesced<'a> {
    src: DeviceSlice<'a>,
    src_offset: usize,
    dst_offset: usize,
    bytes: usize,
}

pub(super) fn copy_d2d(
    stream: StreamRef<'_>,
    dst: DeviceSlice<'_>,
    spans: &[CopySpan<'_>],
) -> DeviceResult<usize> {
    let rt = stream.runtime();
    rt.ensure_healthy()?;
    let memcpy_async = rt.d2d()?.memcpy_async;
    let dev = stream.device();
    if dst.device() != dev {
        return Err(DeviceError::DeviceMismatch {
            expected: dev,
            actual: dst.device(),
        });
    }

    let dst_base = dst.as_ptr().as_ptr() as usize;
    let mut dst_ranges: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    let mut src_ranges: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    let mut ops: Vec<Coalesced<'_>> = Vec::with_capacity(spans.len());

    for &sp in spans {
        if sp.src.device() != dev {
            return Err(DeviceError::DeviceMismatch {
                expected: dev,
                actual: sp.src.device(),
            });
        }
        let s_end = sp
            .src_offset
            .checked_add(sp.bytes)
            .filter(|&e| e <= sp.src.bytes())
            .ok_or(DeviceError::InvalidRange("copy source span out of bounds"))?;
        let d_end = sp
            .dst_offset
            .checked_add(sp.bytes)
            .filter(|&e| e <= dst.bytes())
            .ok_or(DeviceError::InvalidRange(
                "copy destination span out of bounds",
            ))?;
        if sp.bytes == 0 {
            continue;
        }
        let s_base = sp.src.as_ptr().as_ptr() as usize;
        src_ranges.push((s_base + sp.src_offset, s_base + s_end));
        dst_ranges.push((dst_base + sp.dst_offset, dst_base + d_end));

        if let Some(prev) = ops.last_mut()
            && prev.src == sp.src
            && prev.src_offset + prev.bytes == sp.src_offset
            && prev.dst_offset + prev.bytes == sp.dst_offset
        {
            prev.bytes += sp.bytes;
        } else {
            ops.push(Coalesced {
                src: sp.src,
                src_offset: sp.src_offset,
                dst_offset: sp.dst_offset,
                bytes: sp.bytes,
            });
        }
    }

    dst_ranges.sort_unstable_by_key(|&(start, _)| start);
    for w in dst_ranges.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(DeviceError::InvalidRange(
                "overlapping copy destination spans",
            ));
        }
    }
    for (s_start, s_end) in src_ranges {
        let idx = dst_ranges.partition_point(|&(_, d_end)| d_end <= s_start);
        if let Some(&(d_start, _)) = dst_ranges.get(idx)
            && d_start < s_end
        {
            return Err(DeviceError::InvalidRange("copy source aliases destination"));
        }
    }

    if ops.is_empty() {
        return Ok(0);
    }

    DeviceScope::run(rt, dev, false, || {
        let mut submitted = 0usize;
        for op in &ops {
            let dst_ptr = dst
                .as_ptr()
                .as_ptr()
                .wrapping_add(op.dst_offset)
                .cast::<c_void>();
            let src_ptr = op
                .src
                .as_ptr()
                .as_ptr()
                .wrapping_add(op.src_offset)
                .cast::<c_void>();
            let rc = unsafe {
                memcpy_async(
                    dst_ptr,
                    src_ptr,
                    op.bytes,
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    stream.raw().as_ptr(),
                )
            };
            if let Err(cause) = rt.check_rt("cudaMemcpyAsync", rc) {
                rt.poison();
                return Err(DeviceError::Partial {
                    submitted,
                    cause: Box::new(cause),
                });
            }
            submitted += 1;
        }
        Ok(submitted)
    })
}
