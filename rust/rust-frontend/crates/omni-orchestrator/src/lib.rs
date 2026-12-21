// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Host-independent request and output scheduling, stage policies and state.
//! The optional replay module models a fixed two-stage trace, not the live driver.

pub mod duplex;
pub mod graph;
pub mod lifecycle;
pub mod outputs;
pub mod progress;
pub mod registry;
pub mod requests;

#[cfg(feature = "replay")]
mod core;
#[cfg(feature = "replay")]
pub mod replay;
#[cfg(feature = "replay")]
mod routing;
