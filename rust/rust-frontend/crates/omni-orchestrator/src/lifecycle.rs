// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Request lifecycle policy for the turn-based orchestrator.
//!
//! Covers admission of new requests, continuation of run requests at their
//! receiver stage, the failure plan for a rejected dispatch, and the requests
//! stranded by a lost replica. Stage facts are read lazily through
//! [`StageProbe`] in exactly the order a decision needs them, so a probe that
//! fails surfaces at the same point as it would in the Python reference. The
//! caller owns request state, stage pools and payloads, and executes each
//! returned plan once.

use crate::graph::StageId;

pub type ReplicaId = i64;

const QWEN3_DFLASH_STREAMING: &str = "in this configuration; speech requires async_chunk, \
     synchronous Thinker scheduling and disabled Thinker prefix caching";

/// Static configuration facts of one stage that admission rules read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageProfile {
    /// The stage's HF model type is `qwen3_omni_moe`.
    pub qwen3_omni: bool,
    /// The stage runs DFlash speculative decoding.
    pub dflash: bool,
    pub async_scheduling: bool,
    pub prefix_caching: bool,
    /// The stage uses the native MRv2 data plane.
    pub native_mrv2: bool,
    /// The stage supports native Qwen3-Omni resumable (streaming) input.
    pub native_qwen3_resumable: bool,
    /// The stage pipeline declares a V2 streaming-prompt implementation.
    pub supports_duplex_mrv2: bool,
}

/// Lazy access to the live stage pools and the request's sampling params.
pub trait StageProbe {
    type Error;
    /// Sample count `n` as read from the request, compared and printed only
    /// through [`StageProbe::samples_exceed`] and [`StageProbe::render_samples`].
    type Samples;

    fn has_live_replica(&mut self, stage: StageId) -> Result<bool, Self::Error>;
    fn stage_type(&mut self, stage: StageId) -> Result<Option<String>, Self::Error>;
    fn profile(&mut self, stage: StageId) -> Result<StageProfile, Self::Error>;
    fn receives_async_chunks(&mut self, stage: StageId) -> Result<bool, Self::Error>;
    fn takes_full_payload_input(&mut self, stage: StageId) -> Result<bool, Self::Error>;
    fn per_sample_kv(&mut self, stage: StageId) -> Result<bool, Self::Error>;
    /// Largest per-sample KV fan-out of `stage`; `None` when unbounded.
    fn per_sample_kv_limit(&mut self, stage: StageId) -> Result<Option<i64>, Self::Error>;
    /// Sample count `n` of the request's params for `stage` (at least 1 when unset).
    fn samples(&mut self, stage: StageId) -> Result<Self::Samples, Self::Error>;
    /// Whether `n > bound`.
    fn samples_exceed(&mut self, n: &Self::Samples, bound: i64) -> Result<bool, Self::Error>;
    /// `n` as the request's error message prints it.
    fn render_samples(&mut self, n: &Self::Samples) -> Result<String, Self::Error>;
    fn will_watermark(&mut self, stage: StageId) -> Result<bool, Self::Error>;
}

/// Request-scoped failure that the caller executes with its existing effects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The stage has no live replica: fail the request as fatal.
    DeadStage { stage: StageId },
    /// Evict `replica` and fail what it strands; `attributed` fails the
    /// dispatching request first.
    DeadReplica {
        stage: StageId,
        replica: ReplicaId,
        attributed: bool,
    },
    /// Non-fatal client error.
    Client(ClientFailure),
}

/// A client error; `None` status or type keeps the caller's defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientFailure {
    pub stage: StageId,
    pub message: String,
    pub status: Option<i64>,
    pub error_type: Option<String>,
    pub release_owners: bool,
}

impl ClientFailure {
    fn bad_request(stage: StageId, message: impl Into<String>) -> Self {
        Self {
            stage,
            message: message.into(),
            status: None,
            error_type: None,
            release_owners: false,
        }
    }
}

impl From<ClientFailure> for Failure {
    fn from(value: ClientFailure) -> Self {
        Failure::Client(value)
    }
}

/// Outcome of a lifecycle decision that may reject the request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision<T> {
    Proceed(T),
    Reject(Failure),
}

/// Inputs of an `add_request` admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Admission {
    pub entry: StageId,
    pub final_stage: StageId,
    pub num_stages: StageId,
    pub num_params: StageId,
    pub async_chunk: bool,
    pub resumable: bool,
    /// The request yields an intermediate stage output to the caller.
    pub run_request: bool,
}

/// Rejects a submission to `stage` when it has no live replica or when a run
/// request meets async chunking.
pub fn submit_gate<P: StageProbe>(
    probe: &mut P,
    stage: StageId,
    run_request: bool,
    async_chunk: bool,
) -> Result<Option<Failure>, P::Error> {
    if !probe.has_live_replica(stage)? {
        return Ok(Some(Failure::DeadStage { stage }));
    }
    if run_request && async_chunk {
        return Ok(Some(
            ClientFailure::bad_request(
                stage,
                "Async chunking is not supported for individual stage processing",
            )
            .into(),
        ));
    }
    Ok(None)
}

/// Rejected admission. Submit-gate failures run before the submission's
/// artifact dirs are released; rule failures run after.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejection {
    pub failure: Failure,
    pub release_artifacts_first: bool,
}

/// Admission of a new request at its entry stage, after any explicit replica
/// reservation; `None` admits it. Rules apply in order: submit gate,
/// streaming-input support, then sample fan-out.
pub fn admit<P: StageProbe>(
    probe: &mut P,
    request: &Admission,
) -> Result<Option<Rejection>, P::Error> {
    if let Some(failure) = submit_gate(
        probe,
        request.entry,
        request.run_request,
        request.async_chunk,
    )? {
        return Ok(Some(Rejection {
            failure,
            release_artifacts_first: false,
        }));
    }
    let mut message = None;
    if request.resumable {
        message = streaming_rejection(probe, request)?;
    }
    if message.is_none() {
        message = sampling_rejection(probe, request)?;
    }
    Ok(message.map(|message| Rejection {
        failure: ClientFailure::bad_request(request.entry, message).into(),
        release_artifacts_first: true,
    }))
}

fn streaming_rejection<P: StageProbe>(
    probe: &mut P,
    request: &Admission,
) -> Result<Option<String>, P::Error> {
    let entry = request.entry;
    let last_active = request.final_stage.min(request.num_stages - 1);
    let mut native_resume = probe.profile(entry)?.dflash;
    if native_resume {
        for stage in entry..=last_active {
            let profile = probe.profile(stage)?;
            if !profile.native_qwen3_resumable || profile.async_scheduling {
                native_resume = false;
                break;
            }
        }
    }
    if request.final_stage > entry {
        for stage in entry..=last_active {
            let profile = probe.profile(stage)?;
            if !profile.qwen3_omni || !profile.dflash {
                continue;
            }
            let chunked_entry = request.async_chunk
                && stage == entry
                && (native_resume || !profile.native_mrv2)
                && !profile.async_scheduling
                && !profile.prefix_caching
                && probe.receives_async_chunks(entry + 1)?;
            if !chunked_entry {
                return Ok(Some(format!(
                    "streaming (resumable) input is not supported with Qwen3-Omni DFlash on stage \
                     {stage} {QWEN3_DFLASH_STREAMING}"
                )));
            }
        }
    }
    if native_resume {
        return Ok(None);
    }
    for stage in 1..=request.final_stage.min(request.num_stages - 1) {
        let profile = probe.profile(stage)?;
        if profile.native_mrv2 && !profile.supports_duplex_mrv2 {
            return Ok(Some(format!(
                "streaming (resumable) input is not supported: stage {stage} supports turn-based \
                 requests only. Select a deployment with duplex support for that stage."
            )));
        }
    }
    Ok(None)
}

fn sampling_rejection<P: StageProbe>(
    probe: &mut P,
    request: &Admission,
) -> Result<Option<String>, P::Error> {
    let entry = request.entry;
    let final_stage = request.final_stage;
    for stage in entry + 1..=final_stage.min(request.num_params - 1) {
        let n = probe.samples(stage)?;
        if probe.samples_exceed(&n, 1)? {
            let n = probe.render_samples(&n)?;
            return Ok(Some(format!(
                "n > 1 is supported only on the entry stage {entry}; stage {stage} has n={n}"
            )));
        }
    }
    let n = probe.samples(entry)?;
    if !probe.samples_exceed(&n, 1)? {
        return Ok(None);
    }
    let continues = final_stage != entry;
    if continues && !feeds_per_sample_kv(probe, request)? {
        return Ok(Some(format!(
            "n > 1 is supported only when stage {entry} gives the final output; this request \
             continues to stage {final_stage}"
        )));
    }
    if continues {
        if let Some(limit) = probe.per_sample_kv_limit(entry)? {
            if probe.samples_exceed(&n, limit)? {
                let n = probe.render_samples(&n)?;
                return Ok(Some(format!(
                    "n={n} exceeds stage {entry}'s max_num_seqs={limit} for per-sample KV transfer"
                )));
            }
        }
    }
    if request.resumable {
        return Ok(Some(
            "n > 1 is not supported for streaming (resumable) input".to_owned(),
        ));
    }
    if probe.will_watermark(entry)? {
        return Ok(Some(format!(
            "n > 1 is not supported with output watermarking on stage {entry}"
        )));
    }
    Ok(None)
}

fn feeds_per_sample_kv<P: StageProbe>(
    probe: &mut P,
    request: &Admission,
) -> Result<bool, P::Error> {
    Ok(!request.async_chunk
        && request.final_stage == request.entry + 1
        && probe.per_sample_kv(request.entry)?
        && probe.stage_type(request.final_stage)?.as_deref() == Some("diffusion"))
}

/// Placement of a run request resubmitted at its receiver stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Continuation {
    pub final_stage: StageId,
    /// Stage whose output is returned to the caller, when not the final stage.
    pub yield_stage: Option<StageId>,
    /// `Some(return_stage_payload)` when the receiver is an LLM stage whose
    /// engine-core request metadata must be refreshed.
    pub stale_metadata: Option<bool>,
}

/// Plans a run request continuing at `receiver`; run requests end at the last stage.
pub fn plan_continuation<P: StageProbe>(
    probe: &mut P,
    receiver: StageId,
    num_stages: StageId,
    async_chunk: bool,
) -> Result<Decision<Continuation>, P::Error> {
    if let Some(failure) = submit_gate(probe, receiver, true, async_chunk)? {
        return Ok(Decision::Reject(failure));
    }
    let final_stage = num_stages - 1;
    let yield_stage = (receiver < final_stage).then_some(receiver);
    let stale_metadata = match probe.stage_type(receiver)?.as_deref() {
        Some("llm") => Some(match yield_stage {
            Some(stage) => probe.takes_full_payload_input(stage + 1)?,
            None => false,
        }),
        _ => None,
    };
    Ok(Decision::Proceed(Continuation {
        final_stage,
        yield_stage,
        stale_metadata,
    }))
}

/// Class of error raised by a stage dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchError {
    /// The AR source lost its producer binding or KV transfer metadata.
    NativeKvHandoff,
    /// No live replica, or the chosen slot was evicted.
    StageUnavailable,
    /// A replica died mid-submit before the poll loop evicted it.
    EngineDead,
    /// The stage rejected the request input.
    Client { status: i64, error_type: String },
    /// A request value could not be serialized.
    Overflow,
}

/// Facts observed when a dispatch failed.
#[derive(Debug, Clone, Copy)]
pub struct DispatchFacts<'a> {
    pub operation: &'a str,
    pub request_id: &'a str,
    pub stage: StageId,
    /// `str()` of the raised error.
    pub error: &'a str,
    /// Replica bound to the dispatched id.
    pub bound_replica: Option<ReplicaId>,
    /// Replica a session requires for the request at this stage.
    pub pinned_replica: Option<ReplicaId>,
    pub live_replicas: &'a [ReplicaId],
    pub session_owned: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Warning,
    Error,
}

impl LogLevel {
    /// The matching Python `logging` level number.
    pub fn python_level(self) -> i32 {
        match self {
            LogLevel::Warning => 30,
            LogLevel::Error => 40,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchFailure {
    pub log: Option<(LogLevel, String)>,
    pub failure: Failure,
}

/// Converts a failed dispatch into a single-request failure. A dead replica is
/// targeted by its session pin first, then by the dispatched binding while it
/// is still live; otherwise the stage is treated as unavailable.
pub fn plan_dispatch_failure(error: &DispatchError, facts: &DispatchFacts<'_>) -> DispatchFailure {
    let DispatchFacts {
        operation,
        request_id,
        stage,
        error: text,
        ..
    } = *facts;
    let prefix = format!("[Orchestrator] {operation} dispatch for req={request_id}");
    match error {
        DispatchError::NativeKvHandoff => DispatchFailure {
            log: None,
            failure: Failure::Client(ClientFailure {
                stage,
                message: text.to_owned(),
                status: Some(502),
                error_type: Some("NativeKVHandoffError".to_owned()),
                release_owners: true,
            }),
        },
        DispatchError::StageUnavailable => DispatchFailure {
            log: Some((
                LogLevel::Error,
                format!("{prefix} hit unavailable stage-{stage}: {text}"),
            )),
            failure: Failure::DeadStage { stage },
        },
        DispatchError::EngineDead => {
            if let Some(replica) = facts.pinned_replica {
                return DispatchFailure {
                    log: None,
                    failure: Failure::DeadReplica {
                        stage,
                        replica,
                        attributed: false,
                    },
                };
            }
            let shown = facts
                .bound_replica
                .map_or_else(|| "None".to_owned(), |replica| replica.to_string());
            let failure = match facts.bound_replica {
                Some(replica) if facts.live_replicas.contains(&replica) => Failure::DeadReplica {
                    stage,
                    replica,
                    attributed: true,
                },
                _ => Failure::DeadStage { stage },
            };
            DispatchFailure {
                log: Some((
                    LogLevel::Error,
                    format!("{prefix} hit dead stage-{stage} replica-{shown}: {text}"),
                )),
                failure,
            }
        }
        DispatchError::Client { status, error_type } => DispatchFailure {
            log: Some((
                LogLevel::Warning,
                format!("{prefix} rejected by stage-{stage}: {text}"),
            )),
            failure: Failure::Client(ClientFailure {
                stage,
                message: text.to_owned(),
                status: Some(*status),
                error_type: Some(error_type.clone()),
                release_owners: facts.session_owned,
            }),
        },
        DispatchError::Overflow => DispatchFailure {
            log: Some((
                LogLevel::Warning,
                format!("{prefix} hit an unserializable value on stage-{stage}: {text}"),
            )),
            failure: ClientFailure::bad_request(
                stage,
                format!("Request contains a value that cannot be serialized: {text}"),
            )
            .into(),
        },
    }
}

/// A replica evicted from its stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplicaLoss {
    pub stage: StageId,
    pub replica: ReplicaId,
    pub stage_has_live: bool,
}

impl ReplicaLoss {
    /// Whether a request is stranded: it was submitted to the stage and is
    /// bound to the lost replica, or the stage has no live replica left. The
    /// binding is read only for submitted requests.
    pub fn strands<E>(
        &self,
        submitted: bool,
        bound: impl FnOnce() -> Result<Option<ReplicaId>, E>,
    ) -> Result<bool, E> {
        if !submitted {
            return Ok(false);
        }
        let bound = bound()?;
        Ok(bound == Some(self.replica) || !self.stage_has_live)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[derive(Default)]
    struct FakeStage {
        live: bool,
        stage_type: Option<&'static str>,
        profile: StageProfile,
        receives_chunks: bool,
        full_payload: bool,
        per_sample_kv: bool,
        limit: Option<i64>,
        n: i64,
        watermark: bool,
    }

    #[derive(Default)]
    struct FakeProbe {
        stages: Vec<FakeStage>,
        calls: Vec<String>,
        fail_on: Option<&'static str>,
    }

    impl FakeProbe {
        fn linear(count: usize) -> Self {
            let stages = (0..count)
                .map(|_| FakeStage {
                    live: true,
                    stage_type: Some("llm"),
                    n: 1,
                    ..FakeStage::default()
                })
                .collect();
            Self {
                stages,
                ..Self::default()
            }
        }

        fn stage(&mut self, name: &'static str, stage: StageId) -> Result<&FakeStage, String> {
            self.calls.push(format!("{name}:{stage}"));
            if self.fail_on == Some(name) {
                return Err(name.to_owned());
            }
            self.stages
                .get(usize::try_from(stage).map_err(|_| "negative".to_owned())?)
                .ok_or_else(|| "index".to_owned())
        }
    }

    impl StageProbe for FakeProbe {
        type Error = String;
        type Samples = i64;

        fn has_live_replica(&mut self, stage: StageId) -> Result<bool, String> {
            Ok(self.stage("live", stage)?.live)
        }
        fn stage_type(&mut self, stage: StageId) -> Result<Option<String>, String> {
            Ok(self.stage("type", stage)?.stage_type.map(str::to_owned))
        }
        fn profile(&mut self, stage: StageId) -> Result<StageProfile, String> {
            Ok(self.stage("profile", stage)?.profile)
        }
        fn receives_async_chunks(&mut self, stage: StageId) -> Result<bool, String> {
            Ok(self.stage("chunks", stage)?.receives_chunks)
        }
        fn takes_full_payload_input(&mut self, stage: StageId) -> Result<bool, String> {
            Ok(self.stage("full", stage)?.full_payload)
        }
        fn per_sample_kv(&mut self, stage: StageId) -> Result<bool, String> {
            Ok(self.stage("kv", stage)?.per_sample_kv)
        }
        fn per_sample_kv_limit(&mut self, stage: StageId) -> Result<Option<i64>, String> {
            Ok(self.stage("limit", stage)?.limit)
        }
        fn samples(&mut self, stage: StageId) -> Result<i64, String> {
            Ok(self.stage("n", stage)?.n)
        }
        fn samples_exceed(&mut self, n: &i64, bound: i64) -> Result<bool, String> {
            Ok(*n > bound)
        }
        fn render_samples(&mut self, n: &i64) -> Result<String, String> {
            Ok(n.to_string())
        }
        fn will_watermark(&mut self, stage: StageId) -> Result<bool, String> {
            Ok(self.stage("watermark", stage)?.watermark)
        }
    }

    fn admission(entry: StageId, final_stage: StageId, num_stages: StageId) -> Admission {
        Admission {
            entry,
            final_stage,
            num_stages,
            num_params: num_stages,
            async_chunk: false,
            resumable: false,
            run_request: false,
        }
    }

    fn client_message(rejection: Option<Rejection>) -> String {
        match rejection {
            Some(Rejection {
                failure: Failure::Client(client),
                release_artifacts_first: true,
            }) => {
                assert_eq!((client.status, client.error_type), (None, None));
                assert!(!client.release_owners);
                client.message
            }
            other => panic!("expected client rejection, got {other:?}"),
        }
    }

    fn qwen_dflash() -> StageProfile {
        StageProfile {
            qwen3_omni: true,
            dflash: true,
            ..StageProfile::default()
        }
    }

    #[test]
    fn lifecycle_gate_orders_liveness_before_async_chunk() {
        let mut probe = FakeProbe::linear(2);
        probe.stages[1].live = false;
        let mut request = admission(1, 1, 2);
        request.run_request = true;
        request.async_chunk = true;
        assert_eq!(
            admit(&mut probe, &request).unwrap(),
            Some(Rejection {
                failure: Failure::DeadStage { stage: 1 },
                release_artifacts_first: false,
            })
        );
        probe.stages[1].live = true;
        assert_eq!(
            admit(&mut probe, &request).unwrap(),
            Some(Rejection {
                failure: Failure::Client(ClientFailure::bad_request(
                    1,
                    "Async chunking is not supported for individual stage processing"
                )),
                release_artifacts_first: false,
            })
        );
        request.run_request = false;
        assert_eq!(admit(&mut probe, &request).unwrap(), None);
    }

    #[test]
    fn lifecycle_admits_plain_request_without_reading_optional_facts() {
        let mut probe = FakeProbe::linear(3);
        assert_eq!(admit(&mut probe, &admission(0, 2, 3)).unwrap(), None);
        assert_eq!(probe.calls, ["live:0", "n:1", "n:2", "n:0"]);
    }

    #[test]
    fn lifecycle_rejects_later_stage_samples_first() {
        let mut probe = FakeProbe::linear(3);
        probe.stages[0].n = 4;
        probe.stages[2].n = 3;
        assert_eq!(
            client_message(admit(&mut probe, &admission(0, 2, 3)).unwrap()),
            "n > 1 is supported only on the entry stage 0; stage 2 has n=3"
        );
    }

    #[test]
    fn lifecycle_entry_samples_reasons_follow_reference_order() {
        let mut probe = FakeProbe::linear(2);
        probe.stages[0].n = 4;
        assert_eq!(
            client_message(admit(&mut probe, &admission(0, 1, 2)).unwrap()),
            "n > 1 is supported only when stage 0 gives the final output; this request continues \
             to stage 1"
        );
        probe.stages[0].per_sample_kv = true;
        probe.stages[1].stage_type = Some("diffusion");
        probe.stages[0].limit = Some(2);
        assert_eq!(
            client_message(admit(&mut probe, &admission(0, 1, 2)).unwrap()),
            "n=4 exceeds stage 0's max_num_seqs=2 for per-sample KV transfer"
        );
        probe.stages[0].limit = None;
        probe.calls.clear();
        assert_eq!(admit(&mut probe, &admission(0, 1, 2)).unwrap(), None);
        assert_eq!(
            probe.calls,
            [
                "live:0",
                "n:1",
                "n:0",
                "kv:0",
                "type:1",
                "limit:0",
                "watermark:0"
            ]
        );
        probe.stages[0].watermark = true;
        assert_eq!(
            client_message(admit(&mut probe, &admission(0, 0, 2)).unwrap()),
            "n > 1 is not supported with output watermarking on stage 0"
        );
        let mut streaming = admission(0, 0, 2);
        streaming.resumable = true;
        assert_eq!(
            client_message(admit(&mut probe, &streaming).unwrap()),
            "n > 1 is not supported for streaming (resumable) input"
        );
        let mut chunked = admission(0, 1, 2);
        chunked.async_chunk = true;
        probe.calls.clear();
        assert!(client_message(admit(&mut probe, &chunked).unwrap()).contains("continues"));
        assert!(!probe.calls.iter().any(|call| call.starts_with("kv")));
    }

    #[test]
    fn lifecycle_streaming_rejects_unsupported_qwen3_dflash_stage() {
        let mut probe = FakeProbe::linear(2);
        probe.stages[0].profile = qwen_dflash();
        let mut request = admission(0, 1, 2);
        request.resumable = true;
        let message = client_message(admit(&mut probe, &request).unwrap());
        assert_eq!(
            message,
            "streaming (resumable) input is not supported with Qwen3-Omni DFlash on stage 0 in \
             this configuration; speech requires async_chunk, synchronous Thinker scheduling and \
             disabled Thinker prefix caching"
        );
        request.async_chunk = true;
        probe.stages[1].receives_chunks = true;
        assert_eq!(admit(&mut probe, &request).unwrap(), None);
        probe.stages[0].profile.prefix_caching = true;
        assert!(client_message(admit(&mut probe, &request).unwrap()).contains("stage 0 in"));
    }

    #[test]
    fn lifecycle_streaming_rejects_mrv2_receiver_unless_native_resume() {
        let mut probe = FakeProbe::linear(3);
        probe.stages[2].profile.native_mrv2 = true;
        let mut request = admission(0, 2, 3);
        request.resumable = true;
        assert_eq!(
            client_message(admit(&mut probe, &request).unwrap()),
            "streaming (resumable) input is not supported: stage 2 supports turn-based requests \
             only. Select a deployment with duplex support for that stage."
        );
        probe.stages[2].profile.supports_duplex_mrv2 = true;
        assert_eq!(admit(&mut probe, &request).unwrap(), None);
        probe.stages[2].profile.supports_duplex_mrv2 = false;
        for stage in &mut probe.stages {
            stage.profile.native_qwen3_resumable = true;
        }
        probe.stages[0].profile.dflash = true;
        assert_eq!(admit(&mut probe, &request).unwrap(), None);
        probe.stages[1].profile.async_scheduling = true;
        assert!(client_message(admit(&mut probe, &request).unwrap()).contains("stage 2 supports"));
    }

    #[test]
    fn lifecycle_probe_errors_propagate() {
        let mut probe = FakeProbe::linear(2);
        probe.fail_on = Some("live");
        assert_eq!(
            admit(&mut probe, &admission(0, 1, 2)),
            Err("live".to_owned())
        );
        let mut probe = FakeProbe::linear(1);
        assert_eq!(
            admit(&mut probe, &admission(1, 1, 1)),
            Err("index".to_owned())
        );
    }

    #[test]
    fn lifecycle_continuation_plans_yield_and_stale_metadata() {
        let mut probe = FakeProbe::linear(3);
        probe.stages[2].full_payload = true;
        assert_eq!(
            plan_continuation(&mut probe, 1, 3, false).unwrap(),
            Decision::Proceed(Continuation {
                final_stage: 2,
                yield_stage: Some(1),
                stale_metadata: Some(true),
            })
        );
        assert_eq!(
            plan_continuation(&mut probe, 2, 3, false).unwrap(),
            Decision::Proceed(Continuation {
                final_stage: 2,
                yield_stage: None,
                stale_metadata: Some(false),
            })
        );
        probe.stages[1].stage_type = Some("diffusion");
        probe.calls.clear();
        let Decision::Proceed(plan) = plan_continuation(&mut probe, 1, 3, false).unwrap() else {
            panic!("expected continuation");
        };
        assert_eq!(plan.stale_metadata, None);
        assert_eq!(probe.calls, ["live:1", "type:1"]);
        assert!(matches!(
            plan_continuation(&mut probe, 1, 3, true).unwrap(),
            Decision::Reject(Failure::Client(_))
        ));
    }

    fn facts<'a>(live: &'a [ReplicaId]) -> DispatchFacts<'a> {
        DispatchFacts {
            operation: "add_request",
            request_id: "r",
            stage: 1,
            error: "boom",
            bound_replica: None,
            pinned_replica: None,
            live_replicas: live,
            session_owned: false,
        }
    }

    #[test]
    fn lifecycle_dispatch_engine_dead_targets_pin_then_live_binding() {
        let live = [0, 2];
        let mut observed = facts(&live);
        observed.pinned_replica = Some(3);
        observed.bound_replica = Some(0);
        let plan = plan_dispatch_failure(&DispatchError::EngineDead, &observed);
        assert_eq!(plan.log, None);
        assert_eq!(
            plan.failure,
            Failure::DeadReplica {
                stage: 1,
                replica: 3,
                attributed: false
            }
        );
        observed.pinned_replica = None;
        let plan = plan_dispatch_failure(&DispatchError::EngineDead, &observed);
        assert_eq!(
            plan.failure,
            Failure::DeadReplica {
                stage: 1,
                replica: 0,
                attributed: true
            }
        );
        assert_eq!(
            plan.log,
            Some((
                LogLevel::Error,
                "[Orchestrator] add_request dispatch for req=r hit dead stage-1 replica-0: boom"
                    .to_owned()
            ))
        );
        observed.bound_replica = Some(1);
        assert_eq!(
            plan_dispatch_failure(&DispatchError::EngineDead, &observed).failure,
            Failure::DeadStage { stage: 1 }
        );
        observed.bound_replica = None;
        let plan = plan_dispatch_failure(&DispatchError::EngineDead, &observed);
        assert_eq!(plan.failure, Failure::DeadStage { stage: 1 });
        assert!(plan.log.unwrap().1.contains("replica-None: boom"));
    }

    #[test]
    fn lifecycle_dispatch_client_errors_keep_status_and_owners() {
        let mut observed = facts(&[]);
        observed.session_owned = true;
        let client = DispatchError::Client {
            status: 422,
            error_type: "Guardrail".to_owned(),
        };
        let plan = plan_dispatch_failure(&client, &observed);
        assert_eq!(plan.log.as_ref().unwrap().0, LogLevel::Warning);
        assert_eq!(
            plan.failure,
            Failure::Client(ClientFailure {
                stage: 1,
                message: "boom".to_owned(),
                status: Some(422),
                error_type: Some("Guardrail".to_owned()),
                release_owners: true,
            })
        );
        let plan = plan_dispatch_failure(&DispatchError::Overflow, &observed);
        assert_eq!(
            plan.failure,
            Failure::Client(ClientFailure::bad_request(
                1,
                "Request contains a value that cannot be serialized: boom"
            ))
        );
        let plan = plan_dispatch_failure(&DispatchError::NativeKvHandoff, &observed);
        assert_eq!(plan.log, None);
        let Failure::Client(handoff) = plan.failure else {
            panic!("expected client failure");
        };
        assert_eq!(
            (
                handoff.status,
                handoff.error_type.as_deref(),
                handoff.release_owners
            ),
            (Some(502), Some("NativeKVHandoffError"), true)
        );
        let plan = plan_dispatch_failure(&DispatchError::StageUnavailable, &observed);
        assert_eq!(plan.failure, Failure::DeadStage { stage: 1 });
        assert_eq!(
            plan.log.unwrap().1,
            "[Orchestrator] add_request dispatch for req=r hit unavailable stage-1: boom"
        );
    }

    #[test]
    fn lifecycle_replica_loss_reads_binding_only_for_submitted_requests() {
        let loss = ReplicaLoss {
            stage: 0,
            replica: 1,
            stage_has_live: true,
        };
        let mut reads = HashMap::new();
        let mut strands = |submitted: bool, bound: Option<ReplicaId>, key: &'static str| {
            loss.strands(submitted, || {
                *reads.entry(key).or_insert(0) += 1;
                Ok::<_, ()>(bound)
            })
            .unwrap()
        };
        assert!(!strands(false, Some(1), "skipped"));
        assert!(strands(true, Some(1), "bound"));
        assert!(!strands(true, Some(0), "other"));
        assert!(!strands(true, None, "unbound"));
        assert_eq!(reads.get("skipped"), None);
        let orphaned = ReplicaLoss {
            stage_has_live: false,
            ..loss
        };
        assert_eq!(orphaned.strands(true, || Ok::<_, ()>(None)), Ok(true));
    }
}
