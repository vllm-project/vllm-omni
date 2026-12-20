# Capability discovery

`GET /v1/omni/capabilities` describes the model and endpoints of a running
vLLM-Omni deployment. Clients can select a compatible request before submitting
generation. The endpoint uses the server's usual API-key authentication.
The discovery endpoint is read-only. The accompanying image-edit changes
described below affect how existing generation requests are handled.

```bash
curl -H "Authorization: Bearer $VLLM_API_KEY" \
  http://localhost:8091/v1/omni/capabilities | jq .
```

The response has `object: "omni.capabilities"`, `schema_version: 1`, an
`observed_at` UTC timestamp, and three collections:

| Collection | Contents |
| --- | --- |
| `models` | Public model IDs from the same base-model list used by `/v1/models`, their stage IDs, and all six operations. Aliases describe the same deployment. |
| `stages` | Original stage IDs, stage type, and `depends_on` stage IDs. IDs are strings and need not be consecutive. |
| `routes` | Transport (`http` or `websocket`), method, path, and exposure. WebSocket entries use method `WEBSOCKET`. |

Model paths, download locations, credentials, and GPU configuration are not
part of this public response.

## Choosing an operation

Each operation has independent `support`, `exposure`, `profiles`, `reason_code`,
and `execution` fields.

| Operation | Profiles |
| --- | --- |
| `chat` | `text_response`, `image_response`, `audio_response` |
| `image_generation` | `text_to_image` |
| `image_edit` | `image_to_image` |
| `video_generation` | `text_to_video`, `image_to_video`, `video_to_video` |
| `speech` | `text_to_speech`, `lyrics_to_music`, `caption_to_audio` |
| `audio_generation` | `text_to_audio` |

`support` is `supported`, `unsupported`, or `unknown`. It describes an
implemented request contract for the selected model topology. Output modality
alone does not determine support: producing images does not establish editing,
and producing audio does not establish ordinary TTS. Internal decoder stages,
robot actions, segmentation, and depth estimation do not acquire one of these
operations merely by being present in a registry.

`exposure` is `enabled`, `disabled`, or `unknown`. It describes the initialized
endpoint and deployment policy. A supported model operation can have disabled
routes. An installed route can coexist with an unsupported model operation.
Operation exposure is enabled when at least one of its routes is enabled;
clients should also check the particular route they intend to call. For
example, multiple API workers disable the process-local asynchronous video
store while the synchronous video endpoint can remain enabled.

With `--stage-id` and no configured master, discovery remains available even
though full-pipeline HTTP requests are rejected and their WebSocket routes are
removed. It reports those routes as `disabled` using the same policy as request
dispatch. Model support remains separate from this deployment restriction;
`/v1/run` retains its existing access policy.

Each profile has its own support state, `required_inputs`, `outputs`, and route
references. It can include additional `constraints`. Required inputs describe
media and semantic inputs in addition to normal protocol fields; they do not
replace the endpoint's request schema. Check the profile as well as the
operation: a music model serving `/v1/audio/speech` can support
`lyrics_to_music` while rejecting `text_to_speech`. Audex TTA serves captions
through `caption_to_audio` on the speech endpoint. `/v1/audio/generate` has a
separate diffusion request contract.

`outputs` describes generated media modalities, including an audio track in a
video container. MiniMax-H3, LTX-2, Kandinsky6, and Wan S2V produce both
`video` and `audio`; Kandinsky6 also permits disabling audio per request.
`constraints.optional_outputs` identifies a modality that requires additional
request and checkpoint support; Cosmos3 sound generation is optional.

Missing declarations remain unknown. The built-in declarations distinguish
checkpoint-dependent paths and undeclared chat prompt contracts explicitly.
An external Diffusers pipeline or an older plugin without a declaration is
unknown. Clients should retain their existing manual configuration when
discovery is unknown or the endpoint is absent on an older server.

## Request constraints

The optional, typed `request` object adds input roles and implemented parameter
limits without changing `schema_version: 1`. Existing flat `constraints` and
`required_inputs` remain available. Missing facts mean unknown, including a
missing maximum; they do not mean zero or unlimited verified support.

`inputs` keys describe semantic roles, not necessarily literal request field
names. Use the endpoint's request schema to serialize inputs; a supported role
does not introduce a same-named HTTP field.

`profile.request` describes the model's implemented contract.
`profile.routes[].request` is the **complete effective contract for that route**,
including deployment and adapter limits. Clients use the selected route's
object directly. They must not inherit a model contract onto a route without
`request`, or combine facts from different routes. A route reference also has
its own `exposure`: a video model requiring reference audio can have an enabled
HTTP route and a disabled WebSocket profile.

| Field | Meaning |
| --- | --- |
| `inputs.<role>.support` | Whether this path consumes the role: `supported`, `unsupported`, or `unknown`. |
| `inputs.<role>.min_count`, `max_count` | Optional inclusive counts. `min_count: 0` means optional; an omitted maximum is unknown. |
| `required_any_of` | Every inner list requires at least one of its roles. All lists must be satisfied. |
| `parameters.<name>` | Optional `support`, scalar `type`, `enum`, inclusive `minimum`/`maximum`, and `step`. These describe accepted inputs, not quality recommendations. |
| `parameters.<name>.enum_normalization` | Optional string-enum comparison rule: `lower`, `title`, or `strip_lower`, matching the adapter's Python string normalization. Missing means exact comparison. |
| `mask` | Native mask semantics and its relationship to source images. See below. |
| `continuation` | Geometry for chaining video requests with `continue_from`. See [video continuation](#video-continuation). |
| `max_output_pixels` | Optional deployment limit from `--max-generated-image-size`, not a universal model resolution limit. |

Apply `enum_normalization` to the supplied string and each enum candidate only
for membership comparison; preserve the original request value. `strip_lower`
removes surrounding whitespace before lowercasing. Unknown rules are unknown
capability data, not permission to assume exact matching. Only string enums can
declare this field. Qwen3-TTS language uses `title`; Gepard voices use `lower`;
Audex and music placeholders use `strip_lower`. Empty placeholders
are included only where the actual adapter accepts them. An accepted placeholder
does not imply selectable voices.

Image `output_format` is a supported string without a closed enum. The existing
routes accept case-insensitive `png`, `jpeg`, `jpg`, and `webp`; unrecognized
strings select PNG for transparent editing backgrounds and JPEG otherwise.
Omitting the parameter retains the route's PNG default. Speech formats follow
the selected adapter: Gepard excludes `opus`, which its native sample rate
cannot encode.

For example, CosyVoice3's `required_any_of` is
`[["voice", "reference_audio"], ["voice", "reference_text"]]`: a registered voice
satisfies both groups; an inline reference needs both its audio and transcript.
Qwen3-TTS Base also accepts `speaker_embedding`. These are semantic role names;
the speech endpoint's wire fields remain `ref_audio`, `ref_text`, and
`speaker_embedding`.

### Images and native masks

The image-edit request behavior includes the following changes:

| Input | Behavior and compatibility |
| --- | --- |
| `mask_image` and `reference_image` form values | Multipart strings now bind as form fields and reach the handler, including data URIs and HTTP(S) URLs. Uploads remain supported. |
| Remote `image`, `url`, `mask_image`, and `reference_image` inputs | The shared `download_media_bytes` reader enforces public-address, byte and time limits after the image route checks `--allowed-media-domains`. An unset or empty list adds no domain restriction. Redirects and non-public addresses, including localhost, are rejected for every role. Use uploads or data URLs for private media. |
| Native mask and separate reference fields | HTTP 400 when the multi-stage route cannot forward them or a model explicitly declares them unsupported. The rejection identifies fields the selected path cannot consume. |
| Mask canvas | HTTP 400 when a declared mask contract's source-count limit or same-size requirement is violated, before generation. For Klein this requires one source image with the same dimensions as the mask. |

These checks preserve the source and mask pixels during loading. Model-specific
conversion remains with the model, and optional RGB normalization continues to
apply only to ordinary and reference images. A valid configured public model
alias is accepted; an incorrect model name is rejected before generation.

Image counts distinguish single-source editing from multiple reference images
within `image_to_image`; they do not create additional operation IDs. Z-Image
has a real single-image editing path. Klein permits up to four ordinary image
inputs. The effective maximum also honors the deployed image handler's limit.

Klein's native single-stage edit route additionally accepts `mask_image` and
`reference_image` as separate multipart uploads, data-URI form fields, or
HTTP(S) URLs. All remote image roles honor the deployment's
`--allowed-media-domains`; see [remote image access](image_edit_api.md#remote-image-access).
The latter is an independent conditioning reference, outside the ordinary
`image` list. When a mask is supplied, there must be exactly one ordinary source
image and its dimensions must match the mask. White edits, black preserves, and
the worker binarizes grayscale at 0.5. The discovery shape is:

```json
{
  "support": "supported",
  "source_role": "image",
  "max_source_count": 1,
  "white": "edit",
  "black": "preserve",
  "binarize_threshold": 0.5,
  "requires_same_size": true,
  "geometry": { "state": "unknown" },
  "source_resize": {
    "max_pixels": 1048576,
    "policy": "downscale_preserve_aspect_ratio"
  }
}
```

`geometry.multiple_of` is included only with `state: "known"`. It comes from
the existing initialized Klein postprocessor's VAE configuration. The value
is carried with the completed READY handshake, including remote replicas;
inline execution uses the same initialized hook. Discovery reads the current
local replica snapshots and returns unknown if any active replica lacks the
fact or disagrees. It does not load a VAE or read its configuration on query.

The source resize threshold is 1,048,576 pixels. It is not an output-size cap.
A client requiring pixel-aligned selection editing should use a source/output
canvas divisible by the reported multiple, with matching mask dimensions and
no source downscaling. It can preserve its existing composition workflow when
the geometry is unknown or those conditions are unmet.

Multi-stage image editing currently forwards ordinary images through chat and
cannot carry the two native fields. Supplying either now returns 400 before
media loading. Other built-in image owners explicitly exclude unimplemented
native mask/reference roles. For an external Diffusers backend the frontend
leaves these facts unknown; the worker rejects a supplied field when its loaded
pipeline signature cannot accept it, rather than silently discarding it.

### Video input roles

`image_to_video` and `video_to_video` identify broad input modes. They do not
establish whether an image pins the first frame or whether a video can be
edited with latent noise masks. Check the selected route's `request.inputs`:

| Role | Meaning |
| --- | --- |
| `first_frame` | Use of an image as a fixed first frame. On Wan I2V, this is a property of the existing `image` input, not a separately supplied input. |
| `source_video` | A source clip for latent editing or video refinement, separate from ordinary video conditioning. |
| `video_noise_mask` | A video latent noise mask; a scalar `0.0` is a supplied input. |
| `audio_noise_mask` | An audio latent noise mask; a scalar `0.0` is a supplied input. |

Explicit Wan I2V pipelines declare `first_frame` with at most one image. VACE
uses images as reference material and explicitly excludes `first_frame`; its
ordinary `image` and `video` contracts remain available.

For Wan I2V on `/v1/videos` and `/v1/videos/sync`, submit the image through
`input_reference` (an uploaded file) or `image_reference` (a JSON-encoded image
reference). The adapter forwards it as `multi_modal_data["image"]`, which Wan
uses as the first frame. `inputs.image` and `inputs.first_frame` describe the
same supplied image: their `max_count: 1` limits are not additive, and there is
no separately accepted `first_frame` HTTP field. `first_frame.min_count: 0`
does not remove the existing required `image` input.

H3 declares each of the three edit roles as optional (`min_count: 0`,
`max_count: 1`). Existing request validation still checks their combinations;
these declarations do not make editing fields mandatory for every V2V request.
H3's overall modes remain `unknown` because release task lists are worker-owned.
`task_type=t2va` and `fl2va` do not exclude V2V: source-video editing is separate
from reference-video conditioning. `ref2va` still excludes text-only generation.

HTTP routes check `supports_latent_mask_editing` for masked edits. Enabling
this option preserves the model's declared inputs. SeedVR2 supports
ordinary V2V but excludes all three edit fields. Regenerate H3
requires one clip uploaded as `source_video` for refinement and rejects both
noise masks. Its `video` and `source_video` entries describe the same clip.
The realtime video route excludes all three fields. TaoMate-R1 accepts
1 to 9 ordered images in `image_reference` over HTTP and WebSocket. These
are references and do not pin the first frame. The model generates video
with synchronized audio at 24 fps. Dimensions depend on the deployment.
HTTP and realtime routes continue to exclude native `last_frame` input.

An overall `unknown` video profile can still report known input support,
exclusions, and counts. Those facts survive route projection; they do not
promote the overall mode to `supported`. Missing role declarations stay unknown.

### Video continuation

`request.continuation` lets a client plan clip lengths before it chains
`/v1/videos` requests with `extra_params.continue_from`. MiniMax-H3 declares it
on its three video profiles; a missing block is unknown. With the default
serving options, the H3 block is:

```json
{
  "support": "supported",
  "fps": 24.0,
  "frame_grid": { "step": 17, "offset": 5 },
  "min_seconds": 4.0,
  "max_seconds": 15.0,
  "max_frames": 362,
  "max_timeline_seconds": 300.0,
  "continue_from_grid": { "step": 17, "offset": 0 },
  "overlap_grid": { "step": 17, "offset": 5 },
  "default_overlap_frames": 22,
  "audio_grid_frames": 3,
  "pin_modes": ["none", "video", "all"],
  "return_overlap": "supported",
  "continue_into": "unknown",
  "latent_store": { "capacity": 16, "persistent": false }
}
```

| Field | Meaning |
| --- | --- |
| `support` | Whether a request can name a completed `/v1/videos` job in `continue_from`. |
| `fps` | The fixed output frame rate. |
| `frame_grid` | Sampled windows are `step * n + offset` frames long. A requested length is snapped up to the grid. |
| `min_seconds`, `max_seconds` | Inclusive limits on a duration requested in seconds. A requested `num_frames` must last at least `min_seconds` and must not exceed `max_frames`. |
| `max_frames` | The longest sampled window, the first grid length at or above `max_seconds * fps`. |
| `max_timeline_seconds` | Limit on a chain's global timeline, from its first frame to the end of its last window. |
| `continue_from_grid` | Lengths a `continue_from` request returns. Another requested length is snapped up to `frame_grid` and returns that length less `frame_grid.offset`. |
| `overlap_grid`, `default_overlap_frames` | Accepted values of `extra_params.continue_overlap_frames`, and its default. |
| `audio_grid_frames` | The shortest frame span holding a whole number of audio latents: 3 frames and 5 latents for H3. Boundaries off this grid round to the nearest latent. |
| `pin_modes` | Accepted overlap pinning modes. `none` guides the overlap with the source latents without pinning it. |
| `return_overlap` | Whether a `continue_from` request can return its overlap frames instead of trimming them. |
| `continue_into` | Whether a request can also name the clip that follows it. |
| `latent_store` | `capacity` is the number of finished clips each DiT worker keeps, evicting the least recently used. `persistent` tells whether they survive a restart. |

A plain request's `num_frames`, snapped up to `frame_grid`, is the sampled
window. A `continue_from` request's `num_frames` counts the frames it returns.
The returned clip excludes the overlap, whose frames repeat the end of the
source, so a request for a length on `continue_from_grid` returns exactly that
many frames. The sampled window of overlap plus returned frames must not exceed
`max_frames`. With the H3 defaults, a 102-frame request samples a 124-frame
window and returns 102 frames; the longest continuation returns 340 frames.

The capacity is read from `--additional-config '{"latent_cache_clips": N}'`,
not from the current store. `0` disables the store, so `support` and
`continue_into` become `unsupported`. `persistent` is `true` when
`latent_cache_dir` in `--additional-config` names a directory and the capacity
is not `0`.
With `--kv-isolate`, `pin_modes` is `["none"]` and `continue_into` is
`unsupported`. Step execution also makes `continue_into` `unsupported`, and so
do the deployments that refuse its tail timeline guide: a `--cache-backend`
other than `none` and `cache_dit`, and a `--lora-path` fused with
`--lora-application startup-merge` at a nonzero `--lora-scale`.
Otherwise `continue_into` is `unknown`: the server refuses it with an
Open-H3-Regenerate adapter, a fused FastH3 Preview adapter or FastH3 V2
weights, and tells them apart only while it loads them. It also refuses a
request with `quality=high`, and on a `cache_dit` server one without
`quality`. A client can still send `continue_into` and handle the refusal.
Stages that disagree on any of these leave the field unknown.
`/v1/videos` and `/v1/videos/sync` carry the same block, although only an
asynchronous job can be continued later. On both, `support` and
`continue_into` are `unsupported` when the handler does not accept
`continue_from` or `continue_into`, or when the server runs more than one API
worker: jobs are process-local, so `/v1/videos` is then disabled and no job can
be named. The realtime video route leaves continuation unknown.

### Other operation families

| Family | Current source-backed facts and boundaries |
| --- | --- |
| `chat` | Declared text/media requirements and response modalities are preserved. Unspecified optional inputs and reference counts stay unknown; an image output does not imply an image-edit input contract. |
| `image_generation` | The image route accepts positive dimensions and output format; it has no image/mask/separate-reference mapping. Declared model limits cannot be widened by the route. |
| `video_generation` | The realtime WebSocket accepts image references only. Neither route maps native Wan `last_image`, so the optional offline last-frame role is excluded on these routes. MAGI-2 declares 125 frames, 12.5 fps, 10 seconds and its two native resolution modes. Joint audio output remains in `outputs`; optional audio remains in `constraints.optional_outputs`. |
| `speech` | Each TTS adapter owns its accepted reference, voice and instruction facts beside its request builder. Qwen language enums reflect actual input validation; the generic default language list is not promoted for other adapters. |
| `speech` music/caption profiles | MiniMax Music3/YuE2 require lyrics and style instructions, accept an empty or `default` voice placeholder, and exclude ordinary TTS reference controls. Audex TTA takes captions. MOSS variants separately expose reference cloning, sound-effect descriptions or voice-design instructions. |
| `audio_generation` | The diffusion audio handler maps a text caption and optional negative prompt. It has no lyrics/instruction pair, voice or reference-media mapping. |

FLUX.3 declares image responses through chat, text-to-image generation, and
image editing. Chat permits zero to ten reference images; edits require at
least one and apply the deployment's image limit. The image-generation route
does not accept reference images. Its current fixed image VAE requires output
dimensions divisible by 16, and each request produces one image. Native masks
and separate reference fields are unsupported. The loaded package selects CFG
or flow-map sampling: flow-map rejects explicit `guidance_scale` and nonempty
`negative_prompt`. Those parameter capabilities remain unknown to the frontend,
which does not read worker package configuration during discovery.

Voxtral reference-encoder availability is unknown when it has not already been
observed by the normal request path. Discovery does not issue the RPC used to
obtain it. Role facts do not replace the adapter's full request validator:
conditional transcript pairing and model-specific extra parameters remain
validated by the existing endpoint. Adding these facts does not create a
general-purpose form schema or promise inference quality.

## Execution observations

`execution.state` is `unpaused`, `paused`, or `unknown`. This observes the
frontend admission condition used by `AsyncOmni.generate`. A partial wake with
remaining sleeping memory tags is still paused. Clients can avoid submitting
new work until the applicable execution gate becomes unpaused.

`execution.scope` is `deployment` only when one API process serves the
deployment. Otherwise it is `worker`, so a paused observation must not disable
other API workers. Duplex session admission is a separate lifecycle and reports
unknown execution here. `observed_at` identifies when the observation was made.
An unpaused gate does not promise sufficient GPU memory, a healthy worker, or
successful generation; normal request errors remain authoritative.

If the optional execution observer raises an ordinary exception or returns an
invalid state, discovery still returns HTTP 200 with `execution.state: unknown`.
Model declarations, routes, stages, and input constraints remain available.
The server logs a deduplicated diagnostic; cancellation continues to propagate.
A later query can report a valid observation without restarting the server.

The query reads initialized declarations, route policy, local replica metadata,
and the local execution condition. It does not reload configuration, resolve a checkpoint, download
files, perform health RPCs, wake workers, or run generation.

## Maintaining model declarations

The immutable types and standard profiles live in
`vllm_omni/serving_capabilities.py`. A native model owns its declaration in its
`PipelineConfig.serving_capabilities`; a generic diffusion model owns it in
`DiffusionModelMetadata.serving_capabilities`. A resolver must select the
declaration along with its topology or checkpoint variant. The engine retains
the final resolver result for API initialization.

An optional `serving_capabilities_resolver` names a pure startup function with
signature `(declaration, resolved_stages) -> ServingCapabilities`. It consumes
the final stage fields already in memory, before API initialization. It must
not load a model, resolve paths, read checkpoint files, or perform RPCs. The
same field on diffusion metadata is copied to the generic diffusion topology.
Older plugins omit it and retain their existing behavior.

### Configuration-dependent contracts

| Model/configuration | Declaration and source |
| --- | --- |
| Qwen3-Omni audio-output branch | The existing HF-config resolver selects a full audio topology or the text-only topology. Both own separate declarations. See `model_executor/models/qwen3_omni/pipeline.py`. |
| Audex S2S / thinker-only / TTS / TTA | Decoder presence and the selected entry stage distinguish chat, ordinary speech, and caption-to-audio. See `tts_adapters/audex.py`, `tts_adapters/audex_tta.py`, and the Audex recipe. |
| MOSS-TTS / SoundEffect / VoiceGenerator | Startup uses the same variant dispatch as the speech adapter. SoundEffect requires `ambient_sound`; VoiceGenerator requires text and `instructions`; ordinary TTS requires reference audio or a registered voice. See `tts_adapters/moss_tts.py`. |
| MiniMax-H3 FL2VA / Ref2VA | `ref2va` excludes text-only generation. T2VA/FL2VA retain unknown V2V because source-video editing is implemented. Other modes remain unknown with `worker_checkpoint_tasks_unavailable`: the release task list is held only by the worker. See `diffusion/models/minimax_h3/pipeline_minimax_h3.py`. |
| Cosmos3 normal / distilled / Edge | T2I and I2V are common modes. T2V and V2V are unknown with `worker_scheduler_mode_unavailable`, because the frontend does not own the loaded scheduler/backbone mode. Policy deployments have a separate action-only declaration. See `diffusion/models/cosmos3/pipeline_cosmos3.py`. |
| Wan generic / explicit I2V / TI2V | Generic I2V requires checkpoint `expand_timesteps`; explicit task-specific pipelines have separate declarations. See the Wan pipeline definitions. |
| Lance image / video checkpoint | The existing checkpoint resolver selects the matching declaration. I2V is unsupported for the video checkpoint: the HTTP adapter fills the internal `multi_modal_data["image"]` key, while Lance reads `multi_modal_data["first_frame"]`. These are model-internal keys, not HTTP field names; discovery does not add the missing adapter mapping. Its image-generation and editing contracts remain unknown. See `config/config_factory.py` and the Lance pipeline. |
| Thinker followed by a separate TTS model | A downstream talker does not establish the standalone speech input contract. Aura, JoyAI, and complete Ming Omni topologies retain chat audio; their standalone TTS deployments declare speech separately. |

MiniMax-H3-Image also keeps its image-response, text-to-image and image-edit
profiles unknown with `worker_checkpoint_tasks_unavailable`: the worker reads
the release's `t2i`/`edit` task subset. Its existing 16-reference input limit
is unchanged. Haru's realtime conversation and Praxis1's robot-action payload
are outside the six standard operation contracts; neither is inferred to
support ordinary speech or video generation from its internal modalities.
LFM3-Audio inherits the corresponding full or text-only LFM3-Omni declaration.

These are source-derived contracts, not per-checkpoint inference benchmarks.

`declare_capabilities` declares a complete set: omitted standard profiles are
explicitly unsupported. Use a reasoned unknown profile when an actual branch
cannot be established from resolved configuration. A plugin with a partial
declaration can construct `ServingCapabilities` directly; omitted operations
then stay unknown. Every built-in declaration includes repository-relative
source references for review. Those references are not returned to clients.

Typed request facts live in `vllm_omni/request_capabilities.py`. They remain
serializable dataclasses so `PipelineConfig` JSON serialization is unchanged.
Diffusion owners attach facts to their profiles; speech adapters implement
`get_request_constraints()` using only their initialized state. Adapter methods
must not call `load_capabilities()`, tokenizers, filesystem readers or RPCs.
The serving projection applies the actual route's restrictions once at app
initialization. Optional runtime geometry uses `ServingPostProcess` and
`RuntimeServingMetadata`; a pipeline without these retains unknown geometry.

`entrypoints/openai/serving_policy.py` owns handler selection and the deployment
conditions shared by discovery and the HTTP/WebSocket guards. Callers retain
their original rejection status, message, and ordering. In particular, an
asynchronous video job can be accepted and then fail its video-stage check
during execution; discovery does not move that check into task submission.
Unrecognized extension routes remain unknown. Startup reads initialized
application state and diffusion configuration directly, without constructing
an HTTP request.

Adding a supported model requires updating its declaration and the relevant
positive and negative regression cases. Registry coverage tests ensure aliases
reach declarations without importing concrete diffusion model implementations.

```bash
pytest tests/config/test_serving_capabilities.py \
  tests/entrypoints/openai_api/test_serving_capabilities.py \
  tests/entrypoints/openai_api/test_request_capabilities.py \
  tests/diffusion/test_startup_serving_metadata.py \
  -m cpu --run-level=core_model
```

These tests need the normal vLLM-Omni Python dependencies and a compatible vLLM
installation. They run on CPU with local engine/config fixtures and no model
weights. Generation quality and device memory measurements belong to model
inference tests.
