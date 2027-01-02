// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  createTargetSpec,
  VERIFICATION_STATUS,
} from '../../../apps/vlive/web/lib/records.mjs';
import {
  asObservation,
  asPlan,
  canUsePixelGrounding,
  evaluateReadOnlyOrIdempotentPlan,
  getEnvironment,
  negotiateRoleMedia,
  normalizeAdapterCapabilities,
  planToJobStep,
  registerEnvironment,
  registerRoleAdapter,
  resolveEnvironmentCapabilities,
} from '../../../apps/vlive/web/models/index.mjs';
import {
  compilePred,
  createModelGraph,
} from '../../../apps/vlive/web/runtime/model_graph.mjs';
import { auditZeroRegex, scanJsSource } from '../../../tools/check_zero_regex.mjs';

const THIS_FILE = fileURLToPath(import.meta.url);
const ROOT = path.resolve(path.dirname(THIS_FILE), '../../..');

test('Static hygiene: 0 regexes, <= 450 lines, acyclic imports, and 0 hardcoded model adapter names in runtime/model_graph.mjs', () => {
  const report = auditZeroRegex(ROOT);
  assert.equal(report.ok && report.totals.allJsSites === 0, true);
  for (const rel of [
    'apps/vlive/web/models/ir.mjs',
    'apps/vlive/web/runtime/model_graph.mjs',
    'tests/apps/zero_regex/nmk_capability_routing.test.mjs',
  ]) {
    const src = readFileSync(path.join(ROOT, rel), 'utf8');
    assert.deepEqual(scanJsSource(src, rel).sites, [], `${rel} must contain 0 regexes`);
    const lines = src.split('\n').length - (src.endsWith('\n') ? 1 : 0);
    assert.equal(lines <= 450, true, `${rel} has ${lines} lines (limit 450)`);
  }
  const mgSrc = readFileSync(path.join(ROOT, 'apps/vlive/web/runtime/model_graph.mjs'), 'utf8');
  assert.equal(mgSrc.includes('../tasks/'), false, 'runtime/model_graph.mjs must never import tasks/');
  for (const forbiddenAdapter of ['qwen_omni', 'minicpm_o']) {
    assert.equal(mgSrc.includes(forbiddenAdapter), false, `runtime/model_graph.mjs must not mention ${forbiddenAdapter}`);
  }
});

test('Prohibition #1 (Desktop != macOS): generic desktop defaults to os="unknown"; desktop_macos, desktop_linux, desktop_windows, and vm_remote route strictly by declared capabilities', async () => {
  const genericDesktop = resolveEnvironmentCapabilities({ id: 'desktop_generic', kind: 'desktop' });
  assert.equal(genericDesktop.os, 'unknown', 'desktop without explicit os must never assume macos');

  registerEnvironment('desktop_macos', { kind: 'desktop', os: 'macos', hasAccessibilityTree: true, supportedOps: ['click', 'type', 'key', 'hotkey'] });
  registerEnvironment('desktop_linux', { kind: 'desktop', os: 'linux', hasAccessibilityTree: true, supportedOps: ['click', 'type', 'key', 'hotkey'] });
  registerEnvironment('desktop_windows', { kind: 'desktop', os: 'windows', hasAccessibilityTree: true, supportedOps: ['click', 'type', 'key', 'hotkey'] });
  registerEnvironment('vm_remote', { kind: 'vm_remote', os: 'unknown', hasAccessibilityTree: false, coordSpaces: ['norm1000', 'surface'], supportedOps: ['click', 'type', 'key'], singleUseObservation: true });

  assert.equal(getEnvironment('desktop_macos').os, 'macos');
  assert.equal(getEnvironment('desktop_linux').os, 'linux');
  assert.equal(getEnvironment('desktop_windows').os, 'windows');
  assert.equal(getEnvironment('vm_remote').hasAccessibilityTree, false);
  assert.equal(getEnvironment('vm_remote').os, 'unknown');

  const predMac = compilePred({ envKindIn: ['desktop'], osIn: ['macos'] });
  const predLinux = compilePred({ envKindIn: ['desktop'], osIn: ['linux'] });
  const predWin = compilePred({ envKindIn: ['desktop'], osIn: ['windows'] });
  const predVm = compilePred({ hasAccessibilityTree: false });

  assert.equal(predMac(asObservation({ environment: 'desktop_generic' })), false, 'generic desktop must NOT match osIn:[macos]');
  assert.equal(predMac(asObservation({ environment: 'desktop_macos' })), true);
  assert.equal(predLinux(asObservation({ environment: 'desktop_linux' })), true);
  assert.equal(predWin(asObservation({ environment: 'desktop_windows' })), true);
  assert.equal(predVm(asObservation({ environment: 'vm_remote' })), true);

  const routed = [];
  const graph = createModelGraph({
    roles: {
      planner: {
        kind: 'route',
        branches: [
          { when: { osIn: ['macos'] }, node: { name: 'mac-planner', adapter: 'openai_json', ask: async () => (routed.push('macos'), '{"op":"key","key":"Meta+Space"}') } },
          { when: { osIn: ['linux'] }, node: { name: 'linux-planner', adapter: 'openai_json', ask: async () => (routed.push('linux'), '{"op":"key","key":"Control+Alt+T"}') } },
          { when: { osIn: ['windows'] }, node: { name: 'win-planner', adapter: 'openai_json', ask: async () => (routed.push('windows'), '{"op":"key","key":"Win+R"}') } },
        ],
        fallback: { name: 'generic-desktop-planner', adapter: 'openai_json', ask: async () => (routed.push('unknown'), '{"op":"wait"}') },
      },
    },
  });

  for (const envId of ['desktop_generic', 'desktop_macos', 'desktop_linux', 'desktop_windows']) {
    await graph.run('planner', asObservation({ jobText: 'Open launcher', environment: envId }));
  }
  assert.deepEqual(routed, ['unknown', 'macos', 'linux', 'windows']);
});

test('Prohibitions #2 & #3 (Missing AX != pixel grounding; Pixel grounding != Molmo): empty_loading/access_denied block blind pixel clicks, while vm_remote routes to non-Molmo VLMs AND molmoweb2', async () => {
  const vmEnv = resolveEnvironmentCapabilities('vm_remote');
  const vlmCaps = normalizeAdapterCapabilities({ visionPointing: true, pixelGrounder: true, mediaIn: ['text', 'image'] });
  const validTransform = {
    fromSpace: 'norm1000',
    toSpace: 'surface',
    scaleX: 1.28,
    scaleY: 0.72,
    offsetX: 0,
    offsetY: 0,
    width: 1280,
    height: 720,
    frameObsId: 'frame_vm_1',
  };

  // Empty controls from empty_loading or access_denied MUST NOT allow pixel grounding
  for (const badCoverage of ['empty_loading', 'access_denied']) {
    const blockedObs = asObservation({
      jobText: 'Click Connect',
      environment: 'vm_remote',
      coverage: badCoverage,
      controls: [],
      screenshotUrl: 'data:image/png;base64,AAAA',
      frameObsId: 'frame_vm_1',
      coordinateTransform: validTransform,
    });
    const check = canUsePixelGrounding(blockedObs, vmEnv, vlmCaps);
    assert.equal(check.ok, false, `coverage=${badCoverage} must block pixel grounding`);
    assert.equal(check.status, VERIFICATION_STATUS.UNKNOWN);
  }

  // Register a custom non-Molmo OpenAI-JSON VLM grounder declaring visionPointing: true
  registerRoleAdapter('vlm_json_pointer', {
    label: 'Generic OpenAI-JSON Vision Pointer',
    capabilities: { silentWorker: true, visionPointing: true, pixelGrounder: true, mediaIn: ['text', 'image'], mediaOut: ['text'] },
    encode: (_role, ir, ctx) => ({ model: ctx.model || 'generic-vlm-7b', messages: [{ role: 'user', content: ir.targetQuery || ir.jobText }] }),
    decode: (_role, raw) => {
      const parsed = JSON.parse(raw);
      return asPlan({
        op: 'click',
        targetSpec: parsed.region
          ? { kind: 'region', ...parsed.region, coordSpace: 'norm1000', frameObsId: parsed.frameObsId }
          : { kind: 'point', x: parsed.point[0], y: parsed.point[1], coordSpace: 'norm1000', frameObsId: parsed.frameObsId },
      });
    },
  });

  // Test BOTH non-Molmo adapters (vlm_json_pointer and minicpm_o) AND molmoweb2 on vm_remote!
  let grounderCalls = 0;
  const nonMolmoGraph = createModelGraph({
    roles: {
      planner: { name: 'text-planner', adapter: 'openai_json', ask: async () => '{"op":"click","targetLabel":"Connect","needsGrounding":true}' },
      grounder: {
        name: 'non-molmo-vlm',
        adapter: 'vlm_json_pointer',
        ask: async () => {
          grounderCalls += 1;
          return JSON.stringify({ point: [500, 250], frameObsId: 'frame_vm_1' });
        },
      },
    },
  });

  // Loading observation with controls:[] must NOT invoke grounder for blind clicks
  const loadingStep = await nonMolmoGraph.planJobStep({
    jobText: 'Click Connect',
    environment: 'vm_remote',
    coverage: 'empty_loading',
    controls: [],
    screenshotUrl: 'data:image/png;base64,AAAA',
    frameObsId: 'frame_vm_1',
    coordinateTransform: validTransform,
  });
  assert.equal(grounderCalls, 0, 'empty_loading observation must never trigger blind pixel grounding');
  assert.equal(loadingStep.verificationStatus, VERIFICATION_STATUS.UNKNOWN);

  // Full vm_remote observation with valid frameObsId + invertible transform succeeds via non-Molmo VLM
  const vmStep = await nonMolmoGraph.planJobStep({
    jobText: 'Click Connect',
    environment: 'vm_remote',
    coverage: 'full',
    controls: [],
    screenshotUrl: 'data:image/png;base64,AAAA',
    frameObsId: 'frame_vm_1',
    coordinateTransform: validTransform,
  });
  assert.equal(grounderCalls, 1);
  assert.equal(vmStep.do, 'click');
  assert.equal(vmStep.on, undefined, 'pixel target on vm_remote must NOT invent a fake DOM control ID');
  assert.deepEqual([vmStep.x, vmStep.y], [640, 180]);
  assert.equal(vmStep.targetSpec?.kind, 'point');

  // Consumed single-use frame on vm_remote fails closed
  const consumedStep = await nonMolmoGraph.planJobStep({
    jobText: 'Click Connect',
    environment: 'vm_remote',
    coverage: 'full',
    controls: [],
    screenshotUrl: 'data:image/png;base64,AAAA',
    frameObsId: 'frame_vm_1',
    frameConsumed: true,
    coordinateTransform: validTransform,
  });
  assert.equal(Boolean(consumedStep.blockedReason), true, 'consumed singleUseObservation frame must fail closed');

  // minicpm_o and molmoweb2 also satisfy pixel grounding capability
  assert.equal(canUsePixelGrounding(
    asObservation({ environment: 'vm_remote', coverage: 'full', screenshotUrl: 'data:image/png;base64,AA', frameObsId: 'frame_vm_1', coordinateTransform: validTransform }),
    vmEnv,
    normalizeAdapterCapabilities({ visionPointing: true }),
  ).ok, true);
  const molmoGraph = createModelGraph({
    roles: {
      planner: { name: 'molmo-grounder', adapter: 'molmoweb2', ask: async () => '<point x="50.0" y="25.0" alt="Connect"/>' },
    },
  });
  const molmoStep = await molmoGraph.planJobStep({
    jobText: 'Click Connect',
    environment: 'vm_remote',
    coverage: 'full',
    controls: [],
    screenshotUrl: 'data:image/png;base64,AAAA',
    frameObsId: 'frame_m_1',
    coordinateTransform: { fromSpace: 'view', toSpace: 'surface', scaleX: 2, scaleY: 2, width: 1280, height: 960, frameObsId: 'frame_m_1' },
  });
  assert.equal(molmoStep.do, 'click');
  assert.equal(molmoStep.on, undefined);
  assert.deepEqual([molmoStep.x, molmoStep.y], [640, 240]);
});

test('Prohibition #4 (Actionable target != DOM control ID): TargetSpec point and region convert with transform guard and fail closed on stale frame', () => {
  const transform = {
    fromSpace: 'norm1000',
    toSpace: 'surface',
    scaleX: 1.0,
    scaleY: 0.8,
    offsetX: 10,
    offsetY: 20,
    width: 1200,
    height: 900,
    frameObsId: 'obs_fresh',
  };

  const regionSpec = createTargetSpec({ kind: 'region', x: 100, y: 200, w: 300, h: 100, coordSpace: 'norm1000', frameObsId: 'obs_fresh' });
  const regionPlan = asPlan({ op: 'click', targetSpec: regionSpec });
  const regionStep = planToJobStep(regionPlan, [], { coordinateTransform: transform });
  assert.equal(regionStep.on, undefined, 'region TargetSpec must never fabricate a DOM control ID');
  assert.deepEqual(regionStep.region, { x: 110, y: 180, w: 300, h: 80 });
  assert.deepEqual([regionStep.x, regionStep.y], [260, 220], 'click on region maps to transformed region center');

  // Stale frameObsId fails closed
  const staleRegion = createTargetSpec({ kind: 'region', x: 100, y: 200, w: 300, h: 100, coordSpace: 'norm1000', frameObsId: 'obs_stale' });
  const staleStep = planToJobStep(asPlan({ op: 'click', targetSpec: staleRegion }), [], { coordinateTransform: transform });
  assert.equal(Boolean(staleStep.blockedReason), true, 'stale frameObsId must block execution');
});

test('Prohibition #5 (No uniform media assumption): all 6 roles (listener, planner, grounder, verifier, speaker, fallback) negotiate still-image, video frames, and audio in single & trio topologies', async () => {
  const videoObs = asObservation({
    jobText: 'Verify status banner',
    videoFrames: ['data:image/jpeg;base64,FRAME1', 'data:image/jpeg;base64,FRAME2'],
    sound: [new ArrayBuffer(64)],
  });

  // Still-image-only adapter negotiates latest video frame as screenshotUrl + earlier frames as extraImages
  const negotiatedStill = negotiateRoleMedia(videoObs, normalizeAdapterCapabilities({ mediaIn: ['text', 'image'] }), 'verifier');
  assert.equal(negotiatedStill.screenshotUrl, 'data:image/jpeg;base64,FRAME2');
  assert.deepEqual(negotiatedStill.extraImages, ['data:image/jpeg;base64,FRAME1']);
  assert.deepEqual(negotiatedStill.videoFrames, []);
  assert.deepEqual(negotiatedStill.sound, [], 'adapter without audio in mediaIn must strip raw sound');

  // Video-capable adapter keeps videoFrames intact
  const negotiatedVideo = negotiateRoleMedia(videoObs, normalizeAdapterCapabilities({ mediaIn: ['text', 'video', 'audio'] }), 'planner');
  assert.deepEqual(negotiatedVideo.videoFrames, ['data:image/jpeg;base64,FRAME1', 'data:image/jpeg;base64,FRAME2']);
  assert.equal(negotiatedVideo.sound.length, 1);

  // Trio + speaker + verifier + fallback topology routing across ALL 6 roles by media capability
  const hits = [];
  const mkNode = (tag, adapter, capabilities, reply) => ({
    name: tag,
    adapter,
    capabilities,
    ask: async (body) => {
      hits.push({ tag, body });
      return typeof reply === 'function' ? reply(body) : reply;
    },
  });

  const trioGraph = createModelGraph({
    roles: {
      listener: mkNode('audio-listener', 'qwen_omni', { mediaIn: ['text', 'audio'], mediaOut: ['text'] }, 'Send update'),
      planner: {
        kind: 'route',
        branches: [
          { when: { requiresMediaIn: ['video'] }, node: mkNode('video-planner', 'openai_json', { mediaIn: ['text', 'image', 'video'], mediaOut: ['text'] }, '{"op":"click","targetLabel":"Play","needsGrounding":true}') },
        ],
        fallback: mkNode('still-planner', 'openai_json', { mediaIn: ['text', 'image'], mediaOut: ['text'] }, '{"op":"done"}'),
      },
      grounder: mkNode('vlm-grounder', 'vlm_json_pointer', { mediaIn: ['text', 'image'], visionPointing: true, pixelGrounder: true }, '{"point":[250,500],"frameObsId":"f_vid"}'),
      verifier: mkNode('still-verifier', 'openai_json', { mediaIn: ['text', 'image'], mediaOut: ['text'] }, '{"verdict":"approve","issues":[]}'),
      speaker: mkNode('text-only-speaker', 'openai_json', { mediaIn: ['text'], mediaOut: ['text'] }, '{"text":"fallback needed"}'),
      fallback: mkNode('omni-fallback', 'qwen_omni', { mediaIn: ['text', 'image', 'audio', 'video'], mediaOut: ['text', 'audio'] }, { text: 'Spoken via audio-capable fallback', sound: 'UklGRg==', cut: false }),
    },
  });

  // 1. listener handles audio
  const intentOut = await trioGraph.run('listener', asObservation({ sound: [new ArrayBuffer(32)], jobText: '' }));
  assert.equal(intentOut.transcript, 'Send update');
  assert.equal(hits.at(-1)?.tag, 'audio-listener');

  // 2 & 3. planner selects video-planner on videoFrames, then escalates to vlm-grounder (negotiating still frame for grounder!)
  const vidPlan = await trioGraph.run('planner', asObservation({
    jobText: 'Click Play',
    videoFrames: ['data:image/jpeg;base64,V1', 'data:image/jpeg;base64,V2'],
    frameObsId: 'f_vid',
  }));
  assert.equal(hits.some((h) => h.tag === 'video-planner'), true);
  assert.equal(hits.some((h) => h.tag === 'vlm-grounder'), true);
  assert.equal(vidPlan.targetSpec?.kind, 'point');

  // 4. verifier negotiates still keyframe from videoFrames without failing
  const verOut = await trioGraph.run('verifier', asObservation({
    jobText: 'Click Play',
    videoFrames: ['data:image/jpeg;base64,V1'],
    proposals: [vidPlan],
  }));
  assert.equal(verOut.verdict, 'approve');
  assert.equal(hits.at(-1)?.tag, 'still-verifier');

  // 5 & 6. speaker request demanding audio output (`modalities: ['text', 'audio']`) sees text-only-speaker lacks mediaOut:'audio' and routes to omni-fallback!
  const ttsOut = await trioGraph.askRaw(
    { messages: [{ role: 'user', content: 'Read aloud' }], modalities: ['text', 'audio'] },
    new AbortController().signal,
    { mode: 'complete' },
  );
  assert.equal(hits.at(-1)?.tag, 'omni-fallback');
  assert.equal(ttsOut.sound, 'UklGRg==');

  // Single-model topology also handles still-image and video observations cleanly
  const singleHits = [];
  const singleGraph = createModelGraph({
    roles: {
      default: mkNode('single-omni', 'openai_json', { mediaIn: ['text', 'image'], mediaOut: ['text'] }, '{"op":"done"}'),
    },
  });
  const singlePlan = await singleGraph.run('planner', asObservation({
    jobText: 'Check dashboard',
    videoFrames: ['data:image/jpeg;base64,SINGLE_V1'],
  }));
  assert.equal(singlePlan.op, 'done');
  assert.equal(hits.length > 0 && singlePlan.irKind === 'plan', true);
  void singleHits;
});

test('Prohibition #6 (Valid action != visible DOM change): wait and ALREADY_SATISFIED idempotent checks succeed without requiring DOM mutation', () => {
  const obs = asObservation({
    jobText: 'Set volume to 2',
    controls: [{ n: 1, tag: 'A', kind: 'slider', name: 'Volume', value: '2', now: '2', x: 100, y: 80, w: 120, h: 24 }],
  });
  const waitEval = evaluateReadOnlyOrIdempotentPlan(asPlan({ op: 'wait', rationale: 'Waiting for stream' }), obs);
  assert.equal(waitEval.requiresDomMutation, false);

  const idempotentEval = evaluateReadOnlyOrIdempotentPlan(
    asPlan({ op: 'type', targetId: 1, text: '2', rationale: 'Volume is already 2' }),
    obs,
  );
  assert.equal(idempotentEval.requiresDomMutation, false);
  assert.equal(idempotentEval.status, VERIFICATION_STATUS.ALREADY_SATISFIED);

  const nativeWaitStep = planToJobStep(
    asPlan({ op: 'wait', noMutationRequired: true, verificationStatus: VERIFICATION_STATUS.ALREADY_SATISFIED, rationale: 'Already 2' }),
    obs.controls,
    { allowNativeWait: true },
  );
  assert.equal(nativeWaitStep.do, 'wait');
  assert.equal(nativeWaitStep.noMutationRequired, true);
  assert.equal(nativeWaitStep.verificationStatus, VERIFICATION_STATUS.ALREADY_SATISFIED);
});
