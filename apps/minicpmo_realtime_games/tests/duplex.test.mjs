// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict'
import test from 'node:test'
import {isSessionError, observation, realtimeURL} from '../web/duplex.mjs'

test('both games use duplex without autostart and preserve the served alias', t => {
  const location = {href: 'https://localhost:7865/2048/'}
  Object.defineProperty(globalThis, 'location', {value: location, configurable: true})
  t.after(() => { delete globalThis.location })
  for (const endpoint of ['/v1/realtime', 'wss://localhost:7865/v1/realtime?autostart=1']) {
    const url = realtimeURL(endpoint, 'a/b')
    assert.equal(url.origin, 'wss://localhost:7865')
    assert.equal(url.pathname, '/v1/realtime')
    assert.deepEqual(Object.fromEntries(url.searchParams), {model: 'a/b', duplex: '1', autostart: '0'})
  }
  assert.throws(() => realtimeURL('', 'a/b'))
  assert.throws(() => realtimeURL('file:///v1/realtime', 'a/b'))
})

test('an observation encodes only the given PCM view and can resume silence', () => {
  const pcm = new Int16Array(16002).fill(1234).subarray(1, 16001)
  const frame = observation(2, 'jpeg', pcm)
  assert.equal(frame.audio_end_ms, 2000)
  assert.equal(frame.duration_ms, 1000)
  assert.deepEqual(frame.video_frames, ['jpeg'])
  assert.deepEqual(Buffer.from(frame.audio, 'base64'), Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength))
  assert.deepEqual(Buffer.from(observation(3, 'jpeg').audio, 'base64'), Buffer.alloc(32000))
})

test('a malformed model call can be skipped without hiding session errors', () => {
  assert(!isSessionError({type:'error', error:{code:'invalid_tool_call'}}))
  assert(isSessionError({type:'error', error:{code:'resource_exhausted'}}))
  assert(isSessionError({type:'error', code:'backend_unavailable'}))
})
