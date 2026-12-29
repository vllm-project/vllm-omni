// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export function realtimeURL(endpoint, model) {
  if (!endpoint.trim()) throw Error('请输入 WebSocket 地址')
  const url = new URL(endpoint, location.href)
  if (url.protocol === 'http:') url.protocol = 'ws:'
  if (url.protocol === 'https:') url.protocol = 'wss:'
  if (!['ws:', 'wss:'].includes(url.protocol) || !model.trim()) throw Error('请输入有效的 WebSocket 地址和模型名')
  url.searchParams.set('model', model)
  url.searchParams.set('duplex', '1')
  url.searchParams.set('autostart', '0')
  return url
}

function pcm64(pcm) {
  const bytes = new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength)
  let binary = ''
  for (let i = 0; i < bytes.length; i += 4096) binary += String.fromCharCode(...bytes.subarray(i, i + 4096))
  return btoa(binary)
}

const silentAudio = pcm64(new Int16Array(16000))

export function observation(index, frame, pcm) {
  return {
    type: 'input_audio_buffer.append', format: 'pcm16', sample_rate_hz: 16000,
    audio: pcm ? pcm64(pcm) : silentAudio, duration_ms: 1000, audio_end_ms: index * 1000,
    ...(frame ? {video_frames: [frame]} : {}),
  }
}

export function isSessionError(event) {
  return event.type === 'error' && event.error?.code !== 'invalid_tool_call'
}

export function inputFailed(event, ignoreCancellation = false) {
  const failed = decision => decision === 'cancelled' ? !ignoreCancellation
    : ['aborted', 'timed_out', 'dropped', 'rejected'].includes(decision)
  return failed(event.decision) || event.units?.some(unit => failed(unit.decision))
}

export function nextCall(event, seen) {
  const call = event.type === 'response.function_call_arguments.done' ? event
    : event.type === 'response.output_item.done' && event.item?.type === 'function_call' ? event.item : null
  if (!call?.name || !call.call_id || seen.has(call.call_id)) return null
  seen.add(call.call_id)
  return call
}

export function toolResult(call, result) {
  return {type: 'conversation.item.create', item: {
    type: 'function_call_output', call_id: call.call_id, output: JSON.stringify(result),
  }}
}
