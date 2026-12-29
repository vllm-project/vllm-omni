// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import {agentClick, clickAt} from '../click.mjs'
import {Round, ROUND, names, fruitNames, BOMB} from './engine.mjs'
import {colorNames, targetFor, taskFor} from './targets.mjs'
import {Painter, loaded} from './painter.mjs'
import {replay, voiceReplay} from './recording.mjs'
import {RealtimePlayer} from './realtime.mjs'
import {VoicePlayback} from '../playback.mjs'

const $ = id => document.getElementById(id)
const panel = $('panel'), field = $('field')
const settings = key => {
  try { return localStorage.getItem('slice55.' + key) } catch { return null }
}
const save = (key, value) => {
  try { localStorage.setItem('slice55.' + key, value) } catch {}
}
let mode = 'home', round, painter, ai, frameId, lastFrame, drag, audio, connecting = false
let sound = settings('sound') !== 'off'
let best = Number(settings('best')) || 0
$('best').textContent = best
const localEndpoint = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/v1/realtime'
$('endpoint').value = localEndpoint
$('model').value = settings('model') || 'minicpmo-5.5'
const pickers = [$('target'), $('liveTarget')]
let selected = ''
for (const picker of pickers) {
  for (const [label, names] of [['按水果', fruitNames], ['按果皮颜色', colorNames]]) {
    const group = document.createElement('optgroup')
    group.label = label
    for (const name of names) group.append(new Option(picker === $('target') ? name : taskFor(name), name))
    picker.append(group)
  }
  picker.add(new Option('自定义组合…', 'custom'))
  picker.onchange = () => {
    if (picker.value !== 'custom') return selectGoal(picker.value)
    picker.value = selected
    $('expression').value = ''
    updateMatches()
    $('custom').showModal()
    $('expression').focus()
  }
}
function selectGoal(label, voice = false) {
  const live = mode === 'playing' && round.mode === 'ai'
  if ((voice && !live) || (label && !targetFor(label))) return false
  if (voice) $('custom').close()
  selected = label
  for (const picker of pickers) {
    picker.querySelector('[data-custom]')?.remove()
    if (label && !fruitNames.includes(label) && !colorNames.includes(label)) {
      const option = new Option(picker === $('target') ? label : taskFor(label), label)
      option.dataset.custom = ''
      picker.add(option)
    }
    picker.value = label
  }
  if (live) {
    round.target = label
    $('hint').textContent = ''
    if (!voice) ai.changeTask(taskFor(label))
    $('log').textContent = (voice ? '听到了，' : '目标已设置，') + taskFor(label)
  } else syncConnect()
  return true
}
function updateMatches() {
  const rule = targetFor($('expression').value, targetFor(selected))
  $('apply').disabled = !rule
  $('matches').textContent = rule ? '会切中 ' + rule.kinds.map(i => fruitNames[i]).join('、')
    : $('expression').value ? '无法匹配，请选择示例或修改条件。' : '点上方示例试一试'
  return rule
}
$('expression').oninput = updateMatches
for (const button of $('examples').children) button.onclick = () => {
  $('expression').value = button.textContent
  updateMatches()
}
$('customForm').onsubmit = e => {
  e.preventDefault()
  const rule = updateMatches()
  if (!rule) return
  $('custom').close()
  selectGoal(rule.label)
}
$('cancelRule').onclick = () => $('custom').close()

for (let i = 0; i < 25; i++) {
  const star = document.createElement('i')
  const size = 9 + Math.random()*23
  star.style.cssText = 'left:' + Math.random()*100 + '%;top:' + (i < 15 ? 62 + Math.random()*35 : 12 + Math.random()*43) +
    '%;width:' + size + 'px;height:' + size + 'px;animation-delay:-' + Math.random()*8 + 's'
  $('glints').append(star)
}

function unlock(voice = false) {
  if ((!sound && !voice) || !window.AudioContext) return
  audio ??= new AudioContext()
  if (audio.state === 'suspended') audio.resume().catch(() => {})
}
function effect(type) {
  if (!sound || !audio) return
  const boom = type === 'bomb'
  const len = boom ? .45 : type === 'slice' ? .15 : .055
  const buf = audio.createBuffer(1, Math.ceil(audio.sampleRate*len), audio.sampleRate)
  const samples = buf.getChannelData(0)
  for (let i=0; i<samples.length; i++) samples[i] = Math.random()*2-1
  const source = audio.createBufferSource()
  const filter = audio.createBiquadFilter()
  const gain = audio.createGain()
  const t = audio.currentTime
  source.buffer = buf
  filter.type = boom ? 'lowpass' : 'bandpass'
  filter.frequency.setValueAtTime(boom ? 580 : 3500, t)
  filter.frequency.exponentialRampToValueAtTime(boom ? 65 : 410,t+len)
  gain.gain.setValueAtTime(boom ? .9 : .24,t)
  gain.gain.exponentialRampToValueAtTime(.001,t+len)
  source.connect(filter).connect(gain).connect(audio.destination)
  source.start()
}
function soundIcon() {
  $('sound').setAttribute('aria-label', sound ? '关闭音效' : '开启音效')
  $('sound').querySelector('use').setAttribute('href', sound ? '#i-sound' : '#i-mute')
}
soundIcon()
$('sound').onclick = () => {
  sound = !sound
  save('sound', sound ? 'on' : 'off')
  soundIcon()
  unlock()
  effect('click')
}
function show(section, heading) {
  for (const tab of ['guide','setup','break']) $(tab).hidden = tab !== section
  $('heading').textContent = heading
  if (!panel.open) panel.showModal()
  panel.scrollTop = 0
}
const modelMessages = {
  queued: '正在排队等待 GPU，分配后会自动加载模型。',
  loading: '正在加载模型，就绪后即可开始。',
  ready: '本地模型已就绪',
  unavailable: '推理服务暂时不可用，正在自动重试。',
  offline: '本地推理服务未启动。启动后这里会自动更新。',
}
let statusTimer, statusRequest, availability
function syncConnect() {
  if (connecting) return
  const needsTarget = !$('target').value && !$('mic').checked
  $('connect').disabled = !!availability || needsTarget
  $('connect').textContent = availability || (needsTarget ? '请先选择目标' : '连接并开始')
}
$('mic').onchange = () => {
  $('micHelp').hidden = !$('mic').checked
  $('speech').disabled = !$('mic').checked
  $('target').options[0].text = $('mic').checked ? '等我用语音指定' : '请选择水果或颜色'
  syncConnect()
}
function stopStatus() {
  clearTimeout(statusTimer)
  statusRequest?.abort()
  $('availability').hidden = true
}
function watchModel() {
  stopStatus()
  const line = $('availability')
  const local = $('endpoint').value.trim() === localEndpoint
  $('speechRow').hidden = true
  availability = local ? '检查模型…' : ''
  syncConnect()
  if (!local) return
  statusRequest = new AbortController()
  const {signal} = statusRequest
  async function check() {
    try {
      const res = await fetch('/api/model-status', {cache:'no-store', signal})
      if (!res.ok) throw Error()
      const {state, speech} = await res.json()
      if (signal.aborted) return
      $('speechRow').hidden = !speech || !window.AudioContext
      $('speech').disabled = !$('mic').checked
      if (!Object.hasOwn(modelMessages, state)) throw Error()
      line.hidden = false
      line.dataset.state = state
      if (line.textContent !== modelMessages[state]) line.textContent = modelMessages[state]
      availability = state === 'ready' ? '' : state === 'queued' ? '等待 GPU…' : '等待模型…'
      syncConnect()
      statusTimer = setTimeout(check, 4000)
    } catch {
      if (signal.aborted) return
      line.hidden = true
      availability = ''
      syncConnect()
    }
  }
  check()
}
$('endpoint').oninput = watchModel
function stopAI() {
  stopStatus()
  ai?.close()
  ai = null
  connecting = false
  $('connect').textContent = '连接并开始'
  for (const id of ['demo','voiceDemo','connect','forecast','mic','speech','model','endpoint','target']) $(id).disabled = false
}
function showHome() {
  stopAI()
  cancelAnimationFrame(frameId)
  $('custom').close()
  panel.close()
  drag = round = painter = null
  mode = 'home'
  $('round').hidden = $('pause').hidden = true
  $('home').hidden = $('help').hidden = false
  $('best').textContent = best
}
function showAI(reason = '', checkStatus = true) {
  showHome()
  $('error').textContent = reason
  $('error').hidden = !reason
  if (reason) $('settings').open = true
  show('setup','AI 挑战')
  if (checkStatus) watchModel()
}
function closeDialog() {
  if (mode === 'paused') resume()
  else showHome()
}
panel.oncancel = e => { e.preventDefault(); closeDialog() }
$('close').onclick = $('understood').onclick = closeDialog
$('homeBtn').onclick = showHome
$('help').onclick = () => show('guide','怎么玩')
$('ai').onclick = () => showAI()
$('play').onclick = () => start('hand')
$('demo').onclick = () => start('demo')
$('voiceDemo').onclick = () => start('demo', voiceReplay)
$('connect').onclick = () => start('ai')
$('restart').onclick = () => start(round.mode, round.replay)
$('pause').onclick = pause
$('resume').onclick = resume

function setView(enabled) {
  $('toggleView').setAttribute('aria-pressed', String(enabled))
  $('toggleView').textContent = round.hand ? (enabled ? '隐藏数字键' : '数字键提示')
    : (enabled ? '收起视野' : 'AI 视野')
  painter.showKeys = round.hand && enabled
  $('preview').hidden = round.hand || !enabled
  if (round.replay && enabled) painter.drawCamera(taskFor(round.rule.label))
}
$('toggleView').onclick = () => setView($('toggleView').getAttribute('aria-pressed') !== 'true')

function start(which, recording = replay) {
  if (connecting) return
  const speak = which === 'ai' && $('mic').checked && !$('speechRow').hidden && $('speech').checked
  unlock(speak)
  effect('click')
  if (which === 'ai') showAI('', false)
  else showHome()
  const task = taskFor(selected)
  const target = which === 'ai' ? selected : ''
  const begin = () => {
    if (which === 'ai') {
      connecting = false
      save('model', $('model').value.trim())
    }
    panel.close()
    mode = 'playing'
    $('home').hidden = $('help').hidden = true
    $('round').hidden = $('pause').hidden = false
    $('live').hidden = which === 'hand'
    $('liveTarget').hidden = which !== 'ai'
    $('liveTarget').value = $('target').value
    $('combo').hidden = true
    const listening = which === 'ai' && $('mic').checked
    $('meterRow').hidden = !listening
    $('feedback').textContent = speak ? '语音回应' : '仅文字回应'
    $('player').textContent = which === 'demo' ? '实机回放 · 只切' + fruitNames[recording.target]
      : 'MiniCPM-o 5.5' + ($('mic').checked ? ' · 语音指挥' : '')
    $('log').textContent = which === 'demo' ? 'MiniCPM-o 5.5' : task || '等待语音指定目标'
    $('hint').textContent = which === 'hand' ? '划过水果，躲开炸弹！' : ''
    if (which === 'ai' && !target) $('hint').textContent = '请说“只切红色”或点上方选择'
    round = new Round(which, target, (f, angle, points) => {
      painter.split(f,angle,points,round.elapsed)
      effect(f.kind === BOMB ? 'bomb' : 'slice')
      if (which !== 'hand') $('log').textContent = '切中' + names[f.kind] + '  ·  ' + (points>0?'+':'') + points
    }, which === 'demo' ? recording : null)
    painter = new Painter(field)
    $('preview').replaceChildren(painter.camera)
    painter.camera.setAttribute('aria-label', which === 'demo' ? '按回放重建的 AI 视野' : '发给模型的画面')
    setView(false)
    lastFrame = performance.now()
    tick(lastFrame)
  }
  if (which !== 'ai') {
    loaded.then(() => { if (mode === 'home' && !panel.open) begin() }).catch(() => showAI('游戏图片加载失败，请刷新页面。'))
    return
  }
  connecting = true
  $('connect').textContent = $('mic').checked ? '正在打开麦克风…' : '连接中…'
  for (const id of ['demo','voiceDemo','connect','forecast','mic','speech','model','endpoint','target']) $(id).disabled = true
  const client = ai = new RealtimePlayer({
    endpoint: $('endpoint').value.trim(), model: $('model').value.trim(), task,
    forecast: $('forecast').checked, onReady: begin,
    snapshot: (goal, lead) => {
      if (painter) return painter.snapshot(goal, lead)
      $('connect').textContent = '语音模型预热中…'
      const preview = new Painter(field, $('game'))
      preview.draw(new Round('ai', target))
      return preview.snapshot(goal)
    },
    playback: speak ? new VoicePlayback(audio) : null,
    onTarget: name => selectGoal(name, true),
    onListening: active => {
      $('log').textContent = active ? '正在听新的目标…'
        : '没听清，请再说一次水果或颜色'
    },
    onCall: point => {
      const result = clickAt(field, point, target => target === field)
      if (!result.ok) $('log').textContent = result.error === 'wrong_target' ? '跳过非目标水果' : '未命中，等待下一次点击'
      return result
    },
    onError: err => showAI(err),
  })
  loaded.then(() => { if (!client.closed) client.connect($('mic').checked, $('level')) }).catch(() => showAI('图片加载失败，请刷新页面。'))
}

function tick(now) {
  if (mode !== 'playing') return
  const dt = Math.max(0, (now - lastFrame) / 1000)
  lastFrame = now
  const before = round.nextCall
  const previousTarget = round.target
  if (round.mode !== 'ai' || round.rule) round.step(dt, painter.w, painter.h)
  if (round.replay && round.target !== previousTarget) {
    $('player').textContent = '实机回放 · 只切' + fruitNames[round.target]
    $('log').textContent = '语音换目标，' + taskFor(fruitNames[round.target])
  }
  if (round.replay && before !== round.nextCall) {
    const call = round.replay.calls[round.nextCall-1]
    if (!call.hit) $('log').textContent = call.rejected !== undefined
      ? '已跳过' + fruitNames[call.rejected] + '，只切' + fruitNames[round.target] : '未命中，等待下一刀'
  }
  painter.draw(round)
  if (round.replay && !$('preview').hidden && Math.floor(round.elapsed) !== Math.floor(round.elapsed - dt))
    painter.drawCamera(taskFor(round.rule.label))
  const seconds = Math.ceil(ROUND - round.elapsed)
  $('time').textContent = seconds
  $('time').parentNode.classList.toggle('urgent', seconds <= 10)
  $('score').textContent = round.score
  $('combo').hidden = round.combo < 2
  if (round.combo >= 2) $('combo').textContent = round.combo + ' 连击！'
  if (round.elapsed > 2 || round.hits) $('hint').textContent = ''
  if (seconds <= 0) end()
  else frameId = requestAnimationFrame(tick)
}
function pause() {
  if (mode !== 'playing') return
  $('custom').close()
  mode = 'paused'
  ai?.pause(true)
  drag = null
  cancelAnimationFrame(frameId)
  $('result').hidden = true
  $('resume').hidden = false
  show('break','游戏暂停')
}
function resume() {
  if (mode !== 'paused') return
  panel.close()
  mode = 'playing'
  ai?.pause(false)
  lastFrame = performance.now()
  frameId = requestAnimationFrame(tick)
}
function end() {
  $('custom').close()
  mode = 'done'
  stopAI()
  drag = null
  const record = round.mode !== 'demo' && round.score > best
  if (record) { best = round.score; save('best', best) }
  $('result').hidden = false
  $('resume').hidden = true
  $('restart').textContent = round.mode === 'demo' ? '重新观看' : '再来一局'
  $('award').textContent = record ? '新纪录！' : round.mode === 'demo' ? '回放得分' : '本局得分'
  $('total').textContent = round.score
  if (round.hand) {
    $('stats').textContent = '切中 ' + round.hits + ' 颗  ·  最高 ' + round.peak + ' 连击  ·  炸弹 ' + round.bombs + ' 次'
  } else {
    const total = round.replay ? '' : ' / ' + round.visibleTargets.size
    $('stats').textContent = '切中目标 ' + round.hits + total + ' 颗  ·  拦截误切 ' + round.rejectedTargets + ' 次'
  }
  show('break', round.mode === 'demo' ? '回放结束' : '时间到！')
}
function point(e) {
  const rect = field.getBoundingClientRect()
  return {x:(e.clientX - rect.left)*painter.w/rect.width, y:(e.clientY - rect.top)*painter.h/rect.height}
}
field.onclick = e => {
  if (mode !== 'playing' || round.mode !== 'ai') return
  if (!e[agentClick]) ai.invalidateClicks()
  const result = round.tap(point(e))
  if (e[agentClick]) e[agentClick] = result.ok ? {ok:true, fruit:result.fruit} : {ok:false, error:result.error}
}
field.onpointerdown = e => {
  if (mode !== 'playing' || !round.hand || !e.isPrimary || e.button !== 0) return
  field.setPointerCapture(e.pointerId)
  drag = point(e)
  round.swipe(drag,drag)
}
field.onpointermove = e => {
  if (!drag || !e.isPrimary || mode !== 'playing') return
  const p = point(e)
  painter.streak(drag,p,round.elapsed)
  round.swipe(drag,p)
  drag = p
}
field.onpointerup = field.onpointercancel = field.onlostpointercapture = e => { if (e.isPrimary) drag = null }
window.addEventListener('keydown', e => {
  if ($('custom').open || (e.code === 'Space' && e.target.matches?.('button, select'))) return
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return
  if (mode === 'playing' && round.hand && /^[1-9]$/.test(e.key)) round.cut(Number(e.key))
  if (mode === 'playing' && (e.key === 'Escape' || e.code === 'Space')) {
    e.preventDefault()
    pause()
  } else if (mode === 'paused' && e.code === 'Space') { e.preventDefault(); resume() }
})
window.addEventListener('resize', () => {
  if (!painter) return
  ai?.invalidateClicks()
  painter.resize()
  painter.draw(round)
})
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) return
  if (connecting) showHome()
  else pause()
})
window.addEventListener('pagehide', showHome)
const requestedReplay = new URLSearchParams(location.search).get('replay')
if (requestedReplay === '1' || requestedReplay === 'voice') {
  loaded.then(() => { if (mode === 'home' && !panel.open) start('demo', requestedReplay === 'voice' ? voiceReplay : replay) })
}
