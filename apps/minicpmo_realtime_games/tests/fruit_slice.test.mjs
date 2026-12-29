// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict'
import test from 'node:test'
import {Round, ROUND, BOMB, fruitNames, intersects} from '../web/fruit_slice/engine.mjs'
import {targetFor, taskFor} from '../web/fruit_slice/targets.mjs'
import {parseClick} from '../web/click.mjs'
import {RealtimePlayer, sessionConfig} from '../web/fruit_slice/realtime.mjs'
import {VoicePlayback} from '../web/playback.mjs'
import {replay, voiceReplay} from '../web/fruit_slice/recording.mjs'

test('AI opens on one visible fruit matching the requested target', () => {
  const r = new Round('ai', 3, () => {})
  r.step(0, 1280, 720)
  r.step(1, 1280, 720)
  assert.equal(r.fruits.length, 1)
  const [fruit] = r.fruits
  assert(fruit.visible)
  assert.equal(fruit.kind, 3)
  assert(r.tap({x:fruit.x,y:fruit.y}).ok)
})

test('a projected point only hits when the fruit actually reaches it', () => {
  const round = new Round('ai', 0, () => {})
  round.next = 30
  round.fruits = [{kind:0, id:1, flight:6, start:0, x0:.5, drift:.1, apex:.3, spin:0}]
  round.step(.6, 1230, 810)
  const [fruit] = round.fruits
  const previous = {x:fruit.x, y:fruit.y}
  const aim = round.position(fruit, round.elapsed + .6)
  assert.equal(round.tap(aim).error, 'miss')
  round.step(.6, 1230, 810)
  assert.deepEqual({x:fruit.x, y:fruit.y}, aim)
  assert.equal(round.tap(previous).error, 'miss')
  assert(round.tap(aim).ok)
})

test('off-target calls never slice, score or consume IDs, including across switches', () => {
  const sliced = []
  const r = new Round('ai', -1, f => sliced.push(f.id))
  r.fruits = fruitNames.map((name, kind) => ({kind, id:kind+10, visible:true}))
  assert.equal(r.cut(10).error, 'no_target')
  for (let target=0; target<fruitNames.length; target++) {
    r.target = target
    for (const f of r.fruits) {
      if (target === f.kind) continue
      assert.deepEqual(r.cut(f.id), {
        ok:false, error:'wrong_target', id:f.id, fruit:fruitNames[f.kind], target:fruitNames[target],
      })
    }
    assert.equal(r.fruits.length, fruitNames.length)
  }
  assert.deepEqual([r.score, r.combo, r.hits, sliced.length], [0,0,0,0])
  r.target = 0
  assert.equal(r.cut(10).fruit, '西瓜')
  r.fruits.push({id:41, kind:0, visible:true})
  r.target = 1
  assert.equal(r.cut(41).error, 'wrong_target')
  assert.deepEqual([r.score,r.combo,r.hits], [10,1,1])
  assert.equal(r.cut(11).fruit, '苹果')
  assert.deepEqual(sliced, [10,11])
})

test('count a visible target once across switches, including a cut between frames', () => {
  const r = new Round('ai', 0, () => {})
  r.next = 30
  r.fruits = [0,1,2].map(kind => ({kind,id:kind+1,flight:6,start:0,x0:.5,drift:0,apex:.4,spin:0}))
  r.step(0,1280,720)
  assert.equal(r.visibleTargets.size, 0)
  r.step(1,1280,720)
  r.target = 1
  r.step(1,1280,720)
  r.target = 0
  r.step(1,1280,720)
  assert.equal(r.visibleTargets.size, 2)
  assert.equal(r.cut(3).error, 'wrong_target')
  assert.equal(r.rejectedTargets, 1)
  r.target = 2
  assert(r.cut(3).ok)
  assert.equal(r.visibleTargets.size, 3)
  assert.equal(r.hits, 1)
})

test('skin color groups, unions and exclusions round-trip without matching bombs', () => {
  const cases = [
    ['只切红色的水果', ['苹果','草莓']],
    ['红色苹果', ['苹果']], ['紫色的葡萄', ['葡萄']],
    ['绿色', ['西瓜']], ['黄色', ['菠萝']], ['橙色', ['橙子']], ['紫色', ['葡萄']],
    ['红色和黄色的都切', ['苹果','草莓','菠萝']],
    ['除了绿色的都切', ['苹果','橙子','草莓','菠萝','葡萄']],
    ['切红色的，但是不要切草莓', ['苹果']],
    ['苹果、红色、苹果', ['苹果','草莓']],
  ]
  for (const [command, expected] of cases) {
    const rule = targetFor(command)
    assert.deepEqual(rule.kinds.map(i => fruitNames[i]), expected, command)
    assert.deepEqual(targetFor(taskFor(rule.label)), rule)
    const r = new Round('ai', rule.label, () => {})
    r.fruits = [...fruitNames, '炸弹'].map((_,kind) => ({id:kind+1,kind,visible:true}))
    for (const f of [...r.fruits]) {
      const result = r.cut(f.id)
      assert.equal(result.ok, expected.includes(fruitNames[f.kind]), command)
    }
    assert.equal(r.hits, expected.length)
    assert.equal(r.bombs, 0)
    assert(r.fruits.some(f => f.kind === BOMB))
  }
  for (const command of ['黄色苹果','红色和蓝色','红色不要苹果和草莓','除了炸弹都切','再加上绿色','随便','蓝色','',null])
    assert.equal(targetFor(command), null)
})

test('color waves include both red skins and use the same rule for counts and late cuts', () => {
  const round = new Round('ai', '红色', () => {})
  round.step(0, 1280, 720)
  round.step(1, 1280, 720)
  const first = round.fruits[0]
  assert.equal(fruitNames[first.kind], '苹果')
  assert.equal(round.visibleTargets.size, 1)
  round.step(.5, 1280, 720)
  round.fruits.find(f => f !== first).kind = 2
  round.step(1.5, 1280, 720)
  assert(round.fruits.some(f => fruitNames[f.kind] === '草莓'))
  round.target = '绿色'
  assert.equal(round.cut(first.id).error, 'wrong_target')
  assert.equal(round.score, 0)
  round.target = '红色'
  assert(round.cut(first.id).ok)
  assert.equal(round.hits, 1)
  assert.equal(round.visibleTargets.size, 1)
})

test('confirmed voice commands add, exclude and replace targets without reconnecting', () => {
  const goals = []
  const p = new RealtimePlayer({task:'', onTarget: label => goals.push(label)})
  p.mic = {}
  const set = fruit => {
    p.voiceUntil = performance.now() + 4000
    return p.setVoiceTarget({arguments:JSON.stringify({words:fruit, fruit})})
  }
  assert(set('红色').ok)
  assert(set('再加上黄色').ok)
  assert.deepEqual(targetFor(p.task).kinds, [1,3,4])
  assert(set('不要草莓').ok)
  assert.deepEqual(targetFor(p.task).kinds, [1,4])
  assert.equal(set('炸弹').error, 'invalid_target')
  assert.equal(set('除了蓝色都切').error, 'invalid_target')
  assert.deepEqual(targetFor(p.task).kinds, [1,4])
  assert(set('换成葡萄').ok)
  assert.deepEqual(goals, ['红色','红色、黄色','红色、黄色不含草莓','葡萄'])
  assert.equal(p.task, '只切葡萄')
})

test('single-use IDs, no duplicate hits and no late cuts', () => {
  const ids = new Set()
  const r = new Round('ai', -1, () => {})
  while (r.elapsed < ROUND) {
    r.step(.1, 960, 540)
    for (const f of r.fruits) {
      if (f.tested) continue
      assert(Number.isInteger(f.id) && f.id >= 1 && f.id <= 99)
      assert(!ids.has(f.id))
      ids.add(f.id)
      f.tested = true
    }
    for (const f of [...r.fruits]) {
      if (!f.visible || f.kind === BOMB) continue
      r.target = f.kind
      assert(r.cut(f.id).ok)
      assert(!r.cut(f.id).ok)
    }
  }
  assert(ids.size > 35)
  assert(!r.cut(1).ok)
})

test('clicks hit only the current topmost sprite, never a fruit that has moved away', () => {
  const r = new Round('ai', 0, () => {})
  const p = {x:120,y:90}
  const target = {...p,kind:0,id:1,visible:true,r:30}
  r.fruits = [target, {...target,kind:1,id:2}]
  assert.equal(r.tap(p).error,'wrong_target')
  r.fruits.pop()
  target.y += 40
  assert.equal(r.tap(p).error,'miss')
  assert.equal(r.score,0)
  assert(r.tap(target).ok)
  assert.equal(r.tap(target).error,'miss')
  assert.equal(r.hits,1)
})

test('a long swipe sweeps across multiple targets, bombs break combos', () => {
  const r = new Round('hand', -1, () => {})
  r.fruits = [0,1,BOMB].map((kind,i) => ({id:i+1,x:50+i*60,y:90,r:20,kind,visible:true}))
  assert(!intersects(r.fruits[0], {x:5,y:90}, {x:5,y:90}))
  r.swipe({x:0,y:90},{x:135,y:90})
  assert.equal(r.score,22)
  assert.equal(r.combo,2)
  assert(!r.cut(3).ok)
  r.swipe({x:160,y:90},{x:200,y:90})
  assert.equal(r.combo,0)
  assert.equal(r.score,0)
})

test('tools are fixed at creation, validate arguments and settle only once', () => {
  const config = sessionConfig('model','只切苹果')
  assert.equal(config.tools[0].name,'click')
  assert.equal(config.tools.length,1)
  assert.equal(config.extra_body.slot_protocol,true)
  assert.equal(config.extra_body.force_listen_count, 64)
  assert.equal(config.extra_body.clock, 'input')
  assert(!('unit_receipts' in config.extra_body))
  assert(config.instructions.includes('只切苹果'))
  assert(config.instructions.includes('预估'))
  assert(sessionConfig('model','只切苹果',{forecast:false}).instructions.includes('固定网格'))
  assert(!sessionConfig('model','只切苹果',{mic:true}).instructions.includes('只切苹果'))
  assert.deepEqual(config.tools[0].parameters.required, ['x','y'])
  const item = {type:'function_call',call_id:'fc_1',name:'click',arguments:'{"x":70,"y":505}'}
  assert.deepEqual(parseClick(item),{x:70,y:505})
  for (const args of ['[]','null','oops','{"id":7}','{"x":2.1,"y":9}','{"x":"7","y":9}','{"x":1001,"y":9}','{"x":7,"y":-1}','{"x":7,"y":9,"id":1}']) {
    assert.equal(parseClick({...item, arguments:args}),null)
  }
  const calls = [], sent = []
  const player = new RealtimePlayer({task:'只切苹果', snapshot:()=>'JPEG',
    onCall:point=>{calls.push(point);return {ok:true}}})
  player.socket = {bufferedAmount:0, close(){}}
  player.send = e => { if (e.item) sent.push(e) }
  player.observe()
  player.receive({ ...item, type:'response.function_call_arguments.done' })
  player.receive({ type:'response.output_item.done',item })
  player.pause(true)
  player.receive({ type:'response.output_item.done',item:{...item,call_id:'fc_2'} })
  assert.deepEqual(calls,[{x:70,y:505}])
  assert.equal(sent.length,2)
  assert.equal(sent[0].item.type,'function_call_output')
  assert.equal(JSON.parse(sent[1].item.output).error,'paused')
  player.close()
})

test('voice target changes require a microphone, recent audio and a valid fruit name', () => {
  const targets = []
  const config = sessionConfig('model','',{mic:true,speak:true})
  assert.deepEqual(config.tools.map(t => t.name), ['click','set_target'])
  assert.deepEqual(config.tools[1].parameters.required, ['words', 'fruit'])
  assert.deepEqual(config.modalities,['text','audio'])
  assert.equal(config.extra_body.force_listen_count, ROUND+1)
  const p = new RealtimePlayer({task:'', onTarget: name => targets.push(name)})
  const cmd = {name:'set_target', arguments:'{"words":"只切葡萄","fruit":"葡萄"}'}
  assert.equal(p.setVoiceTarget(cmd).error,'no_voice_command')
  p.mic = {}
  assert.equal(p.setVoiceTarget(cmd).error,'no_voice_command')
  p.voiceUntil = performance.now()+1000
  for (const args of ['{"words":"只切炸弹","fruit":"炸弹"}','{"fruit":"苹果"}','{"words":" ","fruit":"苹果"}',
    '{"words":"苹果","fruit":"苹果","id":1}','null','oops'])
    assert(!p.setVoiceTarget({...cmd, arguments:args}).ok)
  assert.deepEqual(p.setVoiceTarget(cmd), {ok:true, target:'葡萄'})
  assert.equal(p.setVoiceTarget(cmd).error,'no_voice_command')
  assert.deepEqual(targets,['葡萄'])
})

test('a spoken change cannot silently reuse a conflicting previous target', () => {
  const targets = []
  const p = new RealtimePlayer({task:'只切西瓜', onTarget: target => targets.push(target)})
  p.mic = {}
  p.voiceUntil = performance.now() + 4000
  const command = fruit => p.setVoiceTarget({arguments:JSON.stringify({words:'只切苹果', fruit})})
  const conflict = command('西瓜')
  assert.equal(conflict.error, 'conflicting_target')
  assert.match(conflict.message, /目标未更新/)
  assert.equal(p.setVoiceTarget({arguments:'{"words":"只切粉紫色","fruit":"绿色"}'}).error, 'conflicting_target')
  assert.equal(p.task, '只切西瓜')
  assert.deepEqual(command('苹果'), {ok:true, target:'苹果'})
  assert.deepEqual(targets, ['苹果'])
})

test('an incomplete color command blocks even a valid cut for the old goal', () => {
  const player = new RealtimePlayer({task:'只切苹果', onCall:()=>assert.fail('stale cut ran')})
  const outputs = []
  player.send = event => outputs.push(JSON.parse(event.item.output))
  player.voiceUntil = performance.now() + 4000
  player.receive({type:'response.function_call_arguments.done', name:'click',
    call_id:'late', arguments:'{"x":70,"y":505}'})
  assert.equal(outputs[0].error, 'awaiting_target')
  assert.equal(player.task, '只切苹果')
})

test('speech temporarily omits the board without resetting the clock, call IDs or socket', () => {
  const cuts = []
  const p = new RealtimePlayer({task:'', onCall:point=>{cuts.push(point);return {ok:true}}, onTarget:()=>true,
    snapshot:task=>'JPEG-'+task})
  const sent = []
  p.send = msg => sent.push(msg)
  const socket = p.socket = {bufferedAmount:0, close(){assert.fail('reconnected')}}
  p.mic = {}
  p.audio = [new Int16Array(1600).fill(3000)]
  p.observe()
  assert(!('video_frames' in sent[0]))
  assert(Buffer.from(sent[0].audio,'base64').some(Boolean))
  const cut = call_id=>p.receive({type:'response.function_call_arguments.done', name:'click',call_id,arguments:'{"x":70,"y":505}'})
  cut('c1')
  assert.equal(JSON.parse(sent[1].item.output).error,'awaiting_target')
  const target = {type:'response.function_call_arguments.done', name:'set_target', call_id:'c2',arguments:'{"words":"只切苹果","fruit":"苹果"}'}
  p.receive(target)
  assert.equal(sent.length,2)
  p.capture(new Int16Array(1600).fill(3000))
  assert.equal(JSON.parse(sent[2].item.output).error,'still_speaking')
  p.receive({type:'input_audio_buffer.unit_done',audio_end_us:1000000})
  p.observe()
  p.receive({type:'input_audio_buffer.unit_done',audio_end_us:2000000})
  p.capture(new Int16Array(1600))
  p.capture(new Int16Array(1600))
  p.observe()
  p.receive({...target,call_id:'c2-confirm'})
  p.receive({type:'input_audio_buffer.unit_done',audio_end_us:3000000})
  p.observe()
  cut('c3')
  p.changeTask('只切草莓')
  cut('c4')
  p.observe()
  cut('c3')
  assert.deepEqual(cuts,[{x:70,y:505}])
  assert.equal(p.socket,socket)
  assert.deepEqual(sent.filter(m=>m.audio).map(m=>[m.audio_end_ms,m.video_frames?.[0]]),
    [[1000,undefined],[2000,undefined],[3000,'JPEG-确认口令'],[4000,'JPEG-只切苹果'],[5000,'JPEG-只切草莓']])
})

test('a confirmed voice command opens one spoken turn and returns to tool-only mode', () => {
  const sent = []
  const p = new RealtimePlayer({task:'只切苹果', snapshot:goal=>goal, onTarget:()=>true,
    playback:{push(){}, clear(){}}})
  p.socket = {bufferedAmount:0}
  p.send = e => sent.push(e)
  p.mic = {}
  p.voiceUntil = performance.now()+1000
  p.observe()
  p.receive({type:'response.function_call_arguments.done',name:'set_target',call_id:'t1',arguments:'{"words":"只切西瓜","fruit":"西瓜"}'})
  assert.equal(sent[1].type,'conversation.item.create')
  assert.deepEqual(sent[2],{type:'session.update',session:{extra_body:{force_listen_count:0,ls_speak_threshold:0}}})
  p.observe()
  p.receive({type:'response.output_audio.delta',response_id:'r',delta:'AA=='})
  p.receive({type:'response.output_audio.done',response_id:'other'})
  p.observe()
  assert.equal(sent.filter(e=>e.type==='session.update').length,1)
  p.receive({type:'response.output_audio.done',response_id:'r'})
  p.observe()
  assert.deepEqual(sent.at(-2).session.extra_body, {force_listen_count:ROUND+3,ls_speak_threshold:.3})
  assert.deepEqual(sent.at(-1).video_frames,['只切西瓜'])
})

function voicePlayer() {
  const sent = [], played = [], targets = []
  const p = new RealtimePlayer({task:'只切葡萄', snapshot:goal=>goal,
    playback:{push:e=>played.push(e.response_id), clear:()=>{played.length=0}},
    onTarget:name=>targets.push(name)})
  p.socket = {bufferedAmount:0}
  p.send = e => sent.push(e)
  p.mic = {pause(){}}
  const command = call_id => p.receive({type:'response.function_call_arguments.done',name:'set_target',
    call_id, arguments:'{"words":"只切苹果","fruit":"苹果"}'})
  const audio = response_id => p.receive({type:'response.output_audio.delta',response_id,delta:'AAAA'})
  const speak = () => p.capture(new Int16Array(1600).fill(3000))
  const quiet = () => p.capture(new Int16Array(1600))
  return {p, sent, played, targets, command, audio, speak, quiet}
}

test('waiting for the first target sends no idle frames after speech warmup', () => {
  const {p,sent,quiet,speak} = voicePlayer()
  p.changeTask('')
  p.warming = true
  p.observe()
  p.warming = false
  for (let i = 0; i < 90; i++) {
    quiet()
    p.observe()
  }
  assert.equal(sent.length,1)
  speak()
  quiet()
  quiet()
  p.observe()
  assert.equal(sent[1].audio_end_ms,2000)
  assert.deepEqual(sent[1].video_frames,['确认口令'])
  assert(Buffer.from(sent[1].audio,'base64').some(Boolean))
})

test('only the empty starting board can confirm in the same unit as speech', () => {
  for (const task of ['', '只切葡萄']) {
    const {p,sent,speak,quiet} = voicePlayer()
    p.changeTask(task)
    speak()
    quiet()
    quiet()
    p.observe()
    assert.deepEqual(sent[0].video_frames, task ? undefined : ['确认口令'])
    p.observe()
    assert.deepEqual(sent[1].video_frames,['确认口令'])
  }
})

test('a delayed confirmation cannot erase the next utterance in the microphone queue', () => {
  const {p,sent,targets,command,speak,quiet} = voicePlayer()
  speak()
  quiet()
  quiet()
  p.observe()
  speak()
  command('old')
  assert.deepEqual(targets,[])
  assert.equal(JSON.parse(sent.at(-1).item.output).error,'still_speaking')
  p.observe()
  assert(Buffer.from(sent.at(-1).audio,'base64').some(Boolean))
})

test('an early target waits for a real pause and only settles once', () => {
  const {p,sent,targets,command,speak,quiet} = voicePlayer()
  speak()
  p.observe()
  command('early')
  quiet()
  assert.deepEqual(targets,[])
  quiet()
  command('early')
  assert.deepEqual(targets,['苹果'])
  assert.equal(sent.filter(e=>e.item).length,1)
  assert.deepEqual(JSON.parse(sent[1].item.output),{ok:true,target:'苹果'})
  assert.equal(sent[2].session.extra_body.ls_speak_threshold,0)
})

test('pause and manual changes retire an outstanding voice command', () => {
  for (const action of [p=>{p.pause(true);p.pause(false)}, p=>p.changeTask('只切草莓')]) {
    const {p,sent,targets,command,speak,quiet} = voicePlayer()
    speak()
    p.observe()
    command('early')
    action(p)
    quiet()
    quiet()
    assert.deepEqual(targets,[])
    assert.equal(sent.filter(e=>e.item).length,1)
    assert.equal(JSON.parse(sent[1].item.output).ok,false)
  }
})

test('a late tool call from a previous frame cannot use a newer voice window', () => {
  const {p,sent,targets,command,speak,quiet} = voicePlayer()
  p.observe()
  speak()
  quiet()
  quiet()
  p.observe()
  command('late')
  assert.equal(JSON.parse(sent.at(-1).item.output).error,'stale_frame')
  p.receive({type:'input_audio_buffer.unit_done',audio_end_us:1000000})
  command('current')
  assert.deepEqual(targets,['苹果'])
})

test('new speech clears scheduled audio and discards late packets across replies', () => {
  const {p,sent,played,command,audio,speak,quiet} = voicePlayer()
  speak()
  quiet()
  quiet()
  p.observe()
  command('first')
  audio('old')
  assert.deepEqual(played,['old'])
  speak()
  assert.deepEqual(played,[])
  audio('old')
  assert.deepEqual(played,[])
  assert.equal(sent.filter(e=>e.type==='output_audio_buffer.clear').length,1)
  quiet()
  quiet()
  p.receive({type:'input_audio_buffer.unit_done',audio_end_us:1000000})
  p.observe()
  command('second')
  audio('old')
  audio('new')
  p.receive({type:'response.output_audio.done',response_id:'old'})
  audio('new')
  assert.deepEqual(played,['new','new'])
  p.receive({type:'response.output_audio.done',response_id:'new'})
  audio('another')
  assert.deepEqual(played,['new','new'])
  speak()
  assert.deepEqual(played,[])
})

test('ongoing speech extends the reply window, silence closes it', () => {
  const {p,sent,played,command,audio,speak,quiet} = voicePlayer()
  speak()
  quiet()
  quiet()
  p.observe()
  command('first')
  for (let i=0;i<5;i++) {
    p.observe()
    audio('long')
  }
  assert.equal(played.length,5)
  for (let i=0;i<4;i++) p.observe()
  audio('late')
  assert.equal(played.length,5)
  assert.equal(sent.filter(e=>e.type==='session.update').length,2)
})

test('PCM voice chunks queue in order and interrupted audio is never acknowledged', () => {
  const nodes=[],acks=[]
  const context = {
    currentTime:1,
    createBuffer:(_,size,rate)=>({duration:size/rate, getChannelData:()=>new Float32Array(size)}),
    createBufferSource(){
      const node={connect(){},disconnect(){},start(at){this.at=at},stop(){this.stopped=true}}
      nodes.push(node)
      return node
    },
  }
  const audio = new VoicePlayback(context)
  const e = {response_id:'r',item_id:'i',delta:Buffer.alloc(24000).toString('base64'),sample_rate_hz:24000}
  for(let i=0;i<3;i++)audio.push(e,msg=>acks.push(msg))
  assert.deepEqual(nodes.map(n=>n.at),[1,1.5,2])
  assert.equal(acks.length,0)
  nodes[0].onended()
  nodes[1].onended()
  audio.clear()
  assert.deepEqual(acks.map(m=>m.played_ms),[500,1000])
  assert.equal(nodes[2].stopped,true)
  assert.equal(nodes[2].onended,null)
})

test('only a fresh click adjusts the next frame forecast and the click point stays unchanged', t => {
  let now = 0
  t.mock.method(performance, 'now', () => now)
  const leads = [], points = []
  const player = new RealtimePlayer({task:'只切苹果',
    snapshot:(_,lead) => { leads.push(lead); return 'JPEG' },
    onCall:point => { points.push(point); return {ok:false,error:'miss'} }})
  player.socket = {bufferedAmount:0}
  player.send = () => {}
  const click = call_id => player.receive({type:'response.function_call_arguments.done', name:'click',
    call_id, arguments:'{"x":123,"y":456}'})
  player.observe()
  now = 800
  click('first')
  now = 4000
  click('duplicate')
  player.observe()
  player.invalidateClicks()
  player.finishFrames(1)
  click('stale')
  player.observe()
  assert.deepEqual(points, [{x:123,y:456}])
  assert(leads[0] < leads[1] && leads[1] < .8)
  assert.equal(leads[1], leads[2])
})

test('silent play waits for the matching receipt and samples the latest board', () => {
  const sent = []
  const player = new RealtimePlayer({task:'只切西瓜', snapshot:task=>task})
  player.inputClock = true
  player.socket = {bufferedAmount:0}
  player.send = event => sent.push(event)
  player.observe()
  player.changeTask('只切苹果')
  player.observe()
  assert.equal(sent.length, 1)
  player.receive({type:'input_audio_buffer.processed', input_index:1})
  player.observe()
  player.receive({type:'input_audio_buffer.processed', input_index:1})
  player.observe()
  player.pause(true)
  player.receive({type:'input_audio_buffer.processed', input_index:2})
  player.observe()
  player.pause(false)
  player.observe()
  assert.deepEqual(sent.map(e=>[e.audio_end_ms, e.video_frames[0]]),
    [[1000,'只切西瓜'],[2000,'只切苹果'],[3000,'只切苹果']])
  assert(sent.every(e=>Buffer.from(e.audio,'base64').equals(Buffer.alloc(32000))))
  for (const speak of [false,true]) {
    const options = sessionConfig('model','只切苹果',{mic:true,speak}).extra_body
    assert.equal(options.force_listen_count, speak ? ROUND+1 : ROUND)
    assert.equal(options.unit_receipts, true)
    assert(!('clock' in options))
  }
})

test('silent sessions rotate after acknowledged frames without restarting the round', async t => {
  const sockets = [], hits = []
  const original = globalThis.WebSocket
  globalThis.location = {href:'http://localhost/fruit_slice/'}
  globalThis.WebSocket = class {
    static OPEN = 1
    readyState = 1
    frames = 0
    constructor() { sockets.push(this) }
    send(data) {
      const event = JSON.parse(data)
      if (event.session) this.instructions = event.session.instructions
      if (event.type === 'input_audio_buffer.append') assert.equal(event.audio_end_ms, ++this.frames * 1000)
    }
    close() { this.closed = true }
  }
  let starts = 0
  const player = new RealtimePlayer({endpoint:'/v1/realtime',model:'model',task:'只切苹果',
    onReady:()=>starts++, snapshot:task=>task,
    onCall:point=>{hits.push(point); return {ok:true}}})
  t.after(() => {
    player.close()
    globalThis.WebSocket = original
    delete globalThis.location
  })
  await player.connect(false)
  for (const frames of [64,64,52]) {
    const socket = player.socket
    socket.onopen()
    assert(socket.instructions.includes(player.task))
    socket.onmessage({data:'{"type":"session.updated"}'})
    for (let i = 1; i <= frames; i++) {
      player.observe()
      player.observe()
      assert.equal(socket.frames,i)
      assert(!socket.closed)
      player.receive({type:'response.function_call_arguments.done',name:'click',
        call_id:String(i),arguments:'{"x":70,"y":505}'})
      player.receive({type:'input_audio_buffer.processed',input_index:i})
    }
    if (frames === 64) {
      player.changeTask('只切西瓜')
      const late = socket.onmessage
      player.observe()
      assert(socket.closed && !socket.onmessage)
      late({data:'{"type":"error"}'})
      assert(!player.closed)
    }
  }
  assert.equal(starts,1)
  assert.deepEqual(sockets.map(s=>s.frames),[64,64,52])
  assert.equal(hits.length,180)
  assert(hits.every(p=>p.x===70 && p.y===505))
})

test('spoken games wait for the empty board receipt before starting the round', () => {
  const sent = []
  let starts = 0
  const p = new RealtimePlayer({task:'只切苹果', playback:{clear() {}},
    snapshot:()=> 'empty', onReady:()=>starts++})
  p.socket = {bufferedAmount:0, close() {}}
  p.send = e => sent.push(e)
  try {
    p.receive({type:'session.updated'})
    p.receive({type:'session.updated'})
    assert.equal(sent.length,1)
    assert.deepEqual(sent[0].video_frames,['empty'])
    assert(Buffer.from(sent[0].audio,'base64').equals(Buffer.alloc(32000)))
    p.receive({type:'response.function_call_arguments.done',name:'click',
      call_id:'early', arguments:'{"x":70,"y":505}'})
    assert.equal(JSON.parse(sent[1].item.output).error,'warming_up')
    p.receive({type:'input_audio_buffer.unit_done',audio_end_us:0})
    assert.equal(starts,0)
    assert(!p.ready && !p.timer)
    p.receive({type:'input_audio_buffer.unit_done',audio_end_us:1000000})
    p.receive({type:'session.updated'})
    assert.equal(starts,1)
    assert(p.ready && p.timer)
    p.observe()
    assert.equal(sent[2].audio_end_ms,2000)
  } finally { p.close() }
})

test('the observation contains only a JPEG and one second of mono PCM', () => {
  const player = new RealtimePlayer({task:'只切苹果',snapshot:()=> 'JPEG'})
  player.socket = {bufferedAmount:0}
  const sent = []
  player.send = msg => sent.push(msg)
  player.observe()
  player.pause(true)
  player.observe()
  assert.equal(sent.length,1)
  assert.deepEqual(sent[0].video_frames,['JPEG'])
  assert.equal(Buffer.from(sent[0].audio,'base64').length,32000)
  assert.equal(sent[0].audio_end_ms,1000)
  assert(!('fruits' in sent[0]))
  assert(!('ids' in sent[0]))
})

test('voice shots use the oldest unacknowledged frame and discard stale observations', () => {
  const calls = [], results = []
  const p = new RealtimePlayer({task:'只切西瓜', snapshot:()=>'JPEG',
    onCall:point=>{calls.push(point);return {ok:true}}})
  p.socket = {bufferedAmount:0}
  p.send = e => { if (e.item) results.push(JSON.parse(e.item.output)) }
  const cut = (call_id,x) => p.receive({type:'response.function_call_arguments.done',name:'click',
    call_id,arguments:JSON.stringify({x,y:500})})
  const done = n => p.receive({type:'input_audio_buffer.unit_done',audio_end_us:n*1e6})
  p.observe()
  p.observe()
  cut('first',1)
  cut('second on same frame',2)
  done(1)
  p.changeTask('只切苹果')
  p.observe()
  cut('previous target',2)
  done(2)
  done(1)
  cut('new target',3)
  p.pause(true)
  p.pause(false)
  p.observe()
  cut('before pause',3)
  done(3)
  cut('after pause',4)
  done(4)
  cut('no pending frame',4)
  assert.deepEqual(calls.map(p => p.x), [1,3,4])
  assert.deepEqual(results.map(r => r.error || 'ok'), ['ok','stale_frame','stale_frame','ok','stale_frame','ok','stale_frame'])
})

test('voice replay follows both target changes and preserves rejected calls', () => {
  const hits = []
  const r = new Round('demo', -1, f => {
    assert.equal(f.kind, r.target)
    hits.push(fruitNames[f.kind])
  }, voiceReplay)
  while (r.elapsed < ROUND) r.step(1/30, 390, 844)
  assert.deepEqual(hits, [...Array(7).fill('葡萄'), ...Array(8).fill('苹果'), ...Array(7).fill('西瓜')])
  assert.equal(r.rejectedTargets, 2)
  assert.equal(r.score, voiceReplay.score)
})

test('numbered watermelon replay preserves hits and combos across frame rates', () => {
  for (const [w,h,fps] of [[1280,720,60],[390,844,30],[820,700,12],[640,360,5]]) {
    const r = new Round('demo',-1,f=>assert.equal(f.kind, replay.target), replay)
    while (r.elapsed < ROUND) r.step(1/fps,w,h)
    assert.equal(r.score,replay.score)
    assert.equal(r.nextCall,replay.calls.length)
    assert.equal(r.hits,23)
    assert.equal(r.rejectedTargets,0)
    assert.equal(r.peak,2)
  }
})

test('the first 100 ms of speech blocks an old cut even before the next camera frame', () => {
  const {p,sent,quiet} = voicePlayer()
  const listening = []
  p.onListening = value => listening.push(value)
  p.onCall = assert.fail
  p.snapshot = goal => goal
  p.observe()
  p.capture(new Int16Array(1600).fill(300))
  p.receive({type:'response.function_call_arguments.done',name:'click',call_id:'stale',arguments:'{"x":70,"y":505}'})
  assert.deepEqual(listening,[true])
  assert.equal(JSON.parse(sent.at(-1).item.output).error,'awaiting_target')
  for (let i=0;i<9;i++) quiet()
  p.observe()
  assert.equal(p.voiceFrame,2)
  assert.equal(sent.at(-1).video_frames,undefined)
  assert.deepEqual(listening,[true])
})

test('a timed-out unit cannot deliver a click on a later fruit frame', () => {
  const errors = [], points = []
  const player = new RealtimePlayer({task:'只切苹果', snapshot:() => 'JPEG',
    onError:error => errors.push(error), onCall:point => { points.push(point); return {ok:true} }})
  player.inputClock = true
  player.socket = {bufferedAmount:0, close() {}}
  player.send = () => {}
  player.observe()
  player.receive({type:'input_audio_buffer.processed', input_index:1, units:[{decision:'timed_out'}]})
  player.observe()
  player.receive({type:'response.function_call_arguments.done', name:'click',
    call_id:'late', arguments:'{"x":123,"y":456}'})
  assert.deepEqual(points, [])
  assert.equal(errors.length, 1)
})
