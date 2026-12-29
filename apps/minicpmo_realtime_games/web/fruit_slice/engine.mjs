// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import {fruitNames, targetFor} from './targets.mjs'
export {fruitNames} from './targets.mjs'
export const names = [...fruitNames, '炸弹']
export const BOMB = names.length - 1
export const ROUND = 60

export function intersects(fruit, a, b) {
  const dx = b.x - a.x, dy = b.y - a.y
  const t = Math.max(0, Math.min(1, ((fruit.x - a.x) * dx + (fruit.y - a.y) * dy) / (dx * dx + dy * dy || 1)))
  return Math.hypot(a.x + t * dx - fruit.x, a.y + t * dy - fruit.y) <= fruit.r * .87
}

export class Round {
  constructor(mode, target, onSlice, replay = null) {
    Object.assign(this, {mode, target, onSlice})
    this.hand = mode === 'hand'
    this.fruits = []
    this.visibleTargets = new Set()
    this.rejectedTargets = 0
    this.elapsed = this.score = this.combo = this.peak = this.hits = this.bombs = this.serial = 0
    this.last = -10
    this.next = 0
    this.replay = replay
    if (replay) this.target = replay.target
    this.nextSwitch = 0
    this.nextCall = 0
    this.wave = 0
  }

  set target(value) {
    this.rule = targetFor(value)
    this._target = value
  }

  get target() { return this._target }

  spawn() {
    const fast = this.hand
    const lanes = this.w < this.h ? 3 : 5
    const count = fast ? 2 + Number(Math.random() < .55) : 1
    const chosen = new Set()
    const bomb = this.wave > 0 && Math.random() < (fast ? .34 : .13)
    for (let i = 0; i < count + Number(bomb); i++) {
      let id
      if (fast) {
        const free = Array.from({length: 9}, (_, j) => j + 1).filter(n => !this.fruits.some(f => f.id === n))
        if (!free.length) break
        id = free[Math.floor(Math.random() * free.length)]
      } else id = ++this.serial
      const occupied = new Set(this.fruits.map(f => f.lane))
      const available = Array.from({length: lanes}, (_, j) => j).filter(j => !chosen.has(j))
      if (!available.length) break
      const open = available.filter(j => !occupied.has(j))
      const choices = open.length ? open : available
      const lane = choices[Math.floor(Math.random() * choices.length)]
      chosen.add(lane)
      const kind = i === count ? BOMB : (i === 0 && this.rule && this.wave % 2 === 0
        ? this.rule.kinds[(this.wave / 2) % this.rule.kinds.length] : Math.floor(Math.random() * BOMB))
      const x = (lane + .5) / lanes
      const drift = (.5 - x) * .27 + (Math.random() - .5) * .14
      const flight = fast ? 2.5 + Math.random() * .86 : 5.6 + Math.random() * .9
      this.fruits.push({id, kind, lane, x0: x, drift, flight, start: this.elapsed + i * .09,
        apex: .245 + Math.random() * .23, spin: (Math.random() - .5) * (fast ? 4 : 1.4), visible: false})
    }
    this.next = this.elapsed + (fast ? 1.36 - this.elapsed * .007 : 1.44)
    this.wave++
  }

  step(dt, w, h) {
    this.w = w
    this.h = h
    this.elapsed = Math.min(ROUND, this.elapsed + dt)
    if (this.elapsed >= ROUND) return
    if (this.replay) {
      while (this.replay.switches?.[this.nextSwitch]?.time <= this.elapsed) {
        this.target = this.replay.switches[this.nextSwitch++].target
      }
      while (this.replay.fruits[this.serial]?.start <= this.elapsed) {
        this.fruits.push({...this.replay.fruits[this.serial++]})
      }
    } else if (this.elapsed >= this.next && this.elapsed < ROUND - .85) this.spawn()
    const r = Math.min(w * (w < h ? .14 : .082), h * (this.hand ? .108 : .129), 132)
    for (const f of this.fruits) {
      const u = (this.elapsed - f.start) / f.flight
      f.r = r * (f.kind === BOMB ? .82 : 1)
      f.x = Math.max(f.r, Math.min(w - f.r, (f.x0 + f.drift * u) * w))
      f.y = h + f.r - 4 * u * (1 - u) * (h * (1 - f.apex) + f.r)
      f.rotation = f.spin * (u - .4)
      f.visible = f.y < h && f.y > 0
      if (this.mode === 'ai' && f.visible && this.rule?.kinds.includes(f.kind)) this.visibleTargets.add(f.id)
    }
    this.fruits = this.fruits.filter(f => this.elapsed - f.start < f.flight)
    while (this.replay && this.replay.calls[this.nextCall]?.time <= this.elapsed) {
      const call = this.replay.calls[this.nextCall++]
      if (call.hit) this.cut(call.id, -.55, false, call.time)
      else if (call.rejected !== undefined) this.rejectedTargets++
    }
    if (this.elapsed - this.last > 1.35) this.combo = 0
  }

  swipe(a, b) {
    if (!this.hand) return
    for (const f of [...this.fruits]) {
      if (f.visible && intersects(f, a, b)) this.cut(f.id, Math.atan2(b.y - a.y, b.x - a.x), true)
    }
  }

  captureBoard(width, height) {
    const fruits = this.fruits.filter(f => f.visible).map(({id, x, y, r}) => ({id, x, y, r}))
    return {width, height, fruits}
  }

  cutAt({x, y}, board) {
    const point = {x: x * board.width / 100, y: y * board.height / 100}
    const topmost = board.fruits.findLast(f => intersects(f, point, point))
    if (!topmost) return {ok:false, error:'miss'}
    return this.cut(topmost.id)
  }

  cut(id, angle = -.55, swipe = false, at = this.elapsed) {
    const i = this.fruits.findIndex(f => f.id === id && (f.visible || this.replay) && (swipe || f.kind !== BOMB))
    if (i < 0 || this.elapsed >= ROUND) return {ok: false, error: 'not_visible', id}
    const f = this.fruits[i]
    if (this.mode === 'ai') {
      if (!this.rule) return {ok:false, error:'no_target', id}
      if (!this.rule.kinds.includes(f.kind)) {
        this.rejectedTargets++
        return {ok:false, error:'wrong_target', id, fruit:names[f.kind], target:this.rule.label}
      }
      this.visibleTargets.add(id)
    }
    this.fruits.splice(i, 1)
    let points = -30
    if (f.kind === BOMB) {
      this.bombs++
      this.combo = 0
    } else {
      this.combo = at - this.last <= 1.35 ? this.combo + 1 : 1
      this.peak = Math.max(this.peak, this.combo)
      this.last = at
      this.hits++
      points = 10 + Math.min(5, this.combo - 1) * 2
    }
    this.score = Math.max(0, this.score + points)
    this.onSlice(f, angle, points)
    return {ok: true, id, fruit: names[f.kind], points, score: this.score}
  }
}
