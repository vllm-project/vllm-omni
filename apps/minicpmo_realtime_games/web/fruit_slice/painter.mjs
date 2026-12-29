// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import {BOMB} from './engine.mjs'

const colors = ['#ff3244','#ffb644','#ff8b00','#ff1b50','#ffe621','#9340f3','#ff6422']
const sprites = [[0,0,512,490],[512,0,512,486],[1024,0,512,490],
                 [0,505,512,519],[512,493,512,531],[1024,502,512,522]]
const image = name => {
  const img = new Image()
  img.src = 'art/' + name + '.webp'
  return img
}
const bg = image('island')
const fruit = image('fruit')
export const loaded = Promise.all([bg.decode(), fruit.decode()])

function bomb(g, r) {
  g.save()
  g.scale(r / 100, r / 100)
  g.lineCap = 'round'
  g.strokeStyle = '#583316'
  g.lineWidth = 11
  g.beginPath()
  g.moveTo(25,-76)
  g.quadraticCurveTo(27,-139,71,-104)
  g.stroke()
  g.fillStyle = '#ffd540'
  for (let i=0; i<8; i++) {
    g.save()
    g.translate(71,-104)
    g.rotate(i * Math.PI / 4)
    g.fillRect(-3,9,6,14)
    g.restore()
  }
  g.fillStyle = '#2b3046'
  g.fillRect(-2,-98,47,24)
  const ball = g.createRadialGradient(-40,-55,3,0,0,100)
  ball.addColorStop(0,'#93a4c4')
  ball.addColorStop(.36,'#3e455b')
  ball.addColorStop(.83,'#101123')
  ball.addColorStop(1,'#313755')
  g.fillStyle = ball
  g.beginPath()
  g.arc(0,0,88,0,Math.PI*2)
  g.fill()
  g.strokeStyle = '#ff623a'
  g.lineWidth = 13
  g.beginPath()
  g.moveTo(-40,-38)
  g.lineTo(40,38)
  g.moveTo(40,-38)
  g.lineTo(-40,38)
  g.stroke()
  g.restore()
}

function sprite(g, f) {
  g.save()
  g.rotate(f.rotation)
  if (f.kind === BOMB) bomb(g, f.r)
  else g.drawImage(fruit,...sprites[f.kind],-f.r,-f.r,f.r*2,f.r*2)
  g.restore()
}

function half(g, f, side, angle, t) {
  const vx = -Math.sin(angle) * side * 1.72, vy = Math.cos(angle) * side * 1.72
  g.save()
  g.translate(f.x + f.r * vx * t, f.y + f.r * ((vy - 2.8) * t + 10*t*t))
  g.rotate(angle + side * t * 2.6)
  g.save()
  g.beginPath()
  g.rect(-f.r*1.4,0,f.r*2.8,side*f.r*1.5)
  g.clip()
  g.rotate(-angle)
  sprite(g, f)
  g.restore()
  g.scale(f.r, f.r)
  g.fillStyle = ['#edf269','#ffe1ac','#ffe388','#f9847b','#fff380','#ed9dff'][f.kind]
  g.beginPath()
  g.ellipse(0,0,.814,.22,0,0,2*Math.PI)
  g.fill()
  g.fillStyle = ['#ff394d','#fff3ca','#ffab08','#ff3253','#ffdf42','#9434cd'][f.kind]
  g.beginPath()
  g.ellipse(0,0,.744,.18,0,0,2*Math.PI)
  g.fill()
  if (f.kind === 0 || f.kind === 1) {
    g.fillStyle = '#482031'
    for (const x of [-.39,-.13,.13,.39]) {
      g.beginPath()
      g.ellipse(x,.04*side,.04,.021,x,0,Math.PI*2)
      g.fill()
    }
  }
  g.restore()
}

function drawNumber(g, f) {
  const r = f.r
  g.font = '1000 ' + Math.floor(r*(f.id < 10 ? .91 : .77)) + 'px Arial, sans-serif'
  g.textAlign = 'center'
  g.textBaseline = 'middle'
  g.lineJoin = 'round'
  g.strokeStyle = '#111629'
  g.lineWidth = Math.max(4, r*.105)
  const y = f.kind === 4 ? r*.22 : r*.09
  g.strokeText(String(f.id),0,y)
  g.fillStyle = '#fff'
  g.fillText(String(f.id),0,y)
}

export class Painter {
  constructor(canvas, viewport = canvas) {
    this.canvas = canvas
    this.g = canvas.getContext('2d', {alpha:false})
    this.camera = document.createElement('canvas')
    this.fx = []
    this.lines = []
    this.resize(viewport)
  }
  resize(viewport = this.canvas) {
    this.w = viewport.clientWidth
    this.h = viewport.clientHeight
    const scale = Math.min(window.devicePixelRatio || 1,2)
    this.canvas.width = Math.round(this.w*scale)
    this.canvas.height = Math.round(this.h*scale)
    this.g.setTransform(scale,0,0,scale,0,0)
    const k = Math.min(960/Math.max(this.w,this.h),1.75)
    this.camera.width = Math.round(this.w*k)
    this.camera.height = Math.round(this.h*k)
  }

  drawCamera(task, lead) {
    const g = this.camera.getContext('2d')
    const {width, height} = this.camera
    g.drawImage(this.canvas, 0, 0, width, height)
    g.save()
    if (this.round.replay) {
      g.scale(width / this.w, height / this.h)
      for (const f of this.round.fruits) {
        if (!f.visible || f.kind === BOMB) continue
        g.save()
        g.translate(f.x,f.y)
        drawNumber(g, f)
        g.restore()
      }
    } else if (lead != null) {
      const size = Math.round(Math.min(width, height) * .041)
      const half = size * 2.6
      g.font = 'bold ' + size + 'px sans-serif'
      g.textAlign = 'center'
      g.textBaseline = 'middle'
      for (const f of this.round.fruits) {
        if (!f.visible || f.kind === BOMB) continue
        const aim = this.round.position(f, this.round.elapsed + lead)
        if (aim.y >= this.h) continue
        const x = Math.max(half, Math.min(width - half, f.x * width / this.w))
        const y = Math.min(height - size, (f.y + f.r * .54) * height / this.h)
        const label = Math.round(1000 * aim.x / this.w) + ',' + Math.round(1000 * aim.y / this.h)
        g.fillStyle = '#102337'
        g.fillRect(x - half, y - size * .67, half * 2, size * 1.34)
        g.fillStyle = '#fff'
        g.fillText(label, x, y, size * 5)
      }
    } else {
      g.strokeStyle = 'rgba(8,42,78,.52)'
      g.lineWidth = 2
      g.setLineDash([7,6])
      g.beginPath()
      for (let i = 1; i < 5; i++) {
        const x = width*i/5, y = height*i/5
        g.moveTo(0,y)
        g.lineTo(width,y)
        g.moveTo(x,0)
        g.lineTo(x,height)
      }
      g.stroke()
      g.font = 'bold ' + Math.round(Math.min(width * .026, height * .03)) + 'px sans-serif'
      g.fillStyle = '#fff'
      g.textAlign = 'center'
      g.lineWidth = 4
      g.setLineDash([])
      for (let x = 100; x < 1000; x += 200) {
        for (let y = 300; y < 1000; y += 200) {
          const label = x + ',' + y
          g.strokeText(label,width*x/1000,height*y/1000)
          g.fillText(label,width*x/1000,height*y/1000)
        }
      }
    }
    g.restore()
    if (task) {
      const size = Math.floor(Math.min(width / (task.length + 1), width * .078, height * .068))
      const labelWidth = size * (task.length + 1)
      g.font = 'bold ' + size + 'px sans-serif'
      g.textAlign = 'center'
      g.fillStyle = '#fff7d4'
      g.fillRect((width - labelWidth)/2, 4, labelWidth, size*1.4)
      g.fillStyle = '#073c58'
      g.fillText(task, width/2, 4+size*1.05)
    }
  }

  snapshot(task, lead) {
    this.drawCamera(task, lead)
    return this.camera.toDataURL('image/jpeg', .9).split(',')[1]
  }

  streak(a,b,now) {
    this.lines.push({a,b,now})
  }

  split(f, angle, points, now) {
    const drops = Array.from({length: 24}, () => {
      const dir = Math.random()*Math.PI*2, speed = 1.8 + Math.random()*4.8
      return {x: Math.sin(dir)*speed, y: Math.cos(dir)*speed, size: .02 + Math.random()*.08}
    })
    this.fx.push({f,angle,points,now,drops})
    const end = d => ({x:f.x+d*f.r*Math.cos(angle), y:f.y+d*f.r*Math.sin(angle)})
    this.streak(end(-1.45),end(1.45),now)
  }

  draw(round) {
    this.round = round
    const {w,h,g} = this
    const now = round.elapsed
    const scale = Math.max(w/bg.width, h/bg.height)
    g.drawImage(bg,(w-bg.width*scale)/2,(h-bg.height*scale)/2,bg.width*scale,bg.height*scale)
    this.fx = this.fx.filter(e => now-e.now < .85)
    for (const {f,angle,now:start,drops} of this.fx) {
      const t = now - start
      g.save()
      g.globalAlpha = Math.min(1,(.85-t)*3)
      if (f.kind !== BOMB) {
        half(g,f,-1,angle,t)
        half(g,f,1,angle,t)
      } else if (t < .24) {
        g.fillStyle = 'rgba(255,72,20,' + (.33 - t * 1.35) + ')'
        g.fillRect(0,0,w,h)
      }
      drops.forEach((p,i) => {
        g.fillStyle = i%4 ? colors[f.kind] : '#fff8b3'
        g.beginPath()
        g.arc(f.x + f.r*p.x*t, f.y + f.r*(p.y*t+5*t*t), f.r*p.size*(1-t), 0, Math.PI*2)
        g.fill()
      })
      g.restore()
    }
    for (const f of round.fruits) {
      const r = f.r
      g.save()
      g.translate(f.x,f.y)
      g.shadowColor = '#0036545c'
      g.shadowOffsetY = r*.09
      g.shadowBlur = r*.13
      sprite(g, f)
      g.shadowColor = 'transparent'
      if (round.hand && this.showKeys && f.kind !== BOMB) drawNumber(g, f)
      g.restore()
    }
    this.lines = this.lines.filter(l => now-l.now < .22)
    for (const {a,b,now:born} of this.lines) {
      g.save()
      g.globalAlpha = 1-(now-born)/.22
      g.lineCap = 'round'
      g.beginPath()
      g.moveTo(a.x,a.y)
      g.lineTo(b.x,b.y)
      g.shadowColor = '#bbffff'
      g.shadowBlur = 12
      g.strokeStyle = '#39e7ff'
      g.lineWidth = 11*g.globalAlpha
      g.stroke()
      g.strokeStyle = 'white'
      g.lineWidth *= .56
      g.stroke()
      g.restore()
    }
    for (const {f,now:start,points} of this.fx) {
      const t = now-start
      g.save()
      g.globalAlpha = Math.min(1,(.85-t)*2)
      g.font = '1000 ' + Math.max(24, f.r*.58) + 'px Arial, sans-serif'
      g.textAlign = 'center'
      g.strokeStyle = '#552e20'
      g.lineWidth = 6
      g.lineJoin = 'round'
      const txt = (points > 0 ? '+' : '') + points
      const y = f.y - (.8+t*1.75)*f.r
      g.strokeText(txt,f.x,y)
      g.fillStyle = points > 0 ? '#ffef44' : '#ff533a'
      g.fillText(txt,f.x,y)
      g.restore()
    }
  }
}
