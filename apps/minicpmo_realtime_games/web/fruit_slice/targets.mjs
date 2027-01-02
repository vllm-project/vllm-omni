// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export const fruitNames = ['西瓜', '苹果', '橙子', '草莓', '菠萝', '葡萄']
const skin = ['绿色', '红色', '橙色', '红色', '黄色', '紫色']
export const colorNames = ['红色', '绿色', '橙色', '黄色', '紫色']
const all = fruitNames.map((_, i) => i)
const groups = new Map(fruitNames.map((name, i) => [name, [i]]))
for (const color of colorNames) groups.set(color, all.filter(i => skin[i] === color))

function list(text) {
  const terms = text.split(/(?:、|和|跟|与|或|还有|以及|加上|[,+，])/).map(word => {
    const name = word.replace(/(?:的水果|水果|的)$/, '')
    const fruit = fruitNames.find((fruit, i) => name === skin[i] + fruit || name === skin[i] + '的' + fruit)
    if (fruit) return fruit
    return /^[红绿橙黄紫]$/.test(name) ? name + '色' : name
  })
  if (!terms.every(name => groups.has(name))) return null
  return {label:[...new Set(terms)].join('、'), kinds:[...new Set(terms.flatMap(name => groups.get(name)))]}
}

export function targetFor(input, previous = null) {
  if (Number.isInteger(input)) input = fruitNames[input]
  if (typeof input !== 'string' || !input || input.length > 64) return null
  const text = input.normalize('NFKC').replace(/[\s。！!]/gu, '')
    .replace(/^(?:现在|请|帮我)*(?:改成|换成|换为|只切|切一下|切)?/, '')
    .replace(/(?:的都切|都切|也切)$/, '')
  const add = /^(?:再加上|再加|加上|追加|再切|也切)/
  if (add.test(text)) {
    const extra = list(text.replace(add, ''))
    if (!previous || !extra) return null
    if (extra.kinds.every(i => previous.kinds.includes(i))) return previous
    return list((previous.label.includes('不含') || previous.label.startsWith('非')
      ? previous.kinds.map(i => fruitNames[i]).join('、') : previous.label) + '、' + extra.label)
  }
  const except = text.match(/^(?:除了|除|非)(.+?)(?:以外|之外|外)?$/)
  if (except) {
    const excluded = list(except[1])
    if (!excluded) return null
    const kinds = all.filter(i => !excluded.kinds.includes(i))
    return kinds.length ? {label:'非' + excluded.label, kinds} : null
  }
  const parts = text.split(/[,、]?(?:但是|但)?(?:不要切|不要|别切|不切|不含|排除|去掉)/)
  if (parts.length === 1) return list(text)
  if (parts.length !== 2) return null
  const included = parts[0] ? list(parts[0]) : previous
  const excluded = list(parts[1])
  if (!included || !excluded) return null
  const kinds = included.kinds.filter(i => !excluded.kinds.includes(i))
  if (!kinds.length) return null
  if (kinds.length === included.kinds.length) return included
  const label = included.label.includes('不含') || included.label.startsWith('非')
    ? kinds.map(i => fruitNames[i]).join('、') : included.label + '不含' + excluded.label
  return {label, kinds}
}

export const taskFor = label => label ? '只切' + label : ''
