// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

const axis = {type: 'integer', minimum: 0, maximum: 1000};
export const clickTool = {
  type: 'function', name: 'click',
  description: '鼠标左键点击画面中的位置。左上角(0,0)，右下角(1000,1000)，x 向右，y 向下。',
  parameters: {type: 'object', properties: {x: axis, y: axis}, required: ['x', 'y']},
};

export function validPoint(point) {
  return point && Object.keys(point).length === 2 &&
    [point.x, point.y].every(n => Number.isInteger(n) && n >= 0 && n <= 1000);
}

export function parseClick(call) {
  if (call.name !== clickTool.name) return null;
  try {
    const point = JSON.parse(call.arguments);
    return validPoint(point) ? point : null;
  } catch {
    return null;
  }
}

export const agentClick = Symbol('agentClick');

export function clickAt(surface, point, allowed) {
  if (!validPoint(point)) return {ok: false, error: 'invalid_call'};
  const {left, top, width, height} = surface.getBoundingClientRect();
  if (document.hidden || width < 1 || height < 1) return {ok: false, error: 'not_visible'};
  const clientX = Math.round(left + point.x * (width - 1) / 1000);
  const clientY = Math.round(top + point.y * (height - 1) / 1000);
  const target = document.elementFromPoint(clientX, clientY);
  if (!target || !surface.contains(target) || !allowed(target)) return {ok: false, error: 'miss'};

  const event = new MouseEvent('click', {clientX, clientY, bubbles: true, cancelable: true, view: window});
  event[agentClick] = {ok: false, error: 'not_handled'};
  target.dispatchEvent(event);

  const mark = document.createElement('div');
  mark.style.cssText = 'position:fixed;pointer-events:none;z-index:10;width:20px;height:20px;' +
    'border:3px solid white;border-radius:50%;box-shadow:0 0 0 2px #172332,0 0 0 6px #00c6ff88';
  mark.style.left = clientX - 10 + 'px';
  mark.style.top = clientY - 10 + 'px';
  document.body.append(mark);
  mark.animate({scale: [.6, 1.7], opacity: [1, 0]}, 400).onfinish = () => mark.remove();
  return event[agentClick];
}
