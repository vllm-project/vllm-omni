// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// How a thing on the page is called in a browser job, and how a step is told afterwards. The code finds its steps again by these words, such
// as `click button "Send"`, so a new wording has to be looked for in job_careful.mjs, job_finds.mjs, job_meant.mjs and job_replies.mjs too.
import { quoted } from '../../lib/text.mjs';

export const byNumber = (n) => `number ${n}`;
export const THE_PAGE = 'the page';
export const cell = (where, name, isByRow) => `${isByRow ? 'the cell in ' : ''}${where}${name ? ` (${quoted(name)})` : ''}`;
export function thing({ kind, hasLines, name, of, cell, place }) {
  const where = cell ? ` in row ${quoted(cell.row)}${cell.column ? `, column ${quoted(cell.column)}` : ''}` : place ? `, ${place}` : '';
  return `${kind}${hasLines ? ' with several lines' : ''}${name ? ` ${quoted(name)}` : ''}${of ? ` for ${quoted(of)}` : ''}${where}`;
}
export const covering = (kind, covers) => `${kind}, ${covers}`;
// A cell that wasn't found, as it was meant.
export const lostCell = ({ row, column }) =>
  `the cell in ${[row !== undefined && `row ${quoted(row)}`, column !== undefined && `column ${quoted(column)}`].filter(Boolean).join(', ')}`;
export const byName = quoted;

export const NO_STEP = 'no readable step';
export const openTab = (url) => `open a new tab at ${quoted(url)}`;
export const switchTab = (to) => `switch to tab ${quoted(to)}`;
export const navigateTo = (url) => `open ${quoted(url)} in this tab`;
export const goBack = () => 'go back to the previous page';
export const goForward = () => 'go forward to the next page';
export const clickInside = (what, drawing) => `click ${what} in drawing${drawing ? ` ${quoted(drawing)}` : ''}`;
export const click = (what) => `click ${what}`;
export const clickAt = (x, y) => `click the free place at ${x},${y}`;
export const type = (text, what) => `type ${quoted(text)} into ${what}`;
export const WAIT = 'wait';
export const scroll = (isUp, what) => `scroll ${isUp ? 'up' : 'down'} in ${what}`;
export const press = (key) => `press ${key}`;
export const drag = (what, to, value) =>
  value !== undefined
    ? `drag ${what} to ${value}`
    : `drag ${what} to ${Array.isArray(to) ? `${Math.round(to[0])},${Math.round(to[1])}` : to}`;
export const zoom = (direction, what) => `zoom ${direction} on ${what}`;
export const tell = (text) => `tell the person ${quoted(text)}`;
export const DONE = 'say that the job is done';
