// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// How a table, a board or a calendar is told in a browser job, and what the page says about it: what lies around a place, its numbers
// and times in order, its days. Which of it is said is decided by job_map.mjs, job_days.mjs, job_order.mjs, job_times.mjs and
// job_ways.mjs.
import { nth, quoted } from '../../lib/text.mjs';
export { nth };
export const EMPTY = '(empty)';

// How a step to a cell is written down, only where there is a table.
export const CELL_RULES = [
  '{"do": "click", "row": "3", "column": "B"}   clicks the cell of a table or board in this row and column. Cells need no letter',
  '{"do": "type", "row": "3", "column": "B", "text": "7"}   replaces what is in this cell',
];

export const CELL_EXAMPLE = `The job: Click the status of the lightest parcel from Lund.

Steps so far:
none

What can be seen now:
- table "Parcels", 3 rows, columns: Number | From | Weight | Status
  row "P1": From: Lund | Weight: 8 | Status: open
  row "P2": From: Bergen | Weight: 2 | Status: open
  row "P3": From: Lund | Weight: 5 | Status: open

Nothing here can be scrolled.

The right answer:
From Lund are P1 with 8 and P3 with 5. 5 is less than 8, so it is the status of P3.
{"do": "click", "row": "P3", "column": "Status"}`;

// Where something stands.
export const inRow = (row) => `row ${quoted(row)}`;
export const inColumn = (column) => `column ${quoted(column)}`;
export const atCell = (row, column) => `${inRow(row)}, ${inColumn(column)}`;
export const atHead = (column) => `the head of ${inColumn(column)}`;
export const atRow = (row, title) => `${inRow(row)}${title ? `, ${title}` : ''}`;
export const atDay = (day, row, column) => `day ${day} (${atCell(row, column)})`;
export const HEAD_OF_ROW = 'the first cell of the row';
export const saying = (where, text) => `${where}, ${quoted(text)}`;
export const spotOf = (where, text) => `${where} (${quoted(text)})`;
const standing = ([said, where]) => `${said} (${where})`;

// The table itself, line by line.
export const lettered = (letter, kind, name, now) => `${letter}. ${kind}${name ? ` ${quoted(name)}` : ''}${now ? `, now: ${now}` : ''}`;
export const holding = (things, beside) => [...things, beside].filter(Boolean).join('; ');
export const looking = (text, colour, isBoard) => [isBoard && text ? quoted(text) : text, colour].filter(Boolean).join(', ') || EMPTY;
export const marked = (look) => (String(look ?? '').includes('marked') ? look : `${look} (marked)`);
export function headLine({ kind, nr, name, isBoard, rows, columns }) {
  const title = `- ${kind}${nr ? ` ${nr}` : ''}${name ? ` ${quoted(name)}` : ''}`;
  return isBoard ? `${title}, ${rows} rows from top to bottom, ${columns.length} columns from left to right:` : `${title}, ${rows} rows, columns: ${columns.filter(Boolean).join(' | ')}`;
}
export const rowLine = (row, cells, isUsual, order) =>
  `  ${inRow(row)}: ${cells.map(([column, look]) => `${column}: ${look}`).join(' | ') || (isUsual ? 'only such squares' : EMPTY)}${order ? `. In this row the ${order}` : ''}`;
export const sightLine = (side) => (side ? `  out of sight now, further ${side === 'below' ? 'down' : 'up'}:` : '  in sight:');
export const lastLines = ({ facts, isUsed, usual, left }) =>
  [...facts.map((fact) => `  ${fact}`), isUsed && '  A cell with something in it can be clicked too, by its row and column', usual && `  All other squares: ${usual}.`, left && `  and ${left} more rows`].filter(Boolean);

// What lies around a place.
const BESIDE = { up: 'above it', down: 'below it', left: 'left of it', right: 'right of it' };
const TOWARDS = { ...BESIDE, left: 'to the left of it', right: 'to the right of it' };
export const nothingBeside = (way) => `${BESIDE[way]} nothing`;
export const besideIt = (way, places) => `${BESIDE[way]} ${places.join(' and ')}`;
export const rowsBeside = (way, places) => `${BESIDE[way]} ${places.map((there, index) => (index ? `${index + 1} rows ${BESIDE[way].split(' ')[0]} ` : '') + there).join(', ')}`;
export const bothWays = (upright, across, there) => `${TOWARDS[upright]} and one ${TOWARDS[across].replace(' of it', '')} ${there}`;
export const furtherOn = (step, way, there) => `${step} ${TOWARDS[way]} ${there}`;
const capitalizeFirst = (s) => (s ? s[0].toUpperCase() + s.slice(1) : '');

// A street or the like between two rows is put before the row on that side.
export function withLane(around, way, lane) {
  const head = `${BESIDE[way]} `;
  const target = `${head}row `;
  if (around.startsWith(target)) return `${head}across ${quoted(lane)} ${around.slice(head.length)}`;
  const midTarget = `; ${target}`;
  const idx = around.indexOf(midTarget);
  if (idx === -1) return around;
  const insertAt = idx + 2 + head.length;
  return `${around.slice(0, insertAt)}across ${quoted(lane)} ${around.slice(insertAt)}`;
}

// A place that the job names, or the person's own.
export const about = (place, around, more) => [place, capitalizeFirst(around), ...more].filter(Boolean).join('. ');
export const ownPlace = (told) => `The person's own place: ${told}`;
export const namedPlace = (told) => `Named in the job: ${told}`;
export const placesBetween = (places) => `Between these two: ${places.map(({ where, text }) => saying(where, text)).join('; ')}`;
export const orderInRowBeside = (side, row, order) => `In the row ${side} it, ${inRow(row)}, the ${order}`;
export const othersInRow = (columns) => `The others in its row: ${columns.map(inColumn).join(', ')}`;
export const orderInColumn = (column, order) => `In ${inColumn(column)} the ${order}`;
export const without = (kinds, places) => `Without ${kinds.map(quoted).join(' or ')}: ${places.join('; ')}`;

// Rows and columns counted.
export const countedFrom = (side) => `Counted from the ${side}`;
export const countedBack = (side, what, names) => `${countedFrom(side)}, the ${what} are ${names.map((name, index) => `${nth(index + 1)} ${quoted(name)}`).join(', ')}`;
export const countedDown = (which, rows) => `${countedFrom('top')}${which}: ${rows.map(({ name, title }, index) => `${nth(index + 1)} ${atRow(name, title)}`).join('; ')}`;
export const withoutHeads = (row) => `, without the names of the columns in ${inRow(row)}`;
const rowsWith = (kind, column) => `only the rows with ${quoted(kind)} in ${quoted(column)}`;
export const onlyRowsWith = (kind, column) => `, ${rowsWith(kind, column)}`;
export const ofRowsWith = (kind, column, line) => `O${rowsWith(kind, column).slice(1)}: ${line}`;

// Numbers in order.
export const LENGTH_OF_TIME = 'length of time';
const endsOf = (isYears) => (isYears ? ['earliest', 'latest'] : ['lowest', 'highest']);
const sidesOf = (isYears) => (isYears ? ['earlier', 'later'] : ['lower', 'higher']);
export function inOrder({ label, isYears }, things, others) {
  const [first, last] = endsOf(isYears);
  const rest = others.length ? `; without such a number: ${others.map(([where, text]) => (text ? saying(where, text) : where)).join(', ')}` : '';
  return `${quoted(label)} from the ${first} to the ${last}: ${things.map(standing).join(', ')}${rest}`;
}
export const alike = (said, places, more) => standing([said, `${places.join(' and ')}${more ? ` and ${more} more` : ''}`]);
export function endsIn({ label, isYears }, first, last) {
  const [low, high] = endsOf(isYears);
  return `${low} ${quoted(label)}: ${first}, ${high}: ${last}`;
}
export const ofAll = (ends) => `Of all here the ${ends}`;
export function inItsRow({ label, isYears }, below, above) {
  const [lower, higher] = sidesOf(isYears);
  const told = (things) => things.map(standing).join(', ') || 'none';
  return `In its row, ${quoted(label)} ${lower}: ${told(below)}; ${higher}: ${told(above)}`;
}
export function nextTo({ label, isYears }, said, before, after) {
  const [lower, higher] = sidesOf(isYears);
  return `By ${quoted(label)} ${said}, the next ${lower} is ${before || 'none'}, the next ${higher} is ${after || 'none'}`;
}
export const inTime = (what, things, others) =>
  `${what ? quoted(what) : 'Times'} from the earliest to the latest: ${things.map(standing).join(', ')}${others.length ? `; without such a time: ${others.join(', ')}` : ''}`;

// The days of a calendar.
export const daysCalled = (name, days) => `The days ${quoted(name)} of this month: ${days.map(({ day, row }, index) => standing([`${nth(index + 1)} ${day}`, inRow(row)])).join(', ')}`;
export const dayWith = (where, text) => (text ? saying(where, text) : `${where}, nothing on it`);
export const fromDay = (here, there) => `From ${here}: ${there.join('; ')}`;
export const daysAway = (days, isLater, there) => `${days} ${days > 1 ? 'days' : 'day'} ${isLater ? 'later' : 'earlier'} is ${there}`;
export const weekAway = (isAfter, row, things) =>
  `the week ${isAfter ? 'after' : 'before'} it is ${inRow(row)}${things.length ? `, with ${things.map(([day, text]) => `${day} ${quoted(text)}`).join(', ')} from its first day to its last` : ', with nothing on it'}`;
export const inTimeAround = (here, ways) => `In time ${ways.map(([isAfter, there]) => `${isAfter ? 'after' : 'before'} ${here} comes ${there || 'nothing more'}`).join('; ')}`;
export const daysFrom = (side, days) => `${countedFrom(side)} of the month: ${days.map((day, index) => `${nth(index + 1)} ${day}`).join('; ')}`;
