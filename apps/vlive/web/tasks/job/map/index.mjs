// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The switch `map`: table, grid, board, and canvas coordinate grounding, row/column serialization, and cell step resolution
// (zero regexes, zero natural-language word lists).
import { bare, colourOf, normalizeTokens, segmentGraphemes, wordTokens } from '../../../lib/text.mjs';
import { drawings, reply, tables } from '../../../models/index.mjs';
import { DAY, daysFacts, isCalendar, ORDINAL, weekdayIndexOf } from './days.mjs';
import { parseBox4InText } from './drawing.mjs';
import { aroundIt, inOrder, isAboutAmount, isAboutPlace, isBetween, isYou, namedIn, orderOnPlan, saysWhereIAm } from './order.mjs';
import { inTime } from './times.mjs';
import { colouredIn, countedBack, countedDown, countLetters, hasUnspacedScript, isAboutLack, isAboutRow, isLetterGrapheme, jobRefsOf, jobTextOf, lacking, wantsRow, waysIn } from './ways.mjs';

export const isCell = ({ kind }) => kind === 'cell';
export const gridsOn = (controls) => controls.filter(({ grid }) => grid);
export const drawingsOn = (controls) => controls.filter(({ kind, n }) => kind === 'drawing' && n);

export const MOST_LETTERS = 7000;
const [MOST_COLUMNS_WITH_EMPTY, MOST_SQUARES, MOST_WORDS, MOST_BETWEEN, MOST_NAMED] = [12, 64, 6, 4, 2];

const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isAsciiAlpha = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
const isAsciiUpper = (c) => c >= 'A' && c <= 'Z';
const isAsciiWord = (c) => isAsciiAlpha(c) || isAsciiDigit(c) || c === '_';
const isSpace = (c) => c === ' ' || c === '\t' || c === '\n' || c === '\r';
const isFieldKind = (kind = '') => String(kind).split(' ').at(-1) === 'field';

function shownIn(cell, inside, isBoard, held) {
  const { text, colour, isMarked, beside } = cell;
  if (held.length) return tables.holding(held.map(({ tag, n, kind, name, now }) => tables.lettered(tag ?? n, kind, name, now)), beside);
  const said = inside ? tables.lettered(inside.tag ?? inside.n, inside.kind, text, inside.now) : tables.looking(text, colour && colourOf(colour).name, isBoard);
  return isMarked ? tables.marked(said) : said;
}

function usualLook(grid, looks) {
  if (grid.kind !== 'board' || looks.length <= MOST_SQUARES) return '';
  const counts = new Map();
  for (const look of looks) counts.set(look, (counts.get(look) ?? 0) + 1);
  const [look, count] = [...counts].sort(([, a], [, b]) => b - a)[0] ?? [];
  return count > looks.length / 2 ? look : '';
}

function isNumberCell({ text }) {
  const s = String(text ?? '');
  let [i, wCount] = [0, 0];
  while (i < s.length && !isAsciiWord(s[i])) i += 1;
  if (i >= s.length || !isAsciiDigit(s[i])) return false;
  while (i < s.length && (isAsciiDigit(s[i]) || s[i] === '.' || s[i] === ',')) i += 1;
  while (i < s.length && !isAsciiWord(s[i])) i += 1;
  while (i < s.length && isAsciiWord(s[i])) { wCount += 1; i += 1; }
  return i === s.length && wCount <= 3;
}

const isHeaded = ({ rows: [first, ...others], columns }) =>
  others.length > 2 &&
  first.cells.filter(({ text, column }) => text && text !== first.name && column < columns.length).length > 1 &&
  first.cells.every((cell) => !isNumberCell(cell) || cell.text === first.name) &&
  columns.some((_, column) => others.filter(({ name, cells }) => cells.some((cell) => cell.column === column && cell.text !== name && isNumberCell(cell))).length >= 0.6 * others.length);

function replaceFirstNumberOrSingleCap(name) {
  const s = String(name ?? '');
  for (let i = 0; i < s.length; i += 1) {
    if (isAsciiDigit(s[i])) {
      let j = i + 1;
      while (j < s.length && isAsciiDigit(s[j])) j += 1;
      return `${s.slice(0, i)}#${s.slice(j)}`;
    }
    if (isAsciiUpper(s[i]) && !isAsciiWord(s[i - 1] ?? '') && !isAsciiWord(s[i + 1] ?? '')) return `${s.slice(0, i)}#${s.slice(i + 1)}`;
  }
  return s;
}

const kindOfName = (name) => (DAY.test(name) ? 'day' : replaceFirstNumberOrSingleCap(name));
const isPlan = ({ kind, grid }) => {
  const heads = grid.columns.filter(Boolean).map(kindOfName);
  const isAlike = [heads, heads.slice(1)].some((some) => some.length > 2 && new Set(some).size === 1);
  return kind === 'board' || isCalendar(grid) || (isAlike && !isHeaded(grid));
};

function groupsIn(rows, columns, job) {
  const text = jobTextOf(job);
  const said = ` ${bare(text)} `;
  return columns.flatMap((name, column) => {
    const texts = rows.map(({ cells }) => cells.find((cell) => cell.column === column)?.text ?? '');
    const kinds = new Set(texts.filter(Boolean));
    if (kinds.size < 2 || kinds.size > MOST_WORDS || kinds.size > rows.length / 2) return [];
    const isSaid = (kind) => (hasUnspacedScript(kind) ? text.includes(kind) : countLetters(kind) >= 1 && Boolean(bare(kind)) && said.includes(` ${bare(kind)} `));
    const named = [...kinds].filter(isSaid);
    return named.length === 1 ? [{ name, kind: named[0], column, rows: rows.filter((_, index) => texts[index] === named[0]) }] : [];
  });
}

function isNamedColumn(name, job) {
  const text = jobTextOf(job);
  if (hasUnspacedScript(name ?? '')) return Boolean(name) && text.includes(name);
  const said = bare(name);
  if (said.length <= 1) return false;
  if (` ${bare(text)} `.includes(` ${said} `)) return true;
  const colDay = weekdayIndexOf(name);
  return colDay > 0 && said.length >= 3 && bare(text).split(' ').some((word) => word.length >= 3 && weekdayIndexOf(word) === colDay);
}

const hasTwoAdjacentLetters = (text) => {
  const glyphs = segmentGraphemes(text);
  for (let i = 0; i + 1 < glyphs.length; i += 1) if (isLetterGrapheme(glyphs[i]) && isLetterGrapheme(glyphs[i + 1])) return true;
  return false;
};

function gridFacts(one, job) {
  const { grid } = one;
  const { columns } = grid;
  const text = jobTextOf(job);
  const hasJob = Boolean(text || jobRefsOf(job).length);
  const isTitled = isHeaded(grid);
  const rows = isTitled ? grid.rows.slice(1) : grid.rows;
  const isList = !isPlan(one);
  const nameOf = (column) => columns[column] || `${column + 1}`;
  const look = ({ colour }) => (colour ? colourOf(colour).name : '');
  const isPlaceToo = columns[0] && kindOfName(columns[0]) === kindOfName(columns[1]);
  const all = rows.flatMap(({ name, cells }, row) =>
    cells.map((cell) => ({
      row, column: cell.column, wide: cell.wide, deep: cell.deep, text: cell.text || look(cell), look: look(cell),
      hue: cell.colour ? colourOf(cell.colour).hue : '', where: isList ? tables.inRow(name) : tables.atCell(name, nameOf(cell.column)),
      name, cell, isSelf: cell.isSelf === true, isHead: !isList && !isPlaceToo && !cell.column && cell.text === name,
    })),
  );
  const places = all.filter(({ isHead }) => !isHead);
  const size = { top: 0, rows: rows.length, left: 0, columns: columns.length };
  if (places.length < 4 || (grid.isFlipped && !isList)) return { facts: [] };
  const mine = isList || (hasJob && !saysWhereIAm(job)) ? [] : places.filter((p) => isYou(p, job));
  const [isAmount, isMonth] = [!hasJob || isAboutAmount(job), isCalendar(grid)];
  const order = !isList && !isMonth ? orderOnPlan(places, job) : null;
  const waySet = new Set(waysIn(job));
  const mates = (here) => places.filter((p) => p !== here && p.row < here.row + (here.deep ?? 1) && here.row < p.row + (p.deep ?? 1));
  const beyond = (here) =>
    [...(waySet.has('up') ? [['above', here.row - 1]] : []), ...(waySet.has('down') ? [['below', here.row + (here.deep ?? 1)]] : [])]
      .filter(([, row]) => rows[row] && order?.inRow(row, nameOf))
      .map(([side, row]) => tables.orderInRowBeside(side, rows[row].name, order.inRow(row, nameOf)));
  const across = (here, words) =>
    (one.between ?? []).reduce((said, { above, below, text: laneText }) => {
      const way = here.name === below ? 'up' : here.name === above ? 'down' : '';
      return way ? tables.withLane(said, way, laneText) : said;
    }, words);
  const told = (here) =>
    tables.about(tables.saying(here.where, here.text), across(here, aroundIt(here, all, isList, size, job)), [
      order?.besides(here), isAboutRow(job) && order?.inItsRow(here, nameOf), ...beyond(here),
      !isList && wantsRow(job) && mates(here).length && tables.othersInRow(mates(here).map(({ column }) => nameOf(column))),
    ]);
  const inColumns = order && hasJob ? columns.flatMap((name, column) => {
    const ends = isNamedColumn(name, job) && order.inColumn(column, (row) => tables.inRow(rows[row].name));
    return ends ? [tables.orderInColumn(name, ends)] : [];
  }) : [];
  const isPlaces = hasJob && (isMonth || order || isAboutPlace(job) || isAboutRow(job));
  const named = isPlaces ? [...new Set([...namedIn(job, places), ...(isList ? [] : colouredIn(job, places))])].filter((here) => !mine.includes(here)) : [];
  const [first, last] = hasJob && isBetween(job) && named.length === 2 ? named.toSorted((a, b) => a.row - b.row || a.column - b.column) : [];
  const middle = first && (first.row === last.row || first.column === last.column)
    ? places.filter((p) => p !== first && p !== last && p.row >= first.row && p.row <= last.row && p.column >= Math.min(first.column, last.column) && p.column <= Math.max(first.column, last.column))
    : [];
  const without = hasJob && !isList && isAboutLack(job) && lacking(places);
  const around = [
    ...(mine.length === 1 ? [tables.ownPlace(told(mine[0]))] : []),
    ...named.slice(0, 3).map((here) => tables.namedPlace(told(here))),
    ...(middle.length && middle.length <= MOST_BETWEEN ? [tables.placesBetween(middle)] : []),
    ...(without ? [without] : []),
    ...(isMonth ? daysFacts(grid, job, named.map(({ cell }) => cell)) : grid.isFlipped ? [] : countedBack(job, rows.map(({ name }) => name), isList ? [] : columns.map((_, column) => nameOf(column)).slice(isPlaceToo || !all.some(({ isHead }) => isHead) ? 0 : 1))),
  ];
  if (!isList) return { facts: [...around, ...(inColumns.length <= MOST_NAMED ? inColumns : []), ...(order?.ofAll ? [order.ofAll] : [])], inRow: (row) => order?.inRow(row, nameOf) };
  const titleOf = (row, column) => row.cells.find(({ text: cellText, column: at }) => cellText && at !== column && hasTwoAdjacentLetters(cellText) && cellText !== row.name)?.text;
  const groups = groupsIn(rows, columns, job).filter((group) => group.rows.length > 1 && group.rows.length < rows.length);
  if (hasJob && ORDINAL.test(job) && !grid.isFlipped) {
    const namedRows = (some) => some.map((row) => ({ name: row.name, title: titleOf(row) }));
    if (isTitled) around.push(...countedDown(job, namedRows(rows), tables.withoutHeads(grid.rows[0].name)));
    for (const group of groups.slice(0, 2)) around.push(...countedDown(job, namedRows(group.rows), tables.onlyRowsWith(group.kind, group.name || group.column + 1)));
  }
  if (!isAmount) return { facts: around };
  const orders = (some) => columns.flatMap((name, column) => {
    const heading = isTitled ? grid.rows[0].cells.find((cell) => cell.column === column)?.text || name : name;
    const things = some.map((row) => ({ text: row.cells.find((cell) => cell.column === column)?.text, where: tables.atRow(row.name, titleOf(row, column)?.slice(0, 24)), isName: row.cells[column]?.text === row.name }));
    if (things.every(({ isName }) => isName)) return [];
    const found = inOrder(things, heading || `${column + 1}`);
    return found.length ? found : inTime(things, heading || `${column + 1}`);
  });
  const ofGroups = groups.slice(0, 2).flatMap((group) => orders(group.rows).map((line) => tables.ofRowsWith(group.kind, group.name || group.column + 1, line)));
  return { facts: [...around, ...orders(rows), ...ofGroups] };
}

export function gridLines(one, controls, nr, room = { letters: MOST_LETTERS }, job = '') {
  const { kind, name, of, grid } = one;
  const { columns, rows } = grid;
  const thingIn = ({ tag, n }) => tag && controls.find((c) => c.n === n);
  const heldIn = ({ held = [] }) => held.map((n) => controls.find((c) => c.n === n)).filter(Boolean);
  const lookOf = (cell) => shownIn(cell, thingIn(cell), kind === 'board', heldIn(cell));
  const [usual, isWide] = [usualLook(grid, rows.flatMap(({ cells }) => cells.map(lookOf))), columns.length > MOST_COLUMNS_WITH_EMPTY];
  const head = tables.headLine({ kind, nr, name: name || of, isBoard: kind === 'board', rows: rows.length, columns });
  const { facts: all, inRow } = gridFacts(one, job);
  const ends = (one.cut ?? []).map((from) => tables.countedFrom({ above: 'top', below: 'bottom' }[from] ?? from));
  const facts = all.filter((fact) => !ends.some((start) => fact.startsWith(start)));
  let [side, left] = ['', 0];
  const lines = rows.flatMap((row, nth) => {
    const isNamed = ({ column, text }) => column === 0 && (text === row.name || !columns[0]);
    const cells = row.cells
      .filter((cell) => !isNamed(cell) || thingIn(cell) || cell.held)
      .map((cell) => [columns[cell.column] || `${cell.column + 1}`, lookOf(cell)])
      .filter(([, look]) => look !== usual && !(isWide && look === tables.EMPTY));
    const line = tables.rowLine(row.name, cells, Boolean(usual), inRow?.(nth));
    if (row.out) room.letters -= line.length;
    if (row.out && room.letters < 0) { left += 1; return []; }
    const isElsewhere = row.out !== side;
    side = row.out;
    return [isElsewhere && tables.sightLine(side), line].filter(Boolean);
  });
  const isUsed = rows.some(({ cells }) => cells.some((cell) => cell.isUsed && cell.beside && heldIn(cell).length));
  return [head, ...lines, ...tables.lastLines({ facts: [...facts, ...(one.notes ?? [])], isUsed, usual, left })].join('\n');
}

export const inGrids = (controls) => new Set(gridsOn(controls).flatMap(({ grid }) => grid.rows.flatMap(({ cells }) => cells.flatMap(({ tag, n, held = [] }) => (tag ? [n] : held)))));
export function mapRules(controls) {
  const how = [...(gridsOn(controls).length ? tables.CELL_RULES : []), ...(drawingsOn(controls).length ? [drawings.SPOT_RULE] : [])];
  return how.length ? `\n${how.join('\n')}` : '';
}
export const mapExamples = (controls) => [gridsOn(controls).length && tables.CELL_EXAMPLE, drawingsOn(controls).length && drawings.SPOT_EXAMPLE];

function countWhitespaceWords(words) {
  let [count, inWord] = [0, false];
  for (const ch of String(words ?? '')) if (isSpace(ch)) inWord = false; else if (!inWord) { count += 1; inWord = true; }
  return count;
}

export function asThing({ on, goal, spot, x, y }) {
  if (spot) return { kind: 'button', name: spot.what, x, y, w: 1, h: 1 };
  const name = isCell(goal) ? [goal.name, goal.name.split('; ')[0]].find((w) => countWhitespaceWords(w) <= 3) ?? '' : goal.name;
  return { ...goal, n: on, kind: 'button', name, of: '', where: isCell(goal) ? goal.of : '' };
}

const plainly = (word) => bare(String(word)) || String(word).trim();
const same = (one, other) => plainly(one) === plainly(other);
const HEAD_ROW_KEYS = new Set(['head', 'header', 'title']);

function cellIn(controls, { row, column, table }) {
  const all = gridsOn(controls);
  const digitsOnly = (v) => [...String(v)].filter(isAsciiDigit).join('');
  const chosen = all.length > 1 && table !== undefined ? all.filter((_, index) => String(index + 1) === digitsOnly(table)) : all;
  const grids = chosen.length ? chosen : all;
  if (!grids.length) return { why: reply.NO_TABLE };
  const columnIn = ({ grid }) => {
    if (column === undefined) return 0;
    const at = grid.columns.findIndex((name) => name && same(name, column));
    if (at >= 0) return at;
    const nth = Number(column);
    return Number.isInteger(nth) && nth > 0 && nth <= grid.columns.length ? nth - 1 : -1;
  };
  const rowsIn = ({ grid }) => {
    const byName = grid.rows.filter(({ name }) => same(name, row));
    return byName.length ? byName : grid.rows.filter(({ cells }) => cells.some(({ column: at, text }) => at === 0 && text && same(text, row)));
  };
  const isHead = (one) => row === undefined || HEAD_ROW_KEYS.has(String(row).toLowerCase()) || (row !== undefined && !rowsIn(one).length && one.grid.columns.some((name) => name && same(name, row)));
  const found = grids.flatMap((one) => {
    const at = columnIn(one);
    if (at < 0) return [];
    if (isHead(one)) return one.grid.heads.filter((head) => head.column === at).map((head) => ({ one, where: tables.atHead(one.grid.columns[at]), cell: head }));
    return rowsIn(one).flatMap(({ name, cells }) => {
      const cell = cells.find((each) => each.column === at) ?? (column === undefined && cells[0]);
      return cell ? [{ one, cell, where: column === undefined ? tables.inRow(name) : tables.atCell(name, one.grid.columns[at] || at + 1) }] : [];
    });
  });
  if (found.length === 1) return found[0];
  if (found.length) return { why: grids.length > 1 ? reply.inManyTables(all.length) : reply.manyRows(row) };
  const [{ grid }] = grids;
  return row !== undefined && !grids.some((one) => rowsIn(one).length) ? { why: reply.noRow(row, grid.rows.map(({ name }) => name)) } : { why: reply.noColumn(grid.columns.filter(Boolean)) };
}

function asCell(word) {
  const s = String(word).trim();
  let i = 0;
  while (i < s.length && isAsciiAlpha(s[i])) i += 1;
  if (i < 1 || i > 2) return undefined;
  const rest = s.slice(i);
  return rest.length >= 1 && rest.length <= 4 && [...rest].every(isAsciiDigit) ? [s.slice(0, i), rest] : undefined;
}

function asSquare(word) {
  let s = String(word).trim();
  if (s.startsWith('(')) s = s.slice(1);
  if (s.endsWith(')')) s = s.slice(0, -1);
  const low = s.toLowerCase().trim();
  let i = 0;
  while (i < low.length && isAsciiAlpha(low[i])) i += 1;
  const pre = low.slice(0, i);
  if (pre !== '' && pre !== 'r' && pre !== 'row') return undefined;
  while (i < low.length && isSpace(low[i])) i += 1;
  const rStart = i;
  while (i < low.length && isAsciiDigit(low[i])) i += 1;
  const rStr = low.slice(rStart, i);
  if (rStr.length < 1 || rStr.length > 3) return undefined;
  while (i < low.length && isSpace(low[i])) i += 1;
  if (i < low.length && ',;/ -'.includes(low[i])) i += 1;
  while (i < low.length && isSpace(low[i])) i += 1;
  const cPreStart = i;
  while (i < low.length && isAsciiAlpha(low[i])) i += 1;
  const cPre = low.slice(cPreStart, i);
  if (cPre !== '' && cPre !== 'c' && cPre !== 'col' && cPre !== 'column') return undefined;
  while (i < low.length && isSpace(low[i])) i += 1;
  const cStart = i;
  while (i < low.length && isAsciiDigit(low[i])) i += 1;
  const cStr = low.slice(cStart, i);
  return cStr.length >= 1 && cStr.length <= 3 && i === low.length ? [rStr, cStr] : undefined;
}

const isUpperTag = (v) => {
  const s = String(v ?? '');
  return (s.length === 1 || s.length === 2) && [...s].every(isAsciiUpper);
};
function isMaybeCellCode(raw) {
  const s = String(raw ?? '');
  let i = 0;
  while (i < s.length && !isAsciiWord(s[i])) i += 1;
  const start = i;
  while (i < s.length && isAsciiWord(s[i])) i += 1;
  const core = s.slice(start, i);
  if (core.length < 1 || core.length > 4 || !isAsciiDigit(core.at(-1))) return false;
  while (i < s.length && !isAsciiWord(s[i])) i += 1;
  return i === s.length;
}

function letteredBy({ row, column }, controls) {
  if (!isUpperTag(row) || column === undefined) return undefined;
  const isNamed = (name) => wordTokens(name).some((word) => word.toLowerCase() === row.toLowerCase());
  const isInTable = ({ grid }) => grid.rows.some(({ name, cells }) => isNamed(name) || cells.some(({ column: at, text }) => at === 0 && isNamed(text))) || grid.columns.some((name) => isNamed(name) || (name && same(name, column)));
  const one = controls.find(({ n, tag }) => n && tag === row);
  const [name, said] = [bare(one?.name ?? ''), bare(String(column))];
  return name && said && (name.includes(said) || said.includes(name)) && !gridsOn(controls).some(isInTable) ? one : undefined;
}

function letteredIn({ row, column }, controls) {
  const one = isUpperTag(column) && controls.find(({ n, tag }) => n && tag === column);
  const grids = gridsOn(controls).map(({ grid }) => grid);
  if (!one || row === undefined || grids.some(({ columns }) => columns.some((name) => name && same(name, column)))) return undefined;
  return grids.some(({ rows }) => rows.some(({ name, cells }) => same(name, row) && cells.some(({ n, held = [] }) => n === one.n || held.includes(one.n)))) ? one : undefined;
}

const EDITABLE_CELL_KINDS = new Set(['dropdown', 'list', 'slider']);
export function placed(step, controls, cells) {
  const { row, column, table, what, ...rest } = step;
  if (step.do !== 'click' && step.do !== 'type') return { step };
  const nothing = (why) => ({ why });
  const toCell = (where) => into(cellIn(controls, where));
  const into = ({ cell, where: called, why }) => {
    if (why) return nothing(why);
    if (cell.spot === null) return nothing(reply.nothingAt(called));
    if (cell.spot) return step.do === 'click' ? { step: rest, spot: { at: cell.spot, what: tables.spotOf(called, cell.text) } } : nothing(reply.isPainted(called));
    if (!cell.n) return nothing(reply.isTooFar(called));
    const inside = cell.tag && controls.find(({ n }) => n === cell.n);
    if (inside) return { step: { ...rest, on: inside.n } };
    const held = (cell.held ?? []).map((n) => controls.find((one) => one.n === n)).filter(Boolean);
    const fits = held.filter(({ kind }) => step.do === 'click' || isFieldKind(kind) || EDITABLE_CELL_KINDS.has(kind));
    const isItself = step.do === 'click' && cell.beside && cell.isUsed;
    if (fits.length === 1 && !isItself && (held.length === 1 || step.do === 'type')) return { step: { ...rest, on: fits[0].n } };
    if (held.length && !isItself) return nothing(reply.holdsMore(called, held.map((one) => tables.lettered(one.tag ?? one.n, one.kind, one.name))));
    const goal = cells.find(({ n }) => n === cell.n) ?? { n: cell.n, kind: 'cell', name: cell.text };
    return { step: { ...rest, on: cell.n }, goal: { ...goal, of: called } };
  };
  const lettered = letteredBy(step, controls) ?? letteredIn(step, controls);
  if (lettered) return placed({ ...rest, ...(what && { what }), on: lettered.n }, controls, cells);
  if (row !== undefined || column !== undefined) return toCell({ row, column, table });
  const target = controls.find(({ n }) => n && n === step.on);
  const drawing = target?.kind === 'drawing' ? target : what && !target && drawingsOn(controls).length === 1 ? drawingsOn(controls)[0] : null;
  if (drawing && step.do === 'click') return what ? { step: rest, find: { drawing, what: String(what).trim() } } : nothing(reply.wholeDrawing(drawing.tag ?? drawing.n));
  if (Number.isInteger(step.on) && !target && cells.some(({ n }) => n === step.on)) return nothing(reply.NO_SUCH_LETTER);
  if (typeof step.on !== 'string') return { step };
  const place = asCell(step.on);
  if (place && gridsOn(controls).some(({ grid }) => grid.columns.some((name) => same(name, place[0])))) return toCell({ row: place[1], column: place[0] });
  const words = [...controls.filter(({ silent }) => silent), ...cells].filter(({ name }) => name && same(name, step.on));
  const [only, ...others] = gridsOn(controls);
  const isCounted = only && !others.length && only.grid.columns.every((name) => !name || [...String(name)].every(isAsciiDigit));
  const square = !words.length && isCounted && [...step.on.trim()].some((c) => !isAsciiDigit(c)) && asSquare(step.on);
  if (square) return toCell({ row: square[0], column: square[1] });
  if (!words.length && gridsOn(controls).length && isMaybeCellCode(step.on)) return nothing(reply.maybeCell(step.on));
  const isCalled = (text) => same(text, step.on) || (text.includes('; ') && same(text.split('; ')[0], step.on));
  const some = words.length || step.do !== 'click' ? [] : gridsOn(controls).flatMap((one) =>
    one.grid.rows.flatMap(({ name, cells: all }) =>
      all.filter((cell) => (cell.spot ? same(cell.called, step.on) : cell.column > 0 && cell.text && isCalled(cell.text))).map((cell) => ({ one, cell, where: tables.atCell(name, one.grid.columns[cell.column] || cell.column + 1) })),
    ),
  );
  if (some.length === 1) return into(some[0]);
  if (some.length) return nothing(reply.inManyCells(step.on, some.length, some.slice(0, 5).map(({ where }) => where)));
  return words.length === 1 ? { step: { ...rest, on: words[0].n ?? words[0].silent }, goal: words[0] } : { step };
}

export const { locating } = drawings;
const NOWHERE_NEG = new Set(['no', 'none', 'not', 'nothing']);
export const isNowhere = (answer) => {
  const toks = normalizeTokens(String(answer ?? '').split('\n')[0]);
  return toks.some((t, i) => t === 'there' && (toks[i + 1] === 'is' || toks[i + 1] === 'are') && NOWHERE_NEG.has(toks[i + 2] ?? ''));
};

export function spotIn(answer) {
  const raw = parseBox4InText(String(answer ?? ''));
  if (!raw) return null;
  const [left, top, right, bottom] = raw.map((number) => number / 1000);
  return right >= left && bottom >= top && right <= 1 && bottom <= 1 ? [(left + right) / 2, (top + bottom) / 2] : null;
}
