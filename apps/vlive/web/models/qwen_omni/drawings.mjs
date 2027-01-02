// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// What the model is asked about a drawing on a page, such as a town map on a canvas, and what the page tells about it afterwards. What
// an answer means and what is said is decided by job_map.mjs and job_drawing.mjs.
import { normalizeTokens, nth, quoted } from '../../lib/text.mjs';
import { inColumn, inRow, saying } from './tables.mjs';

// How a step into a drawing is written down, only where there is one.
export const SPOT_RULE =
  '{"do": "click", "on": "C", "what": "the red hat on the left"}   clicks something inside of drawing C that has no letter of its own. Say what it is, the page finds the place';

export const SPOT_EXAMPLE = `The job: Click the hat of the taller snowman.

Steps so far:
none

What can be seen now:
A. drawing "Winter", at 320,240

Nothing here can be scrolled.

The right answer:
In the drawing the snowman on the left is taller than the one on the right, so I click the hat of the left one.
{"do": "click", "on": "A", "what": "the hat of the snowman on the left"}`;

function trimTrailingDotsAndSpace(raw) {
  const s = String(raw ?? '');
  let end = s.length;
  while (end > 0 && (s[end - 1] === '.' || s[end - 1].trim() === '')) end -= 1;
  return s.slice(0, end);
}

// The model's own way of pointing. Asked like this it also says when the thing isn't there, but explains the square of a board in
// words. Asked `inNumbers` it always gives a place, also for what isn't there, so that comes second.
export const locating = (what, inNumbers) => `Locate the object: ${trimTrailingDotsAndSpace(what)}.${inNumbers ? ' Answer with its bbox_2d as JSON.' : ''}`;
// Where the person is, asked as for any other object.
export const HERE = 'the building where I am now';

// The first one is how the model's makers ask for all words in a picture. The second one finds only things with a name, so it leaves
// out streets and explanations. Each of them slips now and then, but hardly ever both at the same place.
export const WRITTEN = "Spotting all the text in the image with line-level, and output in JSON format as [{'bbox_2d': [x1, y1, x2, y2], 'text_content': 'text'}, ...].";
export const NAMED = 'Locate every object with a name written on it. Report its bbox_2d and its name as the label in JSON format.';

// Things without a name, such as the cars of a car park. The model finds each of them if it is asked for one kind alone, but not if it
// is asked for the one that the job means. So it is asked first which kind there is.
export const KIND = 'Which kind of thing is there many times in this picture? Answer with one English word in the plural.';
const VOWELS = new Set(['a', 'e', 'i', 'o', 'u']);
function oneOf(rawKind) {
  const kind = String(rawKind ?? '');
  const low = kind.toLowerCase();
  if (['ches', 'shes', 'xes', 'sses', 'zes'].some((suf) => low.endsWith(suf))) return kind.slice(0, -2);
  if (low.length >= 4 && low.endsWith('ies') && !VOWELS.has(low.at(-4))) return `${kind.slice(0, -3)}y`;
  if (low.length >= 2 && low.endsWith('s') && low.at(-2) !== 's') return kind.slice(0, -1);
  return kind;
}
export const everyOne = (kind) => `Locate every ${oneOf(kind)}. Report its bbox_2d and a short description with its colour as the label in JSON format.`;

// What the job says about the look of such a thing apart from its colour, as a question that is then asked about each of them, cut out by itself:
// in the whole picture the model sees a rack on every roof.
const LOOK_EXAMPLES = `A job is about one of many things in a picture. Its colour and its place are known already. What else does the job say about how it looks, so that each of them has to be looked at closely? Ask it as a question about one of them that can be answered with yes or no.

Three examples.

The job: Mark the red kite to the left of the big one in the second row. The things: kites
{"ask": null}

The job: Take the chair without a cushion in the second row. The things: chairs
{"ask": "Does this chair have a cushion?"}

The job: Click the blue sofa across from the armchair. The things: seats
{"ask": "Is this seat an armchair?"}

Now this job.

`;
export const whichLook = (job, kind) => `${LOOK_EXAMPLES}The job: ${job} The things: ${kind}`;
// “Does this car have a roof rack?” misses every fourth one that “Is there a roof rack on this car?” finds.
const LOCATIVE_TOKENS = new Set(['on', 'in', 'at', 'its', 'their']);
function plainly(ask) {
  const s = String(ask ?? '');
  const low = s.toLowerCase();
  if (!low.startsWith('does th') || !s.endsWith('?') || s.indexOf('?') !== s.length - 1) return s;
  const body = s.slice(5, -1);
  const haveIdx = body.toLowerCase().indexOf(' have ');
  if (haveIdx <= 2) return s;
  const thing = body.slice(0, haveIdx);
  if (!thing.includes(' ')) return s;
  const part = body.slice(haveIdx + 6);
  const partLow = part.toLowerCase();
  if (!partLow.startsWith('a ') && !partLow.startsWith('an ')) return s;
  if (normalizeTokens(part).some((tok) => LOCATIVE_TOKENS.has(tok))) return s;
  return `Is there ${part} on ${thing}?`;
}
export const askedOfOne = (ask) => `${plainly(ask)} Answer yes or no.`;
// The things of a drawing as a board.
export const manyIn = (count, kind, drawing) => `the ${count} ${kind} in drawing ${drawing}`;
export const nthFrom = (index, side) => `${nth(index)} from the ${side}`;
const said = (is) => (is ? 'yes' : 'no');
export const answered = (text, is) => `${text} (${said(is)})`;
export const changedSince = (name) => `${name}; looks different since then`;
export const goesOn = (sides) => `The drawing goes on ${sides.join(' and ')}, out of sight`;
export const inBrackets = (kind, ask) => `In brackets stands the answer for each of the ${kind}: ${quoted(ask)}`;
export const onlyOne = (row, is, column, text) => `In ${inRow(row)} just one has ${quoted(said(is))}: ${saying(inColumn(column), text)}`;
export const laneBetween = (above, below, text) => `Row ${quoted(above)} and row ${quoted(below)} lie across from each other, with ${quoted(text)} between them`;
export const clickedByRow = (kind) => `Each of the ${kind} is clicked by its row and column`;

// What lies beside what.
const listed = (names) => names.map(quoted).join(', ');
const BESIDE = { above: 'above it', below: 'below it', left: 'left of it', right: 'right of it' };
const alongOf = (isAcross) => (isAcross ? 'from left to right' : 'from top to bottom');
export const inDrawing = (drawing, fact) => `In drawing ${drawing}: ${fact}`;
export const personAt = (name) => `The person is at ${quoted(name)}`;
export const besideIt = (side, name, road) => `${BESIDE[side]}${road ? ` across ${quoted(road)}` : ''} ${quoted(name)}`;
export const furtherOn = (step, side, name) => `${step} ${side === 'left' || side === 'right' ? `to the ${side}` : side} ${quoted(name)}`;
export const around = (name, told) => `${quoted(name)}: ${told.join(', ')}`;
export const onLine = (line, isAcross, names) => `On ${quoted(line)}, ${alongOf(isAcross)}: ${listed(names)}`;
export const alongLine = (line, isAcross, sides) =>
  `${quoted(line)} goes ${alongOf(isAcross)}. ${sides.map(([side, names]) => `Next to it ${isAcross ? side : `on the ${side}`}, ${alongOf(isAcross)}: ${listed(names)}`).join('. ')}`;
export const atCorner = (left, right) => (right ? `${quoted(left)} on the left and ${quoted(right)} on the right` : quoted(left));
export const crossing = (across, upright, corners) => `Where ${quoted(across)} and ${quoted(upright)} cross: ${corners.map(([side, there]) => `${side} ${there}`).join(', ')}`;
