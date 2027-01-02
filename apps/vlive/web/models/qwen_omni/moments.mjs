// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// What the model is told at every step of a browser job, after the recording and the picture: the job, the steps so far, the list of the
// page, how far it goes on and what the page has checked. What belongs in there is decided by job_moment.mjs.
import { quoted } from '../../lib/text.mjs';
export { dragZoomRule, liveWatchRule } from './rules.mjs';

const joined = (names, word) => names.map(quoted).join(` ${word} `);
const them = ({ length }) => (length > 1 ? 'them' : 'it');
const they = ({ length }) => (length > 1 ? 'they' : 'it');
const are = ({ length }) => (length > 1 ? 'are' : 'is');

// The job line when the job was spoken.
export const HEARD = 'what the person says in the recording';
export const inEnglish = (asSaid, written) => (asSaid === written ? written : `${asSaid} In English: ${written}`);
const cleanQuote = (words) => String(words ?? '').replaceAll('"', "'");
const cleanOneLine = (words) => String(words ?? '').replaceAll('\r', ' ').replaceAll('\n', ' ').replaceAll('\u2028', ' ').replaceAll('\u2029', ' ');
export const HEARD_AND_WRITTEN = (written) => `${HEARD}. Written down from it, where a name may be spelled differently: ${written}`;
export const HEARD_SHORT = (asSaid, written = asSaid) =>
  asSaid === written
    ? `what the person asks for in the recording: "${cleanQuote(asSaid)}" (a name may be spelled differently)`
    : `what the person asks for in the recording: "${cleanQuote(asSaid)}" (in English: "${cleanQuote(written)}"; a name may be spelled differently)`;
export function unpackHeardWritten(jobLine, written) {
  const prefix = HEARD_AND_WRITTEN('');
  if (!written || !String(jobLine ?? '').startsWith(prefix)) return '';
  const said = jobLine.slice(prefix.length);
  const suffix = ` In English: ${written}`;
  return said === written ? written : said.endsWith(suffix) ? said.slice(0, -suffix.length) : said;
}
export const HEARD_AND_CHANGED = (written) =>
  `${HEARD}, first the job and then what they changed. The job as it is now, where a name may be spelled differently: ${written}`;
// What stands for a job that the model could not write down.
export const UNWRITTEN = 'Do something on this web page.';

// ---- how far the page goes on, and what isn't in sight
export const THE_PAGE = 'The page';
export const scrollArea = (letter, x, y) => `Scroll area ${letter} (at ${x},${y})`;
export const namedArea = (name, letter) => `The ${cleanOneLine(name)}${letter ? `, ${letter},` : ''}`;
export const goesOnBelow = (area, down, isAbove) => `${area} goes on below, ${down} more to the end${isAbove ? ', and above' : ''}.`;
export const endsHere = (area, isAbove) => `${area} ${isAbove ? 'ends here, it only goes on above' : 'is all in sight'}.`;
export { ACTION_FIRST_PROMPTS, hasMultiTabCue, MULTI_TAB_RULE } from './rules.mjs';
export const NO_SCROLL = 'Nothing here can be scrolled.';
export const FREE_PLACE = 'This is a drawing. A click on a free place of it is also a step, with the place in the same numbers as "at" above: {"do": "click", "at": [x, y]}';
const signOf = (hasLetters) => (hasLetters ? 'letter' : 'number');
export const outOfSight = (names, hasLetters) =>
  `None of the ${signOf(hasLetters)}s above is ${joined(names, 'or')}: ${they(names)} ${are(names)} out of sight. ` +
  `Do first what the job asks before ${them(names)}. Then scroll to ${them(names)}.`;
export const notThereYet = (names, isScrolled) =>
  `${joined(names, 'and')} ${are(names)} not on the page yet${isScrolled ? ', not further down either' : ''}: something has to be opened first.`;
export const notInSight = (names, hasLetters) =>
  `${joined(names, 'and')} from the job ${are(names)} not in sight now, so no ${signOf(hasLetters)} stands for ${them(names)}.`;

// ---- one thing of the list. What is empty isn't told.
const SIDES = { above: 'above it', below: 'below it', left: 'left of it', right: 'right of it' };
const besideIt = (beside) =>
  Object.entries(SIDES)
    .filter(([side]) => beside[side])
    .map(([side, where]) => `${where} ${quoted(beside[side])}`)
    .join(', ');
export const fromTo = (from, to) => `from ${from} to ${to}`;
export const sized = (w, h) => `size ${w}x${h}`;
export const listLine = ({ letter, thing, sign, beside, under, seat, now, opens, colour, at, size }) =>
  [
    `${letter ? `${letter}.` : '-'} ${thing}`,
    sign && `with the sign ${quoted(sign)}`,
    beside && besideIt(beside),
    under && `under ${quoted(under)}`,
    seat && `in row ${seat.row} from the top, column ${seat.column}${seat.isPlain ? ' from the left' : ''}`,
    now && `now: ${cleanOneLine(now)}`,
    opens && 'it opens more',
    colour && `colour ${colour}`,
    at && `at ${at}`,
    size,
  ]
    .filter(Boolean)
    .join(', ');

const capitalizeFirst = (s) => (s ? s[0].toUpperCase() + s.slice(1) : '');
const replaceWhich = (fact, to) =>
  fact.includes('the rows are') ? fact.replace('the rows are', to) : fact.replace('the columns are', to);

// ---- cards of one make, “entries” for the model
export const cardsHead = (count, layout) => `- ${count} entries ${layout}:\n`;
export const cardLine = (at, title, things) => `  ${at}${title ? `, ${quoted(title)}` : ''}: ${things.join(' | ') || 'nothing else'}`;
export const namedCard = (where, title, around) => `Named in the job: ${where}, ${quoted(title)}. ${capitalizeFirst(around)}`;
// Counted as in tables.mjs, but cards have no rows and columns with names, or only one of them is counted.
export const countedCards = (fact) => replaceWhich(fact, 'they are');
export const countedInLine = (fact, line, nr) => replaceWhich(fact, `${line} ${nr} is`);

// ---- what was done, and what the page has checked
const because = (why) => (why ? `${why}. So: ` : '');
export const stepsSoFar = (steps, isCut) =>
  `Steps so far${isCut ? ` (the last ${steps.length})` : ''}:\n` +
  (steps.map(({ why, times, said, result }) => `- ${because(cleanOneLine(why))}${times > 1 ? `${times} times: ` : ''}${cleanOneLine(said)} (${cleanOneLine(result)})`).join('\n') || 'none');
const listed = (tiles) => tiles.map(([letter, colour]) => `${letter} ${colour}`).join(', ') || 'none';
export const markedNow = (on, off) => `Marked now, ${on.length}: ${listed(on)}. Not marked, ${off.length}: ${listed(off)}.`;
export const soundsAlike = (name, there, isEarlier) =>
  `${quoted(name)} is heard in the recording, but is not written on the page. ${joined(there, 'and')} ${isEarlier ? 'on an earlier page ' : ''}${there.length > 1 ? 'sound' : 'sounds'} alike.`;

// The whole question. Asked for “the next step”, the model answers with one.
export const nextStep = ({ job, steps, here, told, below, above, around, facts, isWritten, note, larger, hasLetters }) =>
  [
    `The job: ${job}`,
    steps,
    `What can be seen now:\n${here || '(nothing)'}${told.map((fact) => `\n- ${fact}`).join('')}`,
    below && `Further down on the page, out of sight now:\n${below}`,
    above && `Further up on the page, out of sight now:\n${above}`,
    around,
    facts.length && `Checked by the page${isWritten ? ' against the job' : ''}:\n${facts.map((fact) => `- ${fact}`).join('\n')}`,
    note,
    larger && `The second picture shows only drawing ${larger}, larger.`,
    `The ${larger ? 'first ' : ''}picture shows the page now. The small red ${hasLetters ? 'letters' : 'numbers'} are ours, as in the list.`,
    'What is the next step?',
  ]
    .filter(Boolean)
    .join('\n\n');

// With the switch `begin` the facts of the page are the first words of the model's own answer instead of a note under the list.
export function begun(facts, past) {
  const last = past.at(-1);
  const res = String(last?.result ?? '');
  const isNoop =
    last &&
    (last.outcome?.code === 'NO_CHANGE' ||
      last.outcome?.code === 'REFUSED' ||
      res.startsWith('nothing changed') ||
      res.startsWith('refused'));
  const stuck = isNoop ? [`My last step, ${last.said}, changed nothing.`] : [];
  const words = [...stuck, ...facts];
  return words.length ? `${words.join(' ')} So` : '';
}

// Round 4 live-translator assistant prefix: states the job (with inner quotes sanitized) and paraphrases the page message before acting.
export const saysFirstPrefix = (jobLine) => `The job is "${String(jobLine ?? '').replaceAll('"', "'")}", and the page says that `;
