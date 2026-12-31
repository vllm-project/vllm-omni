// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// What the page tells beside its list in a browser job, one sentence for each kind of fact. Which facts there are is decided by
// job_facts.mjs, job_finds.mjs, job_more.mjs and job_pairs.mjs. A thing comes as its name and its letter, `[name, letter]`.
import { joinProse, nth, quoted } from '../../lib/text.mjs';
export { nth };

const joined = (names) => names.map(quoted).join(' and ');
const listed = (names) => (names.length ? names.map(quoted).join(', ') : 'none');
const pointed = ([name, letter]) => `${quoted(name)} (${letter})`;
const pointedAll = (things) => things.map(pointed).join(', ');
const orNone = (things) => (things.length ? pointedAll(things) : 'none');
const inARow = joinProse;
// Where a thing is that has to be scrolled to.
const away = (out) => (out ? `, ${out === 'above' ? 'further up' : 'further down'}, out of sight` : '');

// ---- how many the job wants, behind another fact
export function asksFor(wanted, there) {
  const rest = there === wanted ? 'that is enough' : there < wanted ? `${wanted - there} more` : `${there - wanted} too many`;
  return ` The job asks for ${wanted}, so ${rest}.`;
}
export const asksForAll = (open) => (open ? ` The job asks for all, so ${open} more.` : ' The job asks for all, so that is enough.');

// ---- boxes to tick
export const NAMED = 'Named in the job, ';
export const onAndOff = (on, off) => `On now, ${on.length}: ${listed(on)}. Off now, ${off.length}: ${listed(off)}.`;
export const namedBoxes = (count, missing, extra) =>
  `${NAMED}${count}. Of these still off, ${missing.length}: ${orNone(missing)}. ` +
  `On, but not named in the job, ${extra.length}: ${orNone(extra)}.`;
export const wordsAndBoxes = (words, on) =>
  `The job lists ${words.length} ${words.length === 1 ? 'word' : 'words'}: ${words.join(', ')}. On now ${on === 1 ? 'is' : 'are'} ${on}.`;
export function wordsAsBoxes(here, others) {
  const stands = others.length > 1 ? "aren't, so a similar word stands for each of them" : "isn't, so a similar word stands for it";
  const boxes = here.map(pointed).join(' and ');
  return `${boxes} ${here.length > 1 ? 'are boxes' : 'is a box'} here${others.length ? `, ${joined(others)} ${stands}` : ''}.`;
}
export const stillOff = (names) => `${joined(names)} ${names.length > 1 ? 'are' : 'is'} still off.`;
export const tooManyOn = (over, rest) =>
  `On ${over > 1 ? 'are' : 'is'} ${over} more than the job lists, so ${over} ${over > 1 ? 'have' : 'has'} to go off again: ` +
  `${rest.map(pointed).join(' or ')}.`;

// What the model has said about similar words, as [word, box], and what of it is still to be done. `last` is the button to end with.
export const similarSaid = (found, missing, extra, last) =>
  [
    `You said: ${found.map(([word, box]) => `${quoted(word)} is similar to ${pointed(box)}`).join(', ')}.`,
    missing.length && `Not selected yet: ${inARow(missing.map(pointed))}.`,
    extra.length &&
      `${inARow(extra.map(pointed))} ${extra.length > 1 ? 'are on, but belong' : 'is on, but belongs'} to none of these words: ` +
        `${extra.length > 1 ? 'they have' : 'it has'} to go off again.`,
    !missing.length && !extra.length && `All of them are on.${last ? ` ${pointed(last)} is not clicked yet.` : ''}`,
  ]
    .filter(Boolean)
    .join(' ');

// ---- the same button beside several entries, such as “Like”. `rest` is what the job wants of them.
export const markedBeside = (name, who, marked, open, rest) =>
  `${quoted(name)}${who ? ` at ${who}` : ''} is there ${marked.length + open.length === 1 ? 'once' : `${marked.length + open.length} times`} on the whole page. ` +
  `Marked, ${marked.length}: ${listed(marked)}. Not marked, ${open.length}: ${orNone(open)}.${rest}`;

// ---- numbers between “-” and “+”
const amountOf = ({ name, amount }) => `${amount} of ${quoted(name)}`;
export const numbersNow = (some, hasOthers, total, wrong, rest) =>
  `Numbers now: ${some.map(amountOf).join(', ') || 'all 0'}${some.length && hasOthers ? ', all others 0' : ''}. Together ${total}${wrong}.${rest}`;
// Where its “+” is stands there only as long as nothing is ordered. Otherwise the model presses it once more.
export const namedNumbers = (named, extra) =>
  `${NAMED}${named.length}: ${named.map(({ name, amount, plus }) => `${quoted(name)}, ${amount} now${amount ? '' : `, its "+" is ${plus}`}`).join('; ')}. ` +
  `No other name on this page stands in the job${extra.length ? `, but ordered: ${extra.map(amountOf).join(', ')}` : ''}.`;
export const pictureAt = (picture, dishes, isEverywhere) =>
  `The picture ${quoted(picture)} stands at ${dishes.length === 1 ? 'one name' : `${dishes.length} names`}: ` +
  `${dishes.map(([dish, plus]) => `${quoted(dish)}, its "+" is ${plus}`).join('; ')}.${isEverywhere ? '' : " The others don't have it."}`;
// Goes behind the sum of numbersNow.
export function orderedWithout(picture, wrong, counts, again) {
  const back = again.map(([name, minus]) => `${quoted(name)} has to go again with its "-" (${minus})`);
  return (
    `, but ${joined(wrong)} ${wrong.length > 1 ? "don't" : "doesn't"} have the picture ${quoted(picture)}, ` +
    `so ${counts} ${counts === 1 ? 'counts' : 'count'}${back.length ? ` and ${back.join(', ')}` : ''}`
  );
}

// ---- dates
// `called` is the name of the month.
const inWords = ({ text, called, day, year }) => `${text} (${called} ${day}, ${year})`;
const datesInJob = (wanted) => wanted.map(inWords).join(' and ');
export const dateIn = ({ kind, name }, date, wanted, isSame) => {
  const cleanName = name?.endsWith(':') ? name.slice(0, -1) : name;
  return (
    `The ${kind}${cleanName ? ` ${quoted(cleanName)}` : ''} says ${inWords(date)}. The job says ${datesInJob(wanted)}. ` +
    `${isSame ? 'That is the same.' : 'That is not the same.'}`
  );
};
export const monthShown = (month, year, wanted, isOpen) =>
  `The calendar shows ${month} ${year}. The date in the job is ${datesInJob(wanted)}. ${isOpen ? 'That month is open.' : 'That is another month.'}`;

// ---- links counted on over the pages of results. `pages` holds [number, names], `wanted` the place of the link, its page and its place there.
export function countedOn(here, each, pages, wanted, way) {
  const counted = pages.map(([page, links]) => {
    const names = links.map((link, index) => `${nth((page - 1) * each + index + 1)} ${quoted(link)}`);
    return `page ${page}${here === page ? ' (this one)' : ''}: ${names.join(', ')}`;
  });
  const so = wanted
    ? ` So the ${nth(wanted.number)} is ${wanted.page === here ? 'on this page' : `on page ${wanted.page}`}, the ${nth(wanted.place)} link there.${way}`
    : '';
  return `Page ${here} is open. Links counted on over the pages, ${each} on each: ${counted.join('; ')}.${so}`;
}
export const opensPage = (letter, page) => ` ${letter} opens page ${page}.`;

// ---- a name in two spellings
const another = (others) => `Written another way: ${others.map(([name, letter]) => `${letter} (${quoted(name)})`).join(', ')}.`;
export const writtenExactly = (words, letters, others) =>
  `Written exactly ${quoted(words)} as in the job: ${letters.join(', ')}. ${another(others)}`;
export const nothingExactly = (words, others) =>
  `Nothing that can be seen now is written exactly ${quoted(words)} as in the job. ${another(others)}`;
const SIGNS = { '.': 'period', ',': 'comma', ';': 'semicolon', ':': 'colon', '!': 'exclamation mark', '?': 'question mark' };
// How the spelling of the job and another one differ, in words: by a mark at the end, or by capital letters.
function difference(words, other) {
  const [sign, its] = [SIGNS[words.at(-1)], SIGNS[other.at(-1)]];
  if (sign && words.slice(0, -1) === other) return [`with a ${sign} at the end`, `without the ${sign}`];
  if (its && other.slice(0, -1) === words) return [`without a ${its} at the end`, `with a ${its}`];
  return words.toLowerCase() === other.toLowerCase() ? ['in just these capital and small letters', 'in others'] : null;
}
export const inTheseLetters = (words, letters, others) =>
  others
    .map(([name, letter]) => {
      const [so, otherwise] = difference(words, name) ?? [];
      const same = letters.join(', ');
      return so
        ? `The job says ${quoted(words)} ${so}, that is ${same}. ${letter} is ${quoted(name)} ${otherwise}, another one.`
        : `${same} is written exactly like the job, ${quoted(words)}. ${letter} is not, it says ${quoted(name)}.`;
    })
    .join(' ');

// ---- numbers with a button for “odd” and one for “even”. `on` is the name of the marked one, `right` the button to mark.
export const oddAndEven = (rows) =>
  `The numbers in order: ${rows
    .map(({ number, is, on, isRight, right }) => {
      const state = !on ? 'not marked yet' : `marked ${quoted(on)}, ${isRight ? 'right' : 'wrong'}`;
      return `${number} is ${is}, ${state}${!isRight && right ? `, ${quoted(right[0])} is ${right[1]}` : ''}`;
    })
    .join('; ')}.`;

// ---- drawn things
export function drawnAs({ colour, kind, name }) {
  const rawShape = kind.replace('drawn ', '').replace('shape with 3 corners', 'triangle');
  const shape = rawShape === 'rect' ? 'rectangle' : rawShape;
  const isRectOrCircle = kind.includes('drawn rect') || kind.includes('drawn circle');
  return `${colour ?? ''} ${shape}${name && !isRectOrCircle ? ` ${quoted(name)}` : ''}`.trim();
}
const drawnAll = (some) => some.map(drawnAs).join(', ');
const drawnCounted = (some) => `${some.length}: ${drawnAll(some)}`;
export const drawnBySize = (all, large, small) =>
  `Drawn things, ${all.length}. Large, ${drawnCounted(large)}. Small, ${drawnCounted(small)}. Buttons are not drawn things.`;
export const drawnAlike = (all) => `Drawn things, ${all.length}, all of about one size: ${drawnAll(all)}. Buttons are not drawn things.`;
// `kinds` holds [what, things].
export const drawnByKind = (kinds) =>
  `By kind: ${kinds
    .map(([kind, some]) => `${some.length} ${kind}${some.length === 1 ? '' : 's'}${kind === 'shape' && some.length ? ` (${drawnAll(some)})` : ''}`)
    .join(', ')}.`;
export const drawnInColour = (wishes, colours) =>
  `${wishes.map(([wish, some]) => (some.length ? `Drawn in ${wish}, ${drawnCounted(some)}.` : `Nothing is drawn in ${wish}.`)).join(' ')} ` +
  `The colours are: ${colours.join(', ')}.`;
export const numberButtons = (buttons) =>
  `The answer is a number, and a button says it: ${buttons.map(([name, letter]) => `${quoted(name)} is ${letter}`).join(', ')}.`;
export const countedDrawn = (all, fits, words, button) =>
  `Of the ${all} drawn things, ${fits.length} ${fits.length === 1 ? 'is' : 'are'} what the job counts, ${quoted(words)}` +
  `${fits.length ? `: ${drawnAll(fits)}` : ''}.${button ? ` The button that says ${quoted(fits.length)} is ${button}.` : ''}`;

// ---- where the names of the job stand. A place is a thing itself, or an entry with the buttons beside it. `out`: see `away`.
const placed = ({ name, letter, out }) => `${quoted(name)} (${letter}${away(out)})`;
export const nameStands = (words, things, entries) =>
  `${quoted(words)}: ${
    things.length
      ? things.map(placed).join(', ')
      : entries.map(([entry, buttons]) => `${quoted(entry)}, with ${buttons.map(placed).join(' and ')}`).join('; ')
  }`;
export const namesStand = (found) => `Names of the job on this page: ${found.join('. ')}.`;
export const twoPeopleHere = (first, second) => `${quoted(first)} and ${quoted(second)} are two people here, not one.`;

// ---- what the page finds for the job itself
export const offered = (offers, field) => `The page offers ${pointedAll(offers)} for ${quoted(field)}. Nobody has clicked it yet.`;
export const offeredBefore = (names, field, typed, letter) =>
  `The page offered ${names.map(quoted).join(', ')} for ${quoted(field)} when ${quoted(typed)} was typed (${letter}). ` +
  'Nobody clicked it, and it is gone now. Typing there again brings it back.';
// `rows` holds the price or duration of each button, `won` the best of them.
export const extremeOf = (most, isTime, rows, won) =>
  `${isTime ? 'Durations' : 'Prices'} on the page, each with its button: ${rows.map(({ text, letter }) => `${text}, ${letter}`).join('; ')}. ` +
  `The ${most} is ${won[0].text}, ${won.map(({ letter, name, out }) => `${letter} (${quoted(name)}${away(out)})`).join(' and ')}.`;
export const wordNumber = (number, word) => `Word ${number} of the text is ${quoted(word)}.`;
export const notOpenedYet = (wanted, places) =>
  `Nothing to click here is called ${wanted.map(quoted).join(' or ')}. It can only be in what hasn't been opened yet: ${pointedAll(places)}.`;
export const isThereTimes = (name, times, field) =>
  `${quoted(name)} is there ${times} times on the page.${
    field ? ` The ${field.kind} (${field.letter}) says ${field.value}, ${Number(field.value) === times ? 'the same number' : 'not the same number'}.` : ''
  }`;
export const asksUnasked = (question, yes, no) =>
  `The page asks ${quoted(question)}. The job doesn't ask for that. ${pointed(yes)} would do it, ${pointed(no)} stays on this page.`;

// ---- mails
export const isClosedEntry = (wish, entry) =>
  `Nothing on this page is called "${wish}" yet. ${pointed(entry)} is a closed entry, and what can be done with it usually shows after it is opened.`;
export const soundsLike = (field, heard, there) =>
  `The field ${quoted(field)} says ${quoted(heard)}, and an earlier page writes ${joined(there)}, which sounds the same.`;
export const isStillEmpty = (field) => `The field ${quoted(field)} is still empty.`;
export const goesBack = (field, whom) =>
  `The job says that the mail is from ${quoted(whom)}, and now ${quoted(whom)} stands in the field ${quoted(field)}.`;
export const isAnotherMail = (opened, authors) => `The mail that was opened is ${quoted(opened)}, and the job means the one from ${authors.map(quoted).join(' or ')}.`;
