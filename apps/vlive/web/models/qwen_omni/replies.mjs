// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// What the model reads as the result of a step that the page did not simply carry out, and what the page says at “done” or before
// a last press. When that is so is decided by job_replies.mjs, job_careful.mjs, job_meant.mjs, job_check.mjs and job_map.mjs. A `step` or a thing comes
// as the list calls it, such as `button "Send"`, a `letter` is the one of the list. The code finds these results again by how they
// begin (“nothing”, “refused”, “not pressed”, “not told”, “not done yet”), so a new wording keeps its beginning.
import { quoted } from '../../lib/text.mjs';
const IF_NOTHING_LEFT = 'If nothing else is left to do, say that the job is done';
const AGAIN = 'If this one is meant all the same, take the same step again';
const forWhom = (of) => (of ? ` for ${quoted(of)}` : '');

export const UNREADABLE = 'the answer could not be read';

// After a fault of whatever has the tab.
export const NOT_KNOWN = 'it is not known whether this was done, look at the page';

// ---- things on the page that weren't used yet, behind another reply
export const notUsed = (things, more) =>
  ` Not used yet on this page: ${things.map(({ letter, kind, name, of }) => `${letter} (${kind}${name ? ` ${quoted(name)}` : ''}${forWhom(of)})`).join(', ')}` +
  `${more ? ` and ${more} more` : ''}`;

// ---- a step to a name in place of a letter, if it isn't on the list just once
export const neededLetter = (name, times) => `nothing was done: ${times} things are called ${quoted(name)}, so the letter is needed`;
export const nothingCalled = (name, isClosed) =>
  `nothing was done: nothing on the list is called ${quoted(name)}${isClosed ? '. It can be inside something that is still closed' : ''}`;

// ---- a step that is held
export const leadsAway = (link) => `not pressed yet: ${link} leads to another website, and the job ends there. Look on this page first`;
export const deletesUnasked = (name, of) => `not pressed: ${quoted(name || of)}${name ? forWhom(of) : ''} deletes, and the job says nothing about deleting`;
export const commitUnasked = (name, of) =>
  `not pressed: ${quoted(name || of)}${name ? forWhom(of) : ''} sends, pays, books or submits, and the job did not ask for that. ${IF_NOTHING_LEFT}`;
export const declinedBefore = (name, of) =>
  `not pressed: the person already said no to ${quoted(name || of)}${name ? forWhom(of) : ''} earlier. ${IF_NOTHING_LEFT}`;
export const checkedFirst = (reasons) => `not pressed yet, the page checked first: ${reasons.join(' ')}`;

// ---- “done”, or an answer for the person
export const isAllDone = (unused) => `the page asks first: is everything done that the job asks for?${unused}`;
export const NOT_TOLD = 'the job asks to be told something, and nothing was told yet';
export const isRestDone = (unused) =>
  `not told yet, the page asks first: nothing was clicked, typed or chosen so far, is everything else done that the job asks for?${unused}`;
export const NOT_THERE = 'not told yet, these words do not stand on the page like this';
export const CUT_OFF = 'not told yet, this text is cut off here, and the whole text can only be seen after its entry is opened';
export const nobodyBy = (names) =>
  `not told yet, the page checked first: the job names ${names.map(quoted).join(' and ')}, and no page so far has shown that name`;
export const NOTHING_DONE =
  'nothing was clicked, typed or chosen on this page yet, so the job is not done: what the job asks for has to be done or chosen on the page';

// ---- a step that did nothing the last times
export const WHY_REFUSED = {
  seenAll: 'has been to the end already, and all of the page was on the list',
  round: 'and the one after it only go round in a circle',
  switched: 'only switches it on and off again',
  twice: 'did nothing twice',
};
export const refused = (why, reason, unused) => `refused, this step ${why}${reason}${unused && `.${unused}`}`;
export const isMarkedAlready = (kind, name, isOpenPage) => `: ${kind} ${quoted(name)} is marked already${isOpenPage ? ', that page is open now' : ''}`;
export const withOffers = (texts) => {
  const joined = texts.join(' ');
  return `. ${joined.endsWith('.') ? joined.slice(0, -1) : joined}`;
};

// ---- on another page
export const isElsewhere = (letter, link) => `What the job asks for is done on another page: ${letter}. ${link} opens it.`;
export const openTargetHint = (letter, link) =>
  `${letter}. ${link} matches the job and has not been opened yet. Open it first if the full details or controls are on that page.`;
export const openFirstToRead = (letter, link) =>
  `not done yet: ${letter}. ${link} matches the job and has not been opened yet. Open it first to read the full text there`;
export const goThereFirst = (letter, link) =>
  `not done yet: what the job asks for is done on another page, ${letter}. ${link} opens it, so click that first. ` +
  'If it can be done here all the same, take the same step again';
export const stoodOn = (name, letter, way) => `: ${quoted(name)} is on the page that ${letter}. ${way} opens`;
const noFurther = (isDone) => (isDone ? 'not done yet' : 'nothing more comes by scrolling');
export const wasBefore = (isDone, before) => `${noFurther(isDone)}${before}`;
export const canBeElsewhere = (isDone, ways) =>
  `${noFurther(isDone)}: what is not on this page can be on another one. Not opened yet: ${ways.map(([way, letter]) => `${letter}. ${way}`).join(', ')}`;

// ---- what is still open at “done”
const MOST_LETTERS = 500;
export const isMissing = (words) =>
  `not done yet${words ? `: ${words.length > MOST_LETTERS ? `${words.slice(0, MOST_LETTERS)}…` : words}` : ''} If everything is done all the same, say so again`;
export const isStillOpen = (parts) =>
  `not done yet, ${parts.length > 1 ? 'these parts of the job are' : 'this part of the job is'} still open: ${parts.join('; ')}`;
export const notSaved = (letter, button, since) => `not done yet: ${letter}. ${button} was ${since}`;
export const pickSuggestion = (field, suggestions) =>
  `not done yet: you typed into ${quoted(field)}, and suggestions are open (${suggestions}). Pick one before finishing`;
export const applyChanges = (letter, button) =>
  `not done yet: changes were made on the page, and ${letter}. ${button} has not been pressed yet to apply them`;
export const missingFieldValue = (value, letter, field) =>
  `not done yet: the job asks for ${quoted(value)}, and ${letter}. ${field} does not show it yet`;
export const notTriedAgain = (step, answer) => `not done yet: ${step} was answered with ${quoted(answer)}, and it was not tried again since`;
export const otherChosen = (wanted, dropdown, chosen) => `not done yet: the job says ${quoted(wanted)}, but ${dropdown} is on ${quoted(chosen)}`;

// ---- a click that would take something back or change nothing
const takenBack = (state, isRadio) =>
  `not clicked again: ${state}, and a second click would ${isRadio ? 'change nothing' : 'take that back'}. ${IF_NOTHING_LEFT}`;
export const DRAWING_TAKEN_BACK = takenBack('the drawing changed there with the last click');
export const saysItAlready = (says) => takenBack(`it says ${quoted(says)} already, as the job has it`);
export const isAlready = (state, isRadio) => takenBack(`it is ${state} already`, isRadio);
export const saysAlready = (says) => `not clicked: it says ${quoted(says)} already, as your sentence wants it, and a click would change that`;
export const hasAllThere = (button) =>
  `not clicked: your sentence says that nothing is missing. If so, say that the job is done. If ${button} is a part of the job, take the same step again`;
export const takesAway = (name, owner) =>
  `not clicked: ${quoted(name)} takes back what is set already for ${quoted(owner)}. If the job wants it set, nothing is left to do there. ` +
  'If it is to be taken back, take the same step again';
export const ANSWERED_WITH = 'not clicked again: the page has answered this with ';
export const demanded = (answer) => `${ANSWERED_WITH}${quoted(answer)}, and nothing was done about that since. Do that first`;
export const cameInstead = (name, before, isTurned) =>
  `not clicked: ${quoted(name)} came in place of ${quoted(before)} with your click, so it would take that back. If ` +
  `${isTurned ? 'nothing else is left to do, say that the job is done' : 'that is what the job wants, take the same step again'}`;
export const workedAlready = (sign) => `not clicked again: that has worked, the page shows ${quoted(sign)} since. ${IF_NOTHING_LEFT}`;

// ---- a step to another thing than the job or the sentence of the model names. `target` is told as `"Order" there` or `this button there`.
export const isForAnother = (name, kind, owner) => `${name ? quoted(name) : `this ${kind}`} there is for ${quoted(owner)}`;
export const isAnother = (name) => `this is ${quoted(name)}`;
export const jobSays = (words) => `and the job says ${quoted(words)}`;
export const NOBODY_NAMES = 'which neither the job nor your sentence names';
export const notMeant = (own, why, fits) =>
  `not done yet: ${own}, ${why}. ` +
  `${fits.length ? `${fits.map(([name, letter]) => `${quoted(name)} is ${letter}`).join(', ')}. ` : 'If it is not on this list, it can be on another page. '}${AGAIN}`;
const youSaid = (name, of) => `not clicked: your sentence says ${quoted(name)}${forWhom(of)}`;
export const saidAnother = (name, of, fit, letter, target, owner) =>
  `${youSaid(name, of)}. That is ${fit}, and ${letter} is ${quoted(target)} for ${quoted(owner)}. ${AGAIN}`;
export const saidOldName = (name, of, target) => `${youSaid(name, of)}, but the button there is called ${quoted(target)} now. ${AGAIN}`;
export const isCopied = (before, step) =>
  `not clicked: your sentence tells what was done already, ${before}, and your step would ${step}. ${IF_NOTHING_LEFT}. ${AGAIN}`;

// ---- before the last press (job_check.mjs)
export const NOTHING_YET = 'Nothing was clicked, typed or chosen on this page yet.';
export const COLOURS_UNKNOWN = 'The colours could not be told.';
export const notMarkedYet = (letters, colour) => `${letters.join(', ')} ${letters.length > 1 ? 'are' : 'is'} ${colour} and not marked.`;
export const markedWrongly = (letters, colour) => `${letters.join(', ')} ${letters.length > 1 ? 'are' : 'is'} marked and not ${colour}.`;
export const notCounted = (things) => `The ${things} could not be counted.`;
export const otherNumber = (number, there, thing, things, isSure) =>
  `The field says ${number}, and there ${there === 1 ? 'is' : 'are'} ${there} ${there === 1 ? thing : things} on the page${isSure ? `, so ${there} belongs into it` : ''}.`;
export const almostWritten = (field, letter, text, word) =>
  `The text field${field ? ` ${quoted(field)}` : ''} (${letter}) says ${quoted(text)}, the job says ${quoted(word)}. That is not the same.`;

// ---- a step to a cell or into a drawing that leads nowhere
const nothingDone = (why) => `nothing was done: ${why}`;
const NEEDS_ROW = 'A cell has no letter, it needs its row and column: {"do": "click", "row": "3", "column": "2"}';
const listedNames = (names, most = 12) => names.slice(0, most).map(quoted).join(', ') + (names.length > most ? ` and ${names.length - most} more` : '');
export const NO_TABLE = nothingDone('there is no table here');
export const inManyTables = (count) => nothingDone(`more than one table has this cell. Say which: "table": 1 to ${count}`);
export const manyRows = (row) => nothingDone(`more than one row is called ${quoted(row)}`);
export const noRow = (row, rows) => nothingDone(`no row is called ${quoted(row)}. The rows are ${listedNames(rows)}`);
export const noColumn = (columns) => nothingDone(`there is no such column. The columns are ${listedNames(columns)}`);
export const nothingAt = (cell) => nothingDone(`nothing stands at ${cell}`);
export const isPainted = (cell) => nothingDone(`${cell} is painted, so nothing can be typed there`);
export const isTooFar = (cell) => nothingDone(`${cell} is too far away, scroll to it first`);
export const holdsMore = (cell, things) => nothingDone(`${cell} holds ${things.join(', ')}. Say which by its letter`);
export const wholeDrawing = (letter) => nothingDone(`${letter} is a whole drawing. Say what to click in it: {"do": "click", "on": "${letter}", "what": "..."}`);
export const notInDrawing = (what) => nothingDone(`${what} was not found in the drawing`);
export const NO_SUCH_LETTER = nothingDone(`nothing on the list has this letter. ${NEEDS_ROW}`);
export const maybeCell = (name) => nothingDone(`nothing on the list is called ${quoted(name)}. ${NEEDS_ROW}`);
export const inManyCells = (name, count, cells) => nothingDone(`${quoted(name)} stands in ${count} cells: ${cells.join('; ')}. Say which by its row and column`);
