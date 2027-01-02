// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Worked examples for whole browser jobs. They come after the rules (rules.mjs) and have the form in which the page
// tells of every moment (job_moment.mjs), without the picture. Only the examples that fit the switches are shown.
import { normalizeTokens } from '../../lib/text.mjs';

// From pages of the kind that the model was tested on, but other versions of them.
const GENERATE = `The job: Generate a number greater than 3, then press submit.

Steps so far:
- click button "Generate" (the page changed: "-" became "1")

What can be seen now:
- text "1", at 240,297
A. button "Generate", at 132,450
B. button "Submit", at 369,450

Nothing here can be scrolled.

The right answer:
The number is 1, which is not greater than 3, so I generate another one.
{"do": "click", "on": "A"}`;

const SPINNER = `The job: Select 3 with the spinner and hit Submit.

Steps so far:
- click link "up" (the page changed: text field "Select a value:" now says "1")
- click link "up" (the page changed: text field "Select a value:" now says "2")
- click link "up" (the page changed: text field "Select a value:" now says "3")

What can be seen now:
A. text field "Select a value:", now: has the cursor; 3, at 231,231
B. link "up", at 438,216
C. link "down", at 438,243
D. button "Submit", at 159,324

Nothing here can be scrolled.

The right answer:
The spinner already shows 3, so the remaining step is to press Submit.
{"do": "click", "on": "D"}`;

const SCROLLING = `The job: Scroll the textarea to the bottom of the text hit submit.

Steps so far:
none

What can be seen now:
A. text field with several lines, now: more below (dy 138 to the end), more above; Ac leo purus amet viverra tortor. Id mollis massa dolor,. Lobortis. Sagittis amet, risus fringilla fringilla. Dignissim fermentum faucibus suspendisse. Lectus.…, at 240,330
B. button "Submit", at 150,546

The right answer:
The text goes on below the part that can be seen, 138 more to its end, and the job asks for the end, so I scroll down inside the field before I press Submit.
{"do": "scroll", "on": "A", "dy": 138}`;

const GREATEST = `The job: Find and pick the card with the greatest number, then press submit.

Steps so far:
- click item "15" (the page changed)

What can be seen now:
A. item "15", at 84,300
B. item "11", at 240,300
C. item "7", at 396,300
D. button "Submit", at 240,489

Nothing here can be scrolled.

The right answer:
The greatest number, 15, is picked already, so nothing is missing and I press Submit.
{"do": "click", "on": "D"}`;

// Made up, from no such page: a job that counts one by one, and doesn't count what only looks alike.
const COUNTING = `The job: How many blue birds are there?

Steps so far:
none

What can be seen now:
- text "blue bird", at 96,150
- text "red bird", at 240,150
- text "blue fish", at 384,150
- text "blue bird", at 96,222
- text "blue bird", at 240,222
A. button "2", at 90,420
B. button "3", at 240,420
C. button "4", at 390,420

Nothing here can be scrolled.

The right answer:
Blue birds, one by one: the first in the upper row is 1, the first in the lower row is 2, the second in the lower row is 3. The red bird and the blue fish don't count, so the answer is the button "3".
{"do": "click", "on": "B"}`;

// Made up as well: one of all is done, the other is further down, and the button that ends the job is in sight.
const FURTHER_DOWN = `The job: Put a star on all notes by Ann, then press "Done".

Steps so far:
- click item "star" for "Ann Buy green paint" (the page changed: it is marked now)

What can be seen now:
- text "Ann Buy green paint", at 180,180
A. item "star" for "Ann Buy green paint", now: marked, at 390,180
- text "Ben Call the bank", at 165,330
B. item "star" for "Ben Call the bank", at 390,330
C. button "Done", at 120,480

Further down on the page, out of sight now:
- text "Ann Water the plants"
D. item "star" for "Ann Water the plants"
- text "Cleo Pay the rent"
E. item "star" for "Cleo Pay the rent"

The page goes on below, 260 more to the end.

The right answer:
Notes by Ann, one by one: "Buy green paint" is marked, "Water the plants" further down is not, so I click its star before I press Done.
{"do": "click", "on": "D"}`;

// Made up as well: a number of things in all, put together from different ones.
const ADDED_UP = `The job: Put 3 pieces of fruit into the basket, then press "Pay".

Steps so far:
- click item "+" for "Apple" (the page changed: in sight now: "1")
- click item "+" for "Apple" (the page changed: in sight now: "2")
- click item "+" for "Pear" (the page changed: in sight now: "1")

What can be seen now:
- text "Apple", at 120,120
A. item "-" for "Apple", at 90,180
- text "2", at 150,180
B. item "+" for "Apple", at 210,180
- text "Pear", at 120,270
C. item "-" for "Pear", at 90,330
- text "1", at 150,330
D. item "+" for "Pear", at 210,330
E. button "Pay", at 150,450

Nothing here can be scrolled.

The right answer:
Fruit in the basket, added up: 2 apples and 1 pear are 3 in all, as many as the job asks for, so I press Pay.
{"do": "click", "on": "E"}`;

// Made up as well: the answer stands on another page, so the first step opens that page instead of answering from the start page.
const OTHER_PAGE_EXAMPLE = `The job: Read out the opening hours of the Oak Branch.

Steps so far:
none

What can be seen now:
- text "Welcome to City Library. New books arrive every Tuesday.", at 240,120
A. link "Home", now: marked, at 90,60
B. link "Catalogue", at 210,60
C. link "Branches", at 330,60
D. link "Oak Branch", at 180,260

Nothing here can be scrolled.

The right answer:
The opening hours are not shown on the start page, and "Oak Branch" has its own page, so I open it first.
{"do": "click", "on": "D"}`;

const hasUnmarkedNavLinks = (controls) =>
  Array.isArray(controls) &&
  controls.filter(
    ({ n, kind, leads, opens, isBack, leaves, marked, now }) =>
      n && (kind === 'link' || leads || opens) && !isBack && !leaves && !marked && !normalizeTokens(now ?? '').includes('marked'),
  ).length >= 2;

const isUpperAscii = (c) => c >= 'A' && c <= 'Z';

// Without the switch `letters` everything has a number.
function numbered(example) {
  const lines = String(example)
    .split('\n')
    .map((line) => (line.length >= 3 && isUpperAscii(line[0]) && line[1] === '.' && line[2] === ' ' ? `${line.charCodeAt(0) - 64}. ${line.slice(3)}` : line));
  let joined = lines.join('\n');
  for (let code = 65; code <= 90; code += 1) {
    const letter = String.fromCharCode(code);
    joined = joined.replaceAll(`"on": "${letter}"`, `"on": ${code - 64}`);
  }
  return joined;
}

// `more` holds further ones, for what only some pages have.
export function examples({ letters, whole, inall, count, navigateFirst }, more = [], controls = []) {
  const nav = navigateFirst && hasUnmarkedNavLinks(controls) ? [OTHER_PAGE_EXAMPLE] : [];
  const shown = [GENERATE, SPINNER, SCROLLING, GREATEST, count && COUNTING, whole && FURTHER_DOWN, inall && ADDED_UP, ...more, ...nav].filter(Boolean);
  const written = shown.map((example, index) => `Example ${index + 1}\n${letters ? example : numbered(example)}`);
  return (
    `\n\nBelow are ${shown.length} worked examples from other pages. Each one shows a moment of another job and the right next step there. ` +
    "The picture is left out. They only show how to decide. Their words and numbers don't belong to the job at hand.\n\n" +
    `${written.join('\n\n')}\n\nEnd of the examples. Now comes the real page. Answer with one sentence and one step for it.`
  );
}
