// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The questions between the steps of a browser job. `now` is the situation in words (job_moment.mjs), without the picture.

const WHERE_EXAMPLES = `Two examples from other websites.

The job: Paint every new box green from now on.
The open page shows one box with a list of colours, and the links "Boxes" (B) and "Settings" (D).
The answer:
"From now on" is about all boxes and not about this one, and such a thing is kept in the settings.
{"page": "D"}

The job: Paint this box green.
The open page shows one box with a list of colours, and the links "Boxes" (B) and "Settings" (D).
The answer:
This box is on the open page, with its colours beside it.
{"page": "open"}

Now this job.

`;

// Before the first step.
export function askWhere(now, isOnlyLinks) {
  const [some, one] = isOnlyLinks ? ['links', 'link'] : ['links or buttons', 'link or button'];
  return (
    `${WHERE_EXAMPLES}${now}\n\nWhere on this website is that done: on the open page, or on a page that one of the ${some} above opens? ` +
    `Say in one sentence where. Then the last line as JSON: {"page": "open"}, or {"page": "C"} with the letter of the ${one}.`
  );
}

// At “done” of a job with several parts. They are listed once from its words alone: while the model looks at the page it makes up parts
// that nobody has asked for.
const PARTS_EXAMPLES = `Three examples.

The job: Paint the gate green, no, blue, and then tell me how tall it is.
{"parts": ["paint the gate blue", "tell how tall the gate is"]}

The job: Water the plant to the left of the tall one, the one you moved on Sunday.
{"parts": ["water the plant to the left of the tall one"]}

The job: Fold every shirt except the red one.
{"parts": ["fold every shirt except the red one"]}

Now this job.

`;
export const whichParts = (written) =>
  'Which parts does a job have? A part is one thing that has to be done or answered. What only says where, when or which one ' +
  `belongs to its part. After a correction only the last word counts.\n\n${PARTS_EXAMPLES}The job: ${written}`;

// Two ways of asking what the steps have made of the page. Either of them alone also doubts what is right, so only what both of them
// call unfinished is told, in the model's own words from the first answer.
export const askMade = (now) =>
  `${now}\n\nWhat does the job ask for, and what have the steps made of the page? One sentence for each. Then the last line ` +
  'as JSON: {"done": true}, or {"done": false} if something that the job asks for is missing or was done to the wrong thing.';
export const askWhichIsTrue = (now) =>
  `${now}\n\nOne of these two sentences is true:\n1. The page now shows everything that the job asks for.\n` +
  '2. Something that the job asks for is missing, or it was done to the wrong thing.\nWhat on the page shows which one is true? ' +
  'Say it in one or two sentences. Then the last line as JSON: {"true": 1} or {"true": 2}.';

export const askEachDone = (now, parts) =>
  `${now}\n\nThe job has ${parts.length} parts:\n${parts.map((part, index) => `${index + 1}. ${part}`).join('\n')}\n\n` +
  'What was done for each of them, by the steps so far or on the page as it is now? One short sentence for each. Then the last ' +
  'line as JSON: {"open": [2]} with the numbers of the parts that nothing was done for yet, or {"open": []} if there is none.';

// For a job such as “Select words similar to old, large”: which of the boxes belongs to which word.
export function askPairs(words, boxes) {
  const which =
    words.length === 1
      ? `Which of these words is similar to "${words[0]}"?`
      : 'For each word of the job, which of these words is similar to it?';
  return (
    `The job: Select words similar to ${words.join(', ')}.\n` +
    `The words that can be selected: ${boxes.join(', ')}.\n\n${which}\n` +
    'Each word of the job has exactly one, and a word can be similar to itself.\n' +
    'Answer with one line for each word of the job, for example: "big" is similar to "large".'
  );
}

// Before the last press, about a piece of the page. Without the four names the model also says “maroon” or “sky”.
export const COLOUR_QUESTION = 'What color is the square? Answer with one word: red, yellow, green or blue.';
// The form of the makers' own example for finding things.
export const BLOCKS_QUESTION = 'Locate every small square block, output the bbox coordinates using JSON format.';
