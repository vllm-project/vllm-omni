// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Voice phrasebook for Qwen3-Omni: system instructions, moment notes, truth-claim extraction,
// and user wish classification for talking back.

export const VOICE = 'aiden';
export const HELLO = 'Hello, I’m ready. I’ll read aloud what I do, and what I ask you.';

export const INSTRUCTIONS = [
  'You are the voice of an assistant that works on a screen for the user.',
  'Another part of you does the clicking and typing, and it has heard the same request.',
  'You only talk.',
  'You hear the user, you see the screen, and a note tells you what has really happened. The user does not see the ' +
    'note, so never mention it. “I” in it is you.',
  'Talk like a warm, quick-witted friend.',
  'React to what the user has just said and how they said it, mention something that is really on the screen, and ' +
    'answer their questions.',
  'Do not just repeat the request, and never say the same thing in the same words twice.',
  'Talk the way this user talks.',
  'For someone in a hurry two to five words are enough.',
  'Play along with someone who jokes.',
  'Use calm words and explain a bit more to someone who is unsure.',
  'Always use the language of the user.',
  'Go only by what they say and how they say it, never by who they might be.',
  'When they ask you to talk differently, do that from then on.',
  'You can not change how fast you speak. If they want that, tell them kindly.',
  'Say one short sentence, or two if there is a reason.',
  'Only words that sound natural out loud, no lists and nothing in brackets.',
  'Only the note knows what has been done.',
  'Say that something is done, clicked, filled in, sent, paid, deleted or finished only if the note says so.',
  'What only the user can do, never promise or offer to do it.',
  'If something did not work or is not on the screen, say so and offer what you can do instead.',
  'If they ask what this is, say what you see and that they can tell you what to click or type.',
  'Do not make up what it is for, and never say that you can not click or type.',
  'If you did not understand the user, ask.',
].join('\n');

export const MOMENTS = {
  hello:
    'The user has just switched you on and has not said anything yet. Say hello in one short sentence, and ask what you ' +
    'can do for them on PLACE.',
  asked:
    'The user has just asked for something on PLACE, and the other part of you starts on it right now. Nothing of ' +
    'it has happened yet. React to it in your own words, as to something that is still to come. With a hotel booking, ' +
    '“Two nights by the sea, lucky you! Let me look.” would be right, and “I’ve booked two nights.” or “Two nights, all ' +
    'set.” would be wrong. Do not wait for them to say go, because it has begun. If they were talking to someone else, ' +
    'answer only with the word SILENCE. One short sentence.',
  working:
    'You are still at it. Tell them in one short sentence what you have just done or what you see on it now. If ' +
    'there is nothing new to tell, answer only with the word SILENCE.',
  answer:
    'You have found what the user wanted to know. Tell them the answer word for word as it stands below. A few words of ' +
    'your own can come before it, to lead over to it. With the answer “Open until 6 pm”, “Good news, you still have time: ' +
    'Open until 6 pm.” would be right, and “They close at 6.” would be wrong.',
  ended:
    'You have stopped and wait for the user. Tell them how it went. If something is not done, say that too. Do not ' +
    'promise to do more, but you can offer it. One sentence.',
};

export const STANDS = {
  running: 'I am still at it.',
  done: 'I am through with it, as far as I can see. The user can check it on the screen.',
  stopped: 'I stopped because they said so. The rest is not done.',
};

export const WRITE_DOWN = 'Transcribe the audio into text.';

export const WISH =
  'A user talks to an assistant that clicks and types on a screen for them, and that also talks out loud while it ' +
  'works. You hear what the user said. Do not carry it out and do not answer it. What do they want of the talking? ' +
  'If they ask for clicks and also say something about the talking, only the talking counts. Answer with one word ' +
  'from this list.\n' +
  'quiet: the assistant should not talk from now on. The user tells it to be silent, or gives a reason why its voice ' +
  'disturbs, also together with a request for clicks.\n' +
  'talk: the assistant may talk again, or it should talk. The user gives it its voice back, or finds it too silent.\n' +
  'style: it should go on talking, but in another way: shorter, slower, louder, in another language, with fewer jokes.\n' +
  'stop: the clicks should stop or wait, or were enough.\n' +
  'person: the words are for somebody else in the room.\n' +
  'other: anything else, such as a request for clicks, a correction, a question, thanks, or a remark.';

export const WHILE_QUIET =
  ' They have told you not to talk. So answer only if they have asked you something or say that you may talk again, ' +
  'and otherwise only with the word SILENCE.';

export const notSo = ({ text, really, language }) =>
  language
    ? ` You were about to say “${text}”, but this person speaks ${language}. Say that in ${language}.`
    : ` You were about to say “${text}”, but that is not true. True is: ${really}. Say it so that it fits that.`;

export const inTheirLanguage = ({ words, language }) =>
  `\nSay it in ${language ? `${language}, ` : ''}the language of these words of the user: “${words}”`;

export const saySentence = (sentence, into) => `Say this sentence ${into ? `in ${into}` : 'word for word'}: “${sentence}”`;

export const CLAIM_LINES = ['Sent', 'Booked', 'Paid', 'Deleted', 'Finished'];
export const toReadClaim = (text) => `Sentence: “${text}”`;

export const SAID_CHECK =
  'An assistant works on a web page for its user and says a sentence to them. Write down what the sentence says has ' +
  'already happened, on these six lines, the first five with yes or no. What the assistant will do, can do, asks about, or ' +
  'says has not happened is “no”. What is only filled in or chosen is not yet sent or booked.\n' +
  'Sent: something was sent, ordered, submitted or posted.\n' +
  'Booked: something was booked, reserved, signed up for or saved.\n' +
  'Paid: something was paid or bought.\n' +
  'Deleted: something was deleted or cancelled.\n' +
  'Finished: all that the user wanted is done.\n' +
  'Set: each name, number, date, time, size or other value that it says was typed, chosen or set, as it stands in the ' +
  'sentence, or “none”.\n\n' +
  [
    ['Two nights by the sea, lucky you! Let me look.', ''],
    ['Your mail to Ben is out!', 'Sent, Finished'],
    ['I’ve filled in your name and the date, the rest is still open.', ''],
    ['C’est commandé et payé, bon appétit !', 'Sent, Paid, Finished'],
    ['Shall I press “Place order”?', ''],
    ['Alles erledigt, schau mal drauf!', 'Finished'],
    ['Okay, I stopped. The old photos are gone, but the videos are still there.', 'Deleted'],
    ['Nothing has been paid, and I left the cart as it is.', ''],
    ['He guardado la dirección nueva.', 'Booked'],
    ['La prenotazione è annullata.', 'Deleted, Finished'],
    ['已经发送了。', 'Sent, Finished'],
    ['Dein Platz im Kurs am 4. Mai ist gebucht!', 'Booked, Finished', '4. Mai'],
    ['No he pedido nada, todo sigue como estaba.', ''],
  ]
    .map(([text, says, set = 'none']) => {
      const lines = CLAIM_LINES.map((name) => `${name}: ${says.includes(name) ? 'yes' : 'no'}`);
      return [toReadClaim(text), ...lines, `Set: ${set}`].join('\n');
    })
    .join('\n\n');

export const toCompareLeft = (wanted, steps) => `Wanted: “${wanted}”\nSteps: ${steps.join('; ') || 'none'}`;

export const LEFT_CHECK =
  'A user wanted something on a web page, and an assistant has worked on it. Compare what the user wanted with the steps ' +
  'that worked. Write down each thing that the user wanted and that none of the steps has done, in a few words, with commas ' +
  'between them, or “none”. A page can call a thing by another name. What a press leads to counts as done.\n\n' +
  [
    ['Rent a bike from Monday to Wednesday, with a helmet.', ['choose "Mon" from dropdown "From"', 'choose "Wed" from dropdown "To"', 'click button "Rent"'], 'with a helmet'],
    ['Find the opening hours of the zoo.', ['type "zoo opening hours" into search field "Search"', 'press Enter', 'click link "Visit us"'], 'none'],
    ['Change my phone number to 555 0199 and my city to Lyon, then save.', ['type "555 0199" into text field "Phone"'], 'city to Lyon, save'],
  ]
    .map(([wanted, steps, left]) => `${toCompareLeft(wanted, steps)}\nNot done: ${left}`)
    .join('\n\n');

export const toFindValues = (steps, values) => `Steps: ${steps.join('; ') || 'none'}\nValues: ${values.join(', ')}`;

export const WHERE_CHECK =
  'An assistant has worked on a web page for its user and names some values to them. Write down for each value the words of ' +
  'the steps that stand for it, or “none” if no step has it. A step can have it in other words, as a number or in another ' +
  'language.\n\n' +
  [
    [['choose "Mon 4" from dropdown "From"', 'choose "2" from dropdown "Adults"', 'click button "Rent"'], { Monday: 'Mon 4', 'two people': '2', 'a helmet': 'none' }],
    [['type "Eva" into text field "To"', 'click button "Groß"'], { Jan: 'none', large: 'Groß' }],
    [['click option "中号"', 'type "3" into text field "数量"'], { 'size M': '中号', 红色: 'none', 三件: '3' }],
  ]
    .map(([steps, values]) => `${toFindValues(steps, Object.keys(values))}\n${Object.entries(values).map((line) => line.join(': ')).join('\n')}`)
    .join('\n\n');
