// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// What the extension reads on a page and does there, without the extension around it. Every case is a small page of its own.
// `done` is what has happened on it.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { after, before, beforeEach, test } = require('node:test');
const { chromium } = require('playwright');

const APP = path.resolve(__dirname, '../../apps/vlive/web');
const SCRIPTS = ['page_reader.js', 'page_user.js'].map((name) => fs.readFileSync(path.join(APP, name), 'utf8'));
let browser, page, whatIsBig;

before(async () => {
  ({ whatIsBig } = await import(path.join(APP, 'tasks/job/check.mjs')));
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || chromium.executablePath() });
  page = await browser.newPage({ viewport: { width: 900, height: 700 } });
  await page.route('**/*', (route) => route.fulfill({ contentType: 'text/html', body: '<!doctype html>' }));
});
after(() => browser?.close());
beforeEach(() => show(''));

async function show(html) {
  await page.goto('http://localhost:9/');
  await page.setContent(`<script>window.done = [];</script>${html}`);
  for (const script of SCRIPTS) await page.evaluate(script);
}
const look = async () => (await page.evaluate(() => vlive.look([]))).controls;
const find = (controls, name) => {
  const one = controls.find((each) => each.n && each.name === name);
  assert.ok(one, `“${name}” is on the list`);
  return one;
};
const act = (step) => page.evaluate((one) => vlive.act(one), step);
const happened = () => page.evaluate(() => done);

test('what sends, pays, deletes or can not be told needs a yes', async () => {
  const asks = async (name, html) => {
    await show(html);
    const controls = await look();
    assert.ok(whatIsBig({ do: 'click', on: find(controls, name).n }, controls), html);
  };
  await asks('Weiter', '<button>Weiter</button>');
  await asks('OK', '<form><button>OK</button></form>');
  await asks('Send message', '<form action="#"><input name="a"><button>Send message</button></form>');
  await asks('Go', '<form action="javascript:0"><input name="a"><button>Go</button></form>');
  await asks('Go', '<form method="post" role="search"><input name="q"><button>Go</button></form>');
  await asks('Go', '<form role="search"><input name="q"><button formmethod="post">Go</button></form>');
  await asks('Delete all', '<form action="/close"><input name="item"><button>Delete all</button></form>');
  await asks('Buy now', '<a href="/product">Blue lamp <button>Buy now</button></a>');
  await asks('Go on', '<a href="/cart?action=remove&id=5">Go on</a>');
  await asks('Go on', '<a href="/cart?op=delete&id=5">Go on</a>');
  await asks('Go on', '<a href="/cart" onclick="done.push(1)">Go on</a>');
  await asks('Go on', '<a href="#!">Go on</a>');
  await asks('Go on', '<a href="/item" hx-post="/buy">Go on</a>');
  await asks('Go on', '<a href="/item" data-method="delete">Go on</a>');
  await asks('Go on', '<a href="/item" data-confirm="1">Go on</a>');
  await asks('Go on', '<a href="/item" role="button">Go on</a>');
  await asks('File', '<a href="/file" download>File</a>');
  await asks('Buy $20', '<button aria-expanded="false">Buy $20</button>');
  await asks('Pay €300 to Ann', '<div role="option">Pay €300 to Ann</div>');
  await asks('Show password', '<button>Show password</button>');
  await asks('Make my profile public', '<button role="switch" aria-checked="false">Make my profile public</button>');
  await asks('Auto submit', '<form method="post"><label><input type="checkbox" onchange="this.form.requestSubmit()">Auto submit</label></form>');
  await asks('Jetzt kaufen 15 €', '<button aria-expanded="false">Jetzt kaufen 15 €</button>');
  await asks('立即购买', '<a href="/next" role="button">立即购买</a>');
  await asks('Buy now', '<x-link>Buy now</x-link><script>document.querySelector("x-link").attachShadow({ mode: "open" }).innerHTML = "<a href=/next role=button style=display:block><slot></slot></a>";</script>');
});

test('what only shows something needs none', async () => {
  const shows = async (name, html) => {
    await show(html);
    const controls = await look();
    assert.equal(whatIsBig({ do: 'click', on: find(controls, name).n }, controls), undefined, html);
  };
  await shows('How to order', '<a href="/help">How to order</a>');
  await shows('Wie Sie Karten kaufen', '<a href="/hilfe">Wie Sie Karten kaufen</a>');
  await shows('Book number 27', '<a href="/item/37">Book number 27</a>');
  const TELLS = ['Ways to pay', 'How to order and pay', 'My lists and recipes', 'What if I cancel?', '支払い方法', '결제 방법', 'Informationen zum Kaufen', 'Cómo pagar', 'Comment payer', '如何付款', 'Next post', 'Track your order', 'Read the full post', 'Minister to cancel the plans for a new road', '政府宣布明年起不再向学校支付这笔费用'];
  for (const name of TELLS) await shows(name, `<a href="/page">${name}</a>`);
  await shows('Install', '<a href="#install">Install</a><h2 id="install">Install</h2>');
  await shows('Go', '<form action="/find"><input type="search" placeholder="Search the books"><button>Go</button></form>');
  await shows('Go', '<form role="search"><input aria-label="Book"><button>Go</button></form>');
  await shows('Search', '<form action="/find"><input name="q" aria-label="Book"><button>Search</button></form>');
  await shows('Products', '<button aria-expanded="false">Products</button>');
  await shows('Order by date', '<button aria-haspopup="menu">Order by date</button>');
  await shows('Linux', '<div role="option">Linux</div>');
  await shows('Overview', '<div role="tablist"><button role="tab">Overview</button></div>');
  await shows('More', '<details><summary>More</summary><p>Details</p></details>');
  for (const name of ['9:15', '12']) await shows(name, `<button>${name}</button>`);
  await shows('No thanks', '<button>Behind</button><div style="position:fixed;inset:0"><button>No thanks</button></div>');
  await shows('In stock', '<form role="search"><label><input type="checkbox">In stock</label></form>');
  await shows('Pay later', '<form method="post"><label><input type="checkbox">Pay later</label></form>');
  await shows('Book your test', '<h2><button aria-expanded="false">Book your test</button></h2>');
});

test('Enter only starts a search without a yes', async () => {
  const enter = async (html) => {
    await show(html);
    await page.focus('input, textarea, button');
    return whatIsBig({ do: 'key', key: 'Enter' }, await look());
  };
  assert.equal(await enter('<form action="/find"><input name="q"></form><button>Pay</button>'), undefined);
  assert.equal(await enter('<textarea name="q"></textarea>'), undefined);
  assert.equal((await enter('<textarea placeholder="Message Ann"></textarea>')).name, 'Message Ann');
  assert.equal((await enter('<form action="#"><input placeholder="Name"></form>')).name, 'Name');
  for (const type of ['checkbox', 'radio', 'range']) assert.equal((await enter(`<form action="#"><input type="${type}" aria-label="It"></form>`)).name, 'It', type);
  assert.equal(await enter('<form action="/find" role="search"><input type="checkbox" aria-label="In stock"></form>'), undefined);
  assert.equal((await enter('<a href="/">Cookies</a><button>Bid</button><button>Accept</button>')).name, 'Bid');
});

test('Enter on a button of a form presses that button', async () => {
  const FORM = '<form onsubmit="done.push(`sent`); return false"><input type="KIND" value="Show more" onclick="done.push(`more`)"><button>Order</button></form>';
  for (const [kind, all] of [['button', ['more']], ['submit', ['more', 'sent']]]) {
    await show(FORM.replace('KIND', kind));
    await page.focus('input');
    await look();
    await act({ do: 'key', key: 'Enter' });
    assert.deepEqual(await happened(), all);
  }
});

test('a step that comes too late is not carried out', async () => {
  await show('<button onclick="done.push(1)">Next</button>');
  await look();
  assert.ok((await act({ do: 'click', on: 1, until: Date.now() - 1 })).refused.includes('the page was busy'));
  assert.deepEqual(await happened(), []);
  assert.equal((await act({ do: 'click', on: 1, until: Date.now() + 500 })).refused, undefined);
  assert.deepEqual(await happened(), [1]);
});

test('a form is read and filled in whatever its fields are called', async () => {
  // A form hands out its fields under their names, so `form.matches` can be a field and no longer the method.
  const NAMES = ['children', 'childNodes', 'elements', 'matches', 'closest', 'contains', 'title', 'type', 'id', 'name', 'value', 'options', 'control'];
  // A form that listens to clicks is a thing of its own on the list.
  for (const [form, link] of [['<form>', '<a href="#a">Help</a>'], ['<form onclick="event.stopPropagation()">', '']])
    for (const name of NAMES) {
      await show(`${form}Who travels?<input name="${name}" aria-label="Children"><input type="search" name="q" aria-label="Words">${link}<button>Go</button></form>`);
      const controls = await look();
      for (const one of ['Words', 'Go']) find(controls, one);
      if (link) assert.ok(controls.some((one) => one.name === 'Who travels?'), name);
      assert.equal((await act({ do: 'type', on: find(controls, 'Children').n, text: 'two' })).refused, undefined, name);
      assert.equal(await page.inputValue('[aria-label=Children]'), 'two', name);
    }
});

test('passwords, cards and codes are neither read nor typed', async () => {
  const OWN = [
    '<input type="password" aria-label="It" value="hunter2">',
    '<input style="-webkit-text-security: disc" aria-label="It" value="hunter2">',
    '<input aria-label="It" autocomplete="section-a billing cc-number" value="hunter2">',
    '<input aria-label="It" autocomplete="current-password" value="hunter2">',
    '<input aria-label="It" autocomplete="new-password" value="hunter2">',
    '<input aria-label="It" autocomplete="one-time-code" value="hunter2">',
    '<input aria-label="It" autocomplete="transaction-amount" value="hunter2">',
    '<input aria-label="It" placeholder="**** 4242" value="hunter2">',
    '<input aria-label="It" inputmode="numeric" maxlength="16" value="hunter2">',
    '<input aria-label="It" inputmode="numeric" maxlength="6" value="hunter2">',
    '<form><input maxlength="1" value="hunter2"><input maxlength="1"><input maxlength="1"><input maxlength="1"></form>',
  ];
  for (const html of OWN) {
    await show(html);
    const controls = await look();
    assert.ok(!JSON.stringify(controls).includes('hunter2'), html);
    assert.ok(controls.find(({ n }) => n).now.includes('filled in'));
    assert.ok((await act({ do: 'type', on: 1, text: 'x7k2' })).refused.startsWith('nothing was done: only the person'), html);
    assert.equal(await page.inputValue('input'), 'hunter2');
  }
  await show('<input aria-label="Card" value="4532 0151 1283 0366">');
  assert.ok(!JSON.stringify(await look()).includes('4532'), 'Luhn PAN value redacted');
  await show('<input name="captcha" placeholder="It">');
  await look();
  assert.ok((await act({ do: 'type', on: 1, text: 'x7k2' })).refused.includes('only the person can answer it'));
  await show('<input type="password" aria-label="It" value="hunter2">');
  await look();
  await page.evaluate(() => (document.querySelector('input').type = 'text'));
  assert.ok(!JSON.stringify(await look()).includes('hunter2'), 'also when the page shows it');
  await show('<input placeholder="Email" onfocus="setTimeout(() => pin.focus())"><input id="pin" type="password">');
  await look();
  assert.ok((await act({ do: 'type', on: 1, text: 'ann@home' })).refused.includes('the cursor does not go there'));
  assert.deepEqual(await page.$$eval('input', (all) => all.map(({ value }) => value)), ['', '']);
});

test('dictated words go to the cursor and overwrite nothing', async () => {
  const says = (text) => act({ do: 'dictate', text });
  const has = () => page.evaluate(() => document.activeElement.value ?? document.activeElement.innerHTML);
  for (const [html, two, one] of [
    ['<textarea></textarea>', 'See you at five.\nAnn', 'See you at five.'],
    ['<textarea>Hello,</textarea>', 'Hello, See you at five.\nAnn', 'Hello, See you at five.'],
    ['<input>', 'See you at five. Ann', 'See you at five.'],
    ['<input type="search" value="Q: ">', 'Q: See you at five. Ann', 'Q: See you at five.'],
    ['<div contenteditable></div>', 'See you at five.<div>Ann</div>', 'See you at five.'],
    ['<div contenteditable><p>Hello</p></div>', '<p>Hello See you at five.</p><p>Ann</p>', '<p>Hello See you at five.</p>'],
    // Whoever comes into such a field with the Tab key has all of it selected.
    ['<input type="email" value="To:">', 'To: See you at five. Ann', 'To: See you at five.'],
  ]) {
    await show(html);
    await page.evaluate(() => {
      const box = document.querySelector('textarea, input, div');
      box.focus();
      if (box.type === 'email') box.select();
      else if ('value' in box) box.setSelectionRange(99, 99);
      else getSelection().modify('move', 'forward', 'documentboundary');
    });
    assert.equal((await says('')).refused, undefined, html);
    await says(' See you at five.');
    await says('\nAnn');
    assert.equal(await has(), two);
    await act({ do: 'unsay' });
    assert.equal(await has(), one);
    await act({ do: 'unsay' });
    assert.ok((await act({ do: 'unsay' })).refused.includes('the last words are not before the cursor'));
  }
  // A new line by itself is there, too, in an editor on the page and in one that a part of the page keeps to itself.
  for (const html of ['<div contenteditable>Mine.</div>', '<x-box></x-box>']) {
    await show(html);
    await page.evaluate(() => {
      const own = document.querySelector('x-box')?.attachShadow({ mode: 'open' });
      if (own) own.innerHTML = '<div contenteditable>Mine.</div>';
      const box = (own ?? document).querySelector('div');
      box.focus();
      getSelection().modify('move', 'forward', 'documentboundary');
    });
    const inside = () => page.evaluate(() => (document.querySelector('x-box')?.shadowRoot ?? document).querySelector('div').innerText);
    for (const words of [' Hello.', '\n', ' Bye.']) assert.equal((await says(words)).refused, undefined, `${html} ${JSON.stringify(words)}`);
    assert.equal(await inside(), 'Mine. Hello.\nBye.');
    for (let left = 3; left > 0; left -= 1) assert.equal((await act({ do: 'unsay' })).refused, undefined);
    // The browser can leave a last line break that nobody sees.
    assert.equal((await inside()).trimEnd(), 'Mine.');
  }
  await show('<div contenteditable><img src="data:," width="9" height="9"></div>');
  await page.evaluate(() => {
    document.querySelector('div').focus();
    getSelection().modify('move', 'forward', 'documentboundary');
  });
  await says(' Hello.');
  const withImg = await has();
  assert.ok(withImg.startsWith('<img') && withImg.endsWith('Hello.'), 'a picture stays');
  await show('<textarea>One two three.</textarea>');
  await page.evaluate(() => {
    document.querySelector('textarea').focus();
    document.querySelector('textarea').setSelectionRange(4, 7);
  });
  await says(' and a half');
  assert.equal(await has(), 'One two and a half three.', 'a selection stays');
  await page.evaluate(() => (document.querySelector('textarea').value += ' Four.'));
  assert.ok((await act({ do: 'unsay' })).refused.includes('the last words are not before the cursor'));
});

test('dictated words send nothing and go into no password, card or code', async () => {
  const says = (text) => act({ do: 'dictate', text });
  await show('<form onsubmit="done.push(1); return false"><input><button>Send</button></form>');
  await page.focus('input');
  await says(' Hello.\n\nSend.\n');
  assert.equal((await page.inputValue('input')).trim(), 'Hello. Send.');
  assert.deepEqual(await happened(), []);
  for (const [html, why] of [
    ['<input type="password">', 'only the person'],
    ['<input autocomplete="cc-number">', 'only the person'],
    ['<input inputmode="numeric" maxlength="6">', 'only the person'],
    ['<input readonly>', "it can't be typed in"],
    ['<input type="number">', 'did not take the words'],
    ['<input type="checkbox">', 'Click into one first'],
    ['<button onclick="done.push(1)">Send</button>', 'Click into one first'],
    ['<p>Hello</p>', 'Click into one first'],
  ]) {
    await show(html);
    await page.evaluate(() => document.querySelector('input, button')?.focus());
    assert.ok((await says(' Hello.')).refused.includes(why), html);
    assert.equal(await page.evaluate(() => document.querySelector('input')?.value.replace('on', '') ?? ''), '');
    assert.deepEqual(await happened(), []);
  }
});

test('a press goes to the thing on the list and to nothing else', async () => {
  const CARD = '<a href="#lamp" id="lamp" style="display: block; position: relative; width: 400px; height: 200px">Blue lamp<button style="position: absolute; inset: AT" onclick="done.push(1)">Buy</button></a>';
  await show(CARD.replace('AT', '80px 150px'));
  await act({ do: 'click', on: find(await look(), 'Blue lamp Buy').n });
  assert.deepEqual([await happened(), await page.evaluate(() => location.hash)], [[], '#lamp']);
  await show(CARD.replace('AT', '0'));
  assert.equal((await act({ do: 'click', on: find(await look(), 'Buy').n })).refused ?? '', '');
  assert.deepEqual(await happened(), [1]);
});

test('nothing is pressed that has changed since the list was made', async () => {
  const CHANGED = 'nothing was done: the page has changed since you looked';
  await show('<button onclick="done.push(this.textContent)">Next</button>');
  await look();
  await page.evaluate(() => (document.querySelector('button').textContent = 'Pay now'));
  assert.ok((await act({ do: 'click', on: 1 })).refused.startsWith(CHANGED));
  await show('<button onclick="done.push(this.textContent)">Buy for 20</button>');
  await look();
  await page.evaluate(() => (document.querySelector('button').textContent = 'Buy for 9000'));
  assert.ok((await act({ do: 'click', on: 1 })).refused.startsWith(CHANGED));
  await show('<input type="search"><form onsubmit="done.push(1); return false"><input id="comment"></form>');
  await page.focus('[type=search]');
  await look();
  await page.focus('#comment');
  assert.ok((await act({ do: 'key', key: 'Enter' })).refused.startsWith(CHANGED));
  assert.deepEqual(await happened(), []);
});

test('nothing is used that something else lies over', async () => {
  await show('<input placeholder="Name"><button onclick="done.push(1)">Next</button>');
  await look();
  await page.evaluate(() => document.body.insertAdjacentHTML('beforeend', '<div style="position: fixed; inset: 0"></div>'));
  for (const step of [
    { do: 'type', on: 1, text: 'Ada' },
    { do: 'click', on: 2 },
  ])
    assert.ok((await act(step)).refused.includes('something else lies over it now'));
  assert.deepEqual([await page.inputValue('input'), await happened()], ['', []]);
});

test('what is switched off stays unused', async () => {
  await show('<button disabled onclick="done.push(1)">Next</button><input placeholder="Name" value="Ada"><input placeholder="Company" disabled><input placeholder="Day" readonly>');
  const controls = await look();
  await page.focus('[placeholder=Name]');
  for (const [step, why] of [
    [{ do: 'click', on: find(controls, 'Next').n }, 'it is switched off'],
    [{ do: 'type', on: find(controls, 'Company').n, text: 'Acme' }, 'it is switched off'],
    [{ do: 'type', on: find(controls, 'Day').n, text: 'May' }, "it can't be typed in"],
  ])
    assert.ok((await act(step)).refused.includes(why));
  assert.equal(await page.inputValue('[placeholder=Name]'), 'Ada');
  await show('<form role="search" onsubmit="done.push(1); return false"><input name="q"><button disabled>Go</button></form>');
  await page.focus('input');
  await look();
  await act({ do: 'key', key: 'Enter' });
  assert.deepEqual(await happened(), []);
});

test('fields that only take a form of their own', async () => {
  for (const [html, text, value, refused] of [
    ['<input type="range" min="1" max="20" value="4">', '12 people', '12'],
    ['<input type="range" min="1" max="20" value="4">', 'a lot', '4', 'takes a number from 1 to 20'],
    ['<input type="range" min="1" max="20" value="4">', '50', '4', 'takes a number from 1 to 20'],
    ['<input type="month">', '2027-03', '2027-03'],
    ['<input type="datetime-local">', 'March 9', '', 'it takes a text like 2000-01-31T09:05'],
    ['<input type="color">', 'red', '#000000', 'it takes a text like #ff0000'],
    ['<input type="date">', '3/9/2027', '2027-03-09'],
  ]) {
    await show(html);
    await look();
    const { refused: why = '' } = await act({ do: 'type', on: 1, text });
    assert.ok(refused ? why.includes(refused) : why === '', `${html} ${text}`);
    assert.equal(await page.inputValue('input'), value);
  }
  await show('<input type="range">');
  await look();
  assert.ok((await act({ do: 'scroll', on: 1, dy: 100 })).refused.includes('a slider only takes a number'));
});

test('boxes that the page has drawn itself have a name', async () => {
  await show('<div role="radio">Express delivery</div><button role="switch">Dark mode</button>');
  const controls = await look();
  assert.equal(find(controls, 'Express delivery').kind, 'radio');
  assert.equal(find(controls, 'Dark mode').now, 'off');
});

test('a menu can be a box to tick that nobody sees, under its label', async () => {
  await show(`<style>#box { position: absolute; width: 120px; height: 30px; opacity: 0 } #box:not(:checked) ~ ul { display: none }</style>
    <input type="checkbox" id="box" role="button" aria-haspopup="true" aria-label="9 languages"><label for="box" style="display: block; width: 120px; height: 30px">9 languages</label>
    <ul><li><a href="/de">Deutsch</a></li></ul>`);
  let controls = await look();
  const { n, kind, value, asks } = find(controls, '9 languages');
  assert.deepEqual([kind, value, asks], ['button', 'closed', false]);
  assert.ok(controls[0].now.includes('still closed, with more inside: "9 languages"'));
  await act({ do: 'click', on: n });
  controls = await look();
  assert.equal(find(controls, '9 languages').value, 'open');
  find(controls, 'Deutsch');
});

test('a heading that can be pressed is not listed beside its own button', async () => {
  await show('<h3 style="cursor: pointer">Step 1: <button aria-expanded="false">Get a licence</button></h3><div style="cursor: pointer">A blue lamp for the garden <button>More</button></div>');
  const names = (await look()).filter(({ n }) => n).map(({ kind, name }) => `${kind} ${name}`);
  assert.deepEqual(names.slice(0, 3), ['button Get a licence', 'item A blue lamp for the garden More', 'button More']);
});

test('an entry of a list with a link in it is that link', async () => {
  await show('<ul role="listbox"><li role="option"><a href="https://other.test/de">Deutsch</a></li><li role="option" onclick="done.push(1)">Any</li></ul>');
  const controls = await look();
  assert.deepEqual(controls.filter(({ n }) => n).slice(0, 2).map(({ kind, name, leaves }) => [kind, name, leaves]), [['link', 'Deutsch', true], ['item', 'Any', false]]);
  await act({ do: 'click', on: find(controls, 'Any').n });
  assert.deepEqual(await happened(), [1]);
});

test('the list says what is not on it and what leads away', async () => {
  await show('<button aria-expanded="false">Products</button><button aria-haspopup="menu">Toggle navigation menu</button><a href="https://other.test/">Blog</a><a href="/news">News</a>');
  const controls = await look();
  assert.ok(controls[0].now.includes('still closed, with more inside: "Products", "Toggle navigation menu"'));
  assert.ok(find(controls, 'Blog').now.includes('leads to another website'));
  assert.deepEqual([find(controls, 'Blog').leaves, find(controls, 'News').leaves, controls[0].isClosed], [true, false, true]);
  assert.equal(find(controls, 'News').now, '');
});

test('the way back is only there on another page, not after a filter', async () => {
  const isBack = async () => (await look()).some(({ name }) => name.startsWith('Go back to '));
  await show('');
  await page.evaluate(() => history.pushState(null, '', '/list'));
  assert.equal(await isBack(), true);
  await page.evaluate(() => history.pushState(null, '', '/list?name=lamp'));
  assert.equal(await isBack(), false);
});

test('typing into a button that opens a list says what to do instead', async () => {
  await show('<button role="combobox" aria-expanded="false">v26</button><button>Copy</button>');
  await look();
  assert.ok((await act({ do: 'type', on: 1, text: '24' })).refused.includes('has to be pressed first'));
  assert.ok((await act({ do: 'type', on: 2, text: '24' })).refused.includes('nobody can type into a button'));
  await show('<a href="/search">Search</a>');
  assert.ok((await act({ do: 'type', on: find(await look(), 'Search').n, text: 'bees' })).refused.includes('pressed first, then it shows where to type'));
});

test('a long page is read in time', async () => {
  const row = '<tr><td>Ann</td><td><a href="/mail">Open</a></td><td><button>Delete</button></td></tr>';
  await show(`<table>${row.repeat(3000)}</table>`);
  const took = await page.evaluate(() => {
    const start = performance.now();
    vlive.look([]);
    return performance.now() - start;
  });
  assert.ok(took < 3000, `${Math.round(took)} ms`);
  await show('<div>'.repeat(200) + '<p>Hello</p>'.repeat(3000));
  assert.ok((await look()).length > 100);
});
