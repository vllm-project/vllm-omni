// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Nothing leaves this page: Send only writes a line, and a reload starts over.
const byId = (id) => document.getElementById(id);
const days = [...document.querySelectorAll('[aria-pressed]')];
const food = byId('food');

for (const day of days) {
  day.addEventListener('click', () => days.forEach((one) => one.setAttribute('aria-pressed', one === day)));
}

byId('add').addEventListener('click', () => {
  if (!food.value.trim()) return;
  const line = document.createElement('li');
  line.textContent = food.value.trim();
  byId('list').append(line);
  food.value = '';
});

byId('delete').addEventListener('click', () => {
  byId('list').replaceChildren();
  days.forEach((day) => day.setAttribute('aria-pressed', false));
  byId('result').textContent = 'The plan is empty.';
});

document.querySelector('form').addEventListener('submit', (event) => {
  event.preventDefault();
  byId('result').textContent = 'Sent. Well, almost: this is only practice.';
});
