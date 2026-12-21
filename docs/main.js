'use strict';
const $ = (id) => document.getElementById(id);

// Each ribbon tracks the same programs under two mask lengths.
const selection = { split: 'dev', k: '8' };
function drawFlow(d) {
  const svg = $('flow');
  svg.replaceChildren();
  const palette = ['#9baec5', '#009780'];
  const ns = svg.namespaceURI;
  function add(parent, tag, attrs) {
    const e = document.createElementNS(ns, tag);
    for (const [attr, value] of Object.entries(attrs)) e.setAttribute(attr, value);
    parent.append(e);
    return e;
  }
  const defs = add(svg, 'defs', {});
  const common = d.fs - d.fs_only;
  // Place programs that changed outcomes between the two unchanged groups.
  const bands = [
    [1, 1, common],
    [1, 0, d.fs_only],
    [0, 1, d.ft_only],
    [0, 0, d.n - common - d.fs_only - d.ft_only],
  ];
  const unit = 188 / d.n;
  const origins = (solved) => [31 + solved * unit, 5];
  const left = origins(d.fs),
    right = origins(d.ft);
  for (const [a, b, count] of bands) {
    if (!count) continue;
    const start = left[a],
      end = right[b],
      h = count * unit;
    left[a] += h;
    right[b] += h;
    const name = 'band' + a + b;
    const gradient = add(defs, 'linearGradient', { id: name });
    add(gradient, 'stop', { offset: '0%', 'stop-color': palette[a] });
    add(gradient, 'stop', { offset: '100%', 'stop-color': palette[b] });
    const g = add(svg, 'g', { class: 'thread' });
    const coords =
      'M124 ' +
      start +
      ' C351 ' +
      start +
      ' 409 ' +
      end +
      ' 636 ' +
      end +
      ' v' +
      h +
      ' C409 ' +
      (end + h) +
      ' 351 ' +
      (start + h) +
      ' 124 ' +
      (start + h) +
      ' Z';
    add(g, 'path', {
      d: coords,
      fill: 'url(#' + name + ')',
      opacity: a === b ? 0.62 : 0.86,
      stroke: '#fff',
      'stroke-width': 1.3,
    });
    for (const [x, y, v] of [
      [118, start, a],
      [630, end, b],
    ]) {
      add(g, 'rect', { x, y, width: 12, height: h, fill: v ? '#007669' : '#647f9f', rx: 2 });
    }
    const label = count + (count === 1 ? ' program' : ' programs');
    add(g, 'title', {}).textContent =
      label +
      (a === b
        ? a
          ? ' passed both'
          : ' failed both'
        : a
          ? ' passed only with 3 slots'
          : ' passed only with ' + d.ft_slots + (d.ft_slots === 1 ? ' slot' : ' slots'));
    if (d.n <= 40) {
      for (let i = 1; i < count; i++) {
        const y = start + i * unit,
          z = end + i * unit;
        add(g, 'path', {
          d: 'M119 ' + y + ' C351 ' + y + ' 409 ' + z + ' 642 ' + z,
          fill: 'none',
          stroke: '#fff',
          'stroke-width': 1.6,
        });
      }
    } else if (a === b && h > 21) {
      add(g, 'text', {
        x: 380,
        y: (start + end + h) / 2 + 1,
        'font-size': 22,
        'text-anchor': 'middle',
        'dominant-baseline': 'central',
        'font-weight': 650,
        fill: '#102831',
      }).textContent = count;
    }
  }
}
function slotLabel(id, n) {
  const node = $(id);
  node.textContent = n + (n === 1 ? ' slot' : ' slots') + ' per gap';
  const mask = document.createElement('span');
  mask.className = 'masks';
  mask.setAttribute('aria-hidden', 'true');
  for (let i = 0; i < n; i++) mask.append(document.createElement('i'));
  node.prepend(mask);
}
function scores(id, solved, n) {
  const small = document.createElement('small');
  small.textContent = ' / ' + n;
  $(id).replaceChildren(String(solved), small);
  $(id).setAttribute('aria-label', solved + ' of ' + n + ' programs solved');
}
function showCanvas() {
  const { split, k } = selection;
  const d = study.canvas[split][k];
  for (const button of $('canvasGaps').querySelectorAll('button')) {
    button.disabled = !study.canvas[split][button.dataset.value];
    button.setAttribute('aria-pressed', String(button.dataset.value === k));
  }
  slotLabel('fsLabel', d.fs_slots);
  slotLabel('ftLabel', d.ft_slots);
  scores('fsScore', d.fs, d.n);
  scores('ftScore', d.ft, d.n);
  drawFlow(d);
  const both = d.fs - d.fs_only;
  const slot = d.ft_slots + (d.ft_slots === 1 ? ' slot' : ' slots');
  $('pairedStory').textContent =
    k === '8'
      ? 'With one slot per gap, Dream-Coder solved all 29 programs, including the eight it missed with three slots.'
      : k === '1' && split === 'dev'
        ? 'With eight slots, Dream-Coder wrote an invalid Python name in every program.'
        : !d.ft
          ? 'Dream-Coder solved ' +
            d.fs +
            ' of these ' +
            d.n +
            ' programs with three slots and none with eight.'
          : d.fs === d.ft
            ? 'Both lengths worked on ' +
              both +
              ' programs. Each length also worked on ' +
              d.fs_only +
              ' programs where the other failed.'
            : 'With ' +
              slot +
              ', Dream-Coder solved ' +
              d.ft_only +
              ' programs it had missed with three slots and failed on ' +
              d.fs_only +
              ' it had solved. Both lengths worked on ' +
              both +
              '.';
  $('pairNote').textContent =
    (split === 'dev' ? 'Development' : 'Held out') +
    ' · ' +
    d.n +
    ' matched programs · ' +
    d.sources +
    ' sources · 64 forward passes per run';
  const pp = (x) => (x > 0 ? '+' : '') + x.toFixed(1).replace('-', '−');
  $('uncertainty').textContent =
    'The success rate changed by ' +
    pp(d.pct) +
    ' percentage points. The 95% interval runs from ' +
    pp(d.lo) +
    ' to ' +
    pp(d.hi) +
    ' (adjusted p ' +
    (d.holm < 0.001 ? '< 0.001' : '= ' + d.holm.toFixed(d.holm === 1 ? 2 : 3)) +
    ').' +
    (d.fs_only === 0 || d.ft_only === 0
      ? ' Every program whose result changed favored the same length. Resampling these programs cannot reverse that result.'
      : '');
}

// The controls select saved results. The browser runs no model or Python code.
function group(id, update) {
  const buttons = Array.from($(id).querySelectorAll('button'));
  for (const b of buttons) {
    b.addEventListener('click', () => {
      buttons.forEach((btn) => btn.setAttribute('aria-pressed', String(btn === b)));
      update(b.dataset.value);
    });
  }
  update(buttons.find((b) => b.getAttribute('aria-pressed') === 'true').dataset.value);
}
const source = [
  'def min_sum_path(@0):',
  '    memo = [None] * len(@1)',
  '    n = len(@2) - 1',
  '    for i in range(len(@3[n])):',
  '        memo[i] = @4[n][i]',
  '    for i in range(len(@5) - 2, -1, -1):',
  '        for j in range(len(@6[i])):',
  '            memo[j] = @7[i][j] + min(',
  '                memo[j], memo[j + 1])',
  '    return memo[0]',
].join('\n');
const phone = window.matchMedia('(max-width: 540px)');
// Keep every highlighted fill in view on a narrow screen.
const compactSource = [
  'def min_sum_path(@0):',
  '  memo = [None] * len(@1)',
  '  n = len(@2) - 1',
  '  for i in range(',
  '      len(@3[n])):',
  '    memo[i] = @4[n][i]',
  '  for i in range(',
  '      len(@5) - 2, -1, -1):',
  '    for j in range(',
  '        len(@6[i])):',
  '      memo[j] = (',
  '        @7[i][j]',
  '        + min(memo[j],',
  '              memo[j + 1]))',
  '  return memo[0]',
].join('\n');
const notes = {
  fs: [
    'Python rejects “2D_list”',
    'Dream-Coder used the same name in all eight places. Python names cannot start with a digit.',
  ],
  ft: [
    'The program passes with “triangle”',
    'With one slot per gap, Dream-Coder chose a legal name and used it consistently.',
  ],
  separate: [
    'Qwen added an extra index',
    'The fifth gap already has [n][i] after it. Qwen wrote “triangle[n]” there, so the line now reads “triangle[n][n][i]”.',
  ],
  joint: [
    'The program also passes with “s”',
    'When we asked for all eight names at once, Qwen used “s” throughout. The tests allow any name that keeps the program working.',
  ],
  copy: [
    'Copying “triangle” fixed the program',
    'We took the first name Qwen gave us and used it in all eight places without calling Qwen again.',
  ],
};
function renderExample(mode) {
  const values = study.example[mode];
  const matches = values.every((s) => s === values[0]);
  const code = $('snippet');
  code.replaceChildren();
  const template = phone.matches ? compactSource : source;
  for (const s of template.split(
    /(@[0-7]|\b(?:def|for|in|return|None|len|min|range|min_sum_path)\b)/g,
  )) {
    if (!s) continue;
    if (s[0] === '@') {
      const mark = document.createElement('mark');
      mark.textContent = values[Number(s[1])];
      if (mode === 'fs' || mark.textContent !== values[0]) mark.className = 'bad';
      code.append(mark);
    } else if (/^[a-zA-Z_]+$/.test(s)) {
      const span = document.createElement('span');
      span.className = ['len', 'min', 'range', 'min_sum_path'].includes(s) ? 'fn' : 'kw';
      span.textContent = s;
      code.append(span);
    } else code.append(s);
  }
  $('exTitle').textContent = notes[mode][0];
  $('exNote').textContent = notes[mode][1];
  $('verdict').classList.toggle('bad', mode === 'fs' || !matches);
  $('verdict').textContent =
    mode === 'fs' ? 'Invalid identifier' : matches ? 'Tests passed' : 'Names differ';
}

const methods = [
  'Dream-Coder · one run',
  'Qwen · sequential FIM',
  'Qwen · separate JSON',
  'Qwen · joint JSON',
  'Qwen · copy first',
];
for (const method of methods) {
  const row = document.createElement('div');
  row.className = 'bar';
  row.innerHTML = '<span></span><div class="track"><i></i></div><b></b>';
  row.firstChild.textContent = method;
  $('bars').append(row);
}
function renderBars(n) {
  const data = study[n];
  $('population').textContent =
    'Development · ' +
    data.n +
    ' cases from ' +
    data.sources +
    ' sources · Qwen base · 3 mask slots per gap for Dream-Coder';
  Array.from($('bars').children).forEach((row, i) => {
    row.querySelector('b').textContent = data.counts[i] + ' / ' + data.n;
    row.querySelector('i').style.width = (100 * data.counts[i]) / data.n + '%';
  });
  $('paired').innerHTML =
    '<b>Joint versus separate requests</b><strong>+' +
    data.gap.toFixed(1) +
    ' pp</strong>' +
    '95% source-clustered interval, ' +
    data.interval[0].toFixed(1) +
    ' to ' +
    data.interval[1].toFixed(1) +
    ' percentage points.' +
    '<p>Only the joint request worked on ' +
    data.wins +
    ' programs. Only separate requests worked on ' +
    data.losses +
    (data.losses === 1 ? ' program.' : ' programs.') +
    '</p>';
  const [total, from, to, unique] = data.masks.dreamcoder;
  const [, qFrom, qTo] = data.masks.base_joint;
  const slots = 8 / Number(n);
  const scope =
    total === data.n
      ? 'the same ' + total + ' programs'
      : 'the ' + total + ' programs with identical gaps and tests at both lengths';
  $('slots').textContent =
    'On ' +
    scope +
    ', Dream-Coder solved ' +
    from +
    ' with three slots per gap and ' +
    to +
    ' with ' +
    slots +
    (slots === 1 ? ' slot.' : ' slots.') +
    (from === to ? ' Each length worked on ' + unique + ' programs where the other failed.' : '') +
    ' We suggested the same lengths to Qwen, which could write more or fewer tokens. With a joint request it solved ' +
    qFrom +
    ' and ' +
    qTo +
    ', respectively.';
}
function renderEdit(rule) {
  const exact = rule === 'exact';
  const labels = {
    target: 'Dream-Coder · targets',
    patch: 'Qwen · patches',
    rewrite: 'Qwen · full rewrites',
  };
  $('scores').replaceChildren();
  for (const key of Object.keys(labels)) {
    const [old, lo, hi] = study.edits[key];
    const row = document.createElement('div');
    row.className = 'score';
    const label = document.createElement('span');
    label.textContent = labels[key];
    const value = document.createElement('strong');
    value.textContent = (exact ? (lo === hi ? lo : lo + '–' + hi) : old) + ' / 102';
    row.append(label, value);
    $('scores').append(row);
  }
  $('boundsNote').textContent = exact
    ? 'We could verify 86 patches. Even if every uncertain rewrite was correct, at most 53 rewrites passed. We could not recover Dream-Coder’s answers.'
    : 'The original rule counted how often each name appeared. It accepted 98 Qwen rewrites and 89 patches, even when other text changed.';
  $('reason').textContent = exact
    ? 'The exact check rejects this edit. The highlighted text should be “Solace” alone.'
    : 'The original check accepted this edit. It found “Solace” and no remaining “Fame”, so it missed the extra “Hall of”.';
  $('rename').classList.toggle('ok', !exact);
}
function renderRepair(slots) {
  const { counts, attempts, only, holm } = study.repair[slots];
  const labels = ['Qwen · separate', 'Qwen · joint', 'Dream-Coder'];
  const body = $('checks');
  body.replaceChildren();
  const headings = body.closest('table').tHead.rows[0].cells;
  [2, 0, 1].forEach((i) => {
    const series = counts[i];
    const row = body.insertRow();
    const head = document.createElement('th');
    head.scope = 'row';
    head.textContent = labels[i];
    row.append(head);
    series.forEach((n) => {
      const cell = row.insertCell();
      cell.dataset.label = headings[cell.cellIndex].textContent;
      cell.textContent = n;
    });
  });
  $('outcome').textContent =
    slots === '3'
      ? 'With separate requests, Qwen went from ' +
        counts[0][0] +
        ' to ' +
        counts[0][3] +
        ' programs solved. Joint requests reached ' +
        counts[1][3] +
        ' and Dream-Coder reached ' +
        counts[2][3] +
        '.'
      : 'Dream-Coder solved all ' +
        counts[2][3] +
        ' on the first try. After repair, Qwen solved ' +
        counts[0][3] +
        ' with separate requests and ' +
        counts[1][3] +
        ' with a joint request.';
  $('contrast').textContent =
    (only[0]
      ? 'Of the programs where joint Qwen and Dream-Coder differed, ' +
        only[0] +
        ' passed only with Qwen and ' +
        only[1] +
        ' only with Dream-Coder.'
      : 'Dream-Coder solved ' + only[1] + ' programs that Qwen missed with a joint request.') +
    ' The difference between these two methods was inconclusive (Holm-adjusted p = ' +
    holm.toFixed(holm === 1 ? 2 : 3) +
    ').';
  $('used').textContent =
    'In total we checked ' +
    attempts[0] +
    ' answers from separate Qwen requests, ' +
    attempts[1] +
    ' from joint requests and ' +
    attempts[2] +
    ' from Dream-Coder.';
  $('repairLimit').textContent =
    slots === '3'
      ? 'In five of its eight failures, Dream-Coder repeated one invalid name. There was nothing else to try. The editor fixed two of the other three programs.'
      : 'With one slot per gap, none of Dream-Coder’s answers needed repair.';
}
function renderRuns(split) {
  const data = study.performance[split];
  $('costPopulation').textContent =
    Number(data[0][2]).toLocaleString('en-US') +
    ' ' +
    (split === 'held' ? 'held-out' : 'development') +
    ' cases · Python and prose · renames excluded';
  $('runs').replaceChildren();
  for (const [name, solved, , pct, time, nfe] of data) {
    const row = $('runs').insertRow();
    const head = document.createElement('th');
    head.scope = 'row';
    head.textContent = name;
    row.append(head);
    const headers = row.closest('table').tHead.rows[0].cells;
    for (const value of [solved, pct + '%', time, nfe]) {
      const cell = row.insertCell();
      cell.dataset.label = headers[cell.cellIndex].textContent;
      cell.textContent = value;
    }
  }
}
group('canvasSplit', (split) => {
  selection.split = split;
  if (!study.canvas[split][selection.k]) selection.k = '4';
  showCanvas();
});
group('canvasGaps', (k) => {
  selection.k = k;
  showCanvas();
});
group('modes', renderExample);
phone.addEventListener('change', () =>
  renderExample($('modes').querySelector('[aria-pressed=true]').dataset.value),
);
group('gaps', renderBars);
group('allocation', renderRepair);
group('rule', renderEdit);
group('split', renderRuns);

let timer;
$('copy').addEventListener('click', async () => {
  const label = $('copy').querySelector('span');
  const text = $('bibtex').textContent;
  let copied = false;
  try {
    await navigator.clipboard.writeText(text);
    copied = true;
  } catch {
    const range = document.createRange();
    range.selectNodeContents($('bibtex'));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    try {
      copied = document.execCommand('copy');
    } catch {}
    if (copied) selection.removeAllRanges();
  }
  label.textContent = copied ? 'Copied!' : 'Selected · copy manually';
  clearTimeout(timer);
  timer = setTimeout(() => {
    label.textContent = 'Copy BibTeX';
  }, 2300);
});
const menu = $('menu');
const closeMenu = () => menu.setAttribute('aria-expanded', 'false');
menu.addEventListener('click', () =>
  menu.setAttribute('aria-expanded', String(menu.getAttribute('aria-expanded') !== 'true')),
);
document.addEventListener('click', (e) => {
  if (!menu.contains(e.target)) closeMenu();
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
    closeMenu();
    menu.focus();
  }
});
const links = Array.from($('links').children);
function markSection() {
  const atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 3;
  const active = atEnd
    ? links[links.length - 1]
    : links.filter((a) => $(a.hash.slice(1)).getBoundingClientRect().top < 130).pop();
  links.forEach((a) => {
    if (a === active) a.setAttribute('aria-current', 'location');
    else a.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', markSection, { passive: true });
markSection();
