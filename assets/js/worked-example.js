import { allocateSlots, attentionRow, binarySampling, medusaNodes } from './worked-example-math.js';

const decimal = n => Number(n.toFixed(3));
const pair = values => '(' + values.map(decimal).join(', ') + ')';

function drawAttention(figure, third) {
  const { probabilities, result, naive, scales } = attentionRow(third);
  const percents = probabilities.map(n => Number((n * 100).toFixed(1)) + '%');
  figure.querySelectorAll('.weight').forEach((bar, i) => {
    bar.querySelector('b').style.height = percents[i];
    bar.querySelector('strong').textContent = percents[i];
  });
  figure.querySelector('.weight-chart').setAttribute('aria-label', '位置 1 至 4 的概率依次为 ' + percents.join('、'));
  figure.querySelector('[data-result]').textContent = pair(result);
  figure.querySelector('[data-naive]').textContent = pair(naive);
  const note = scales[0] === scales[1] ? '两个块的最大值相同，直接相加也能得到正确结果。' :
    '先把第' + (scales[0] < 1 ? '一' : '二') + '块的分子和分母都乘以 ' + Math.min(...scales) + '，再相加。';
  figure.querySelector('[data-note]').textContent = note;
}

function drawCapacity(figure, factor) {
  const mode = figure.querySelector('[data-mode][aria-pressed=true]').dataset.mode;
  const { rows, capacity, used, dropped, free } = allocateSlots(mode, factor);
  const chart = figure.querySelector('.slot-chart');
  chart.replaceChildren();
  const describe = [];
  const cell = (text, className) => {
    const element = document.createElement('div');
    element.className = className;
    element.textContent = text;
    chart.append(element);
    return element;
  };
  cell('', 'slot-head');
  for (let i = 1; i <= 4; i++) cell('专家 ' + i, 'slot-head');
  rows.forEach((row, i) => {
    const label = rows.length === 1 ? '合并' : i === 0 ? 'A 组' : 'B 组';
    cell(label, 'slot-head');
    row.forEach((entry, column) => {
      const box = cell('', 'slot-box');
      for (const kind of ['used', 'free', 'dropped']) {
        for (let n = 0; n < entry[kind]; n++) {
          const slot = document.createElement('i');
          slot.className = 'slot ' + kind;
          box.append(slot);
        }
      }
      describe.push(label + '专家 ' + (column + 1) + ' 已用 ' + entry.used + '，空闲 ' + entry.free + '，溢出 ' + entry.dropped);
    });
  });
  chart.setAttribute('aria-label', describe.join('。'));
  for (const [key, value] of Object.entries({ used, free, dropped })) {
    figure.querySelector('[data-' + key + ']').textContent = value;
  }
  const quota = rows.length === 1 ? '合并后，每个专家共享 ' : '每组为每个专家预留 ';
  figure.querySelector('[data-note]').textContent =
    quota + capacity + ' 个位置，溢出率为 ' + (dropped / 16 * 100) + '%。';
}

function drawSampling(figure, value) {
  const { acceptedA, rejected, recoveredA, correctedA, naiveA } = binarySampling(value);
  const percent = n => decimal(n) + '%';
  figure.querySelector('[data-draft]').textContent = percent(value);
  figure.querySelector('input').setAttribute('aria-valuetext', percent(value));
  for (const [selector, total] of [['[data-corrected]', correctedA], ['[data-naive]', naiveA]]) {
    const row = figure.querySelector(selector);
    row.querySelector('b').textContent = percent(total);
    const [base, extra] = row.querySelectorAll('i');
    base.style.width = percent(acceptedA);
    extra.style.width = percent(total - acceptedA);
  }
  const reason = recoveredA ? '缺的都是 A，每次拒绝后都应补 A。' : '缺的都是 B，拒绝后不应再补 A。';
  figure.querySelector('[data-note]').textContent = rejected === 0 ?
    '两种分布相同，所有提议都能接受，无需补采。' :
    '直接接受 A 的概率为 ' + percent(acceptedA) + '，总拒绝率为 ' + percent(rejected) + '。' + reason;
}

function mountTree(figure) {
  const group = figure.querySelector('.tree-mask');
  const nodes = medusaNodes();
  const label = node => node.id + ' ' + node.word;
  const head = document.createElement('div');
  head.setAttribute('aria-hidden', 'true');
  for (const item of ['行 / 列', ...nodes.map(node => node.id)]) {
    const span = document.createElement('span');
    span.textContent = item;
    head.append(span);
  }
  group.append(head);
  function select(node) {
    const path = node.visible.map(i => label(nodes[i - 1]));
    const columns = node.visible.join('、');
    for (const item of nodes) {
      head.children[item.id].classList.toggle('in-path', node.visible.includes(item.id));
      group.children[item.id].setAttribute('aria-pressed', String(item === node));
    }
    figure.querySelector('[data-path-label]').textContent = ['前缀', ...path].join(' → ');
    const other = nodes[node.visible[0] === 1 ? 1 : 0];
    figure.querySelector('[data-note]').textContent = '第 ' + node.id + ' 行只读第 ' + columns +
      ' 列。第 ' + other.id + ' 列的 ' + other.word + ' 属于另一条分支。';
  }
  for (const node of nodes) {
    const row = document.createElement('button');
    row.type = 'button';
    const spoken = label(node) + (node.word === "'" ? '（撇号）' : '');
    row.setAttribute('aria-label', spoken + '，可见列 ' + node.visible.join('、'));
    const name = document.createElement('span');
    name.textContent = label(node);
    row.append(name);
    for (const column of nodes) {
      const cell = document.createElement('i');
      if (node.visible.includes(column.id)) cell.className = 'in-path';
      row.append(cell);
    }
    row.addEventListener('click', () => select(node));
    group.append(row);
  }
  select(nodes[2]);
}

for (const figure of document.querySelectorAll('[data-example]')) {
  if (figure.dataset.example === 'tree') {
    mountTree(figure);
    figure.hidden = false;
    continue;
  }
  const slider = figure.querySelector('input[type="range"]');
  function render() {
    if (slider) {
      for (const button of figure.querySelectorAll('[data-value]')) {
        button.setAttribute('aria-pressed', String(button.dataset.value === slider.value));
      }
      drawSampling(figure, slider.valueAsNumber);
      return;
    }
    const value = Number(figure.querySelector('[data-value][aria-pressed=true]').dataset.value);
    if (figure.dataset.example === 'attention') drawAttention(figure, value);
    else drawCapacity(figure, value);
  }
  slider?.addEventListener('input', render);
  figure.addEventListener('click', event => {
    const pressed = event.target.closest('button');
    if (!pressed) return;
    if (slider) {
      slider.value = pressed.dataset.value;
      render();
      return;
    }
    for (const button of pressed.parentElement.querySelectorAll('button')) {
      button.setAttribute('aria-pressed', String(button === pressed));
    }
    render();
  });
  render();
  figure.hidden = false;
}
