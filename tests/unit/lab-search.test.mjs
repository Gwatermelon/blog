import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fitsDuration, locate, matchArticle, matchPreview, normalize, prosePassages, suggestTag, termsFor } from '../../assets/js/lab/query.js';

const entry = (values) => ({ title: '', tags: [], summary: '', body: '', ...values });

test('folds width, case and whitespace without discarding Chinese or punctuation', () => {
  assert.deepEqual(termsFor('  ＫＶ\tCache  KV   量化\nEAGLE-3  '), ['kv', 'cache', '量化', 'eagle-3']);
  assert.deepEqual(termsFor('\n  '), []);
  assert.equal(normalize(' FFN 与 KV_Cache  '), 'ffn 与 kv_cache');
});

test('short acronyms match next to Chinese, digits and punctuation but not inside English words', () => {
  for (const [term, text] of [['swa', 'swap'], ['ep', 'deepseek'], ['mla', 'formlayout'], ['sp', 'speedup']]) {
    assert.equal(locate(text, term), -1);
  }
  assert.equal(locate('了解swa窗口', 'swa'), 2);
  assert.equal(locate('fp8 / bf16', 'fp'), 0);
  assert.equal(locate('swap kv，swa!', 'swa'), 8);
  assert.equal(locate('mla,mla', 'mla', 1), 4);
  assert.equal(locate('mla,mla', 'mla', 7), -1);
  assert.equal(locate('transformer结构', 'transformer'), 0);
});

test('all requested terms must match and excerpts can locate a body-only hit', () => {
  const record = entry({ title: '量化方法', tags: ['awq'], summary: '如何保护重要通道', body: '比较两者的误差' });
  assert.equal(matchArticle(record, termsFor('awq 量化 激活')), null);
  assert.equal(matchArticle(record, termsFor('量化 AWQ 误差')).offset, record.body.indexOf('误差'));
  assert.equal(matchArticle(record, termsFor('重要通道')).offset, -1);
  assert.deepEqual(matchArticle(record, []), { score: 0, offset: -1 });
});

test('the title outranks tags, summary and repeated body references', () => {
  const terms = termsFor('RoPE');
  const cases = [
    { title: 'rope' }, { title: 'rope 旋转位置编码' }, { title: '详解 rope' },
    { tags: ['rope'], summary: '了解 rope' }, { tags: ['rope'] },
    { tags: ['about rope'], summary: '了解 rope' }, { tags: ['about rope'] },
    { summary: '了解 rope' }, { body: 'rope '.repeat(100) }
  ];
  const scores = cases.map(values => matchArticle(entry(values), terms).score);
  for (let i = 1; i < scores.length; i++) assert.ok(scores[i-1] > scores[i]);
  const phrase = termsFor('KV Cache');
  assert.ok(matchArticle(entry({ title: 'kv cache' }), phrase).score >
    matchArticle(entry({ title: 'kv 分组 cache' }), phrase).score);
});

test('previews prefer a complete sentence and leave a tag-only match visible', () => {
  const text = '上传梯度。$$ \\begin{matrix} X & Y \\\\ W & V \\end{matrix} $$\nRoPE 旋转位置编码。接着计算 $\\frac{X}{Y}$。';
  const record = entry({
    text, passages: prosePassages(text), body: normalize(text), tagNames: ['模型压缩'], tags: ['模型压缩'],
    description: '示例文章', summary: '示例文章'
  });
  const preview = query => {
    const terms = termsFor(query);
    return matchPreview(record, terms, matchArticle(record, terms).offset);
  };
  assert.deepEqual(preview('ＲｏＰＥ'), { snippet: 'RoPE 旋转位置编码。', source: '' });
  assert.deepEqual(preview('模型压缩'), { snippet: '示例文章', source: '标签 · 模型压缩' });
  assert.deepEqual(preview('模型压缩 RoPE'), { snippet: 'RoPE 旋转位置编码。', source: '标签 · 模型压缩' });
  assert.deepEqual(preview('\\frac'), { snippet: '示例文章', source: '另含 · \\frac' });
});

test('a tag explains the match before the text index arrives', () => {
  const record = entry({ tags: ['awq'], tagNames: ['AWQ'], description: '权重量化', summary: '权重量化' });
  assert.deepEqual(matchPreview(record, ['awq'], -1), { snippet: '权重量化', source: '标签 · AWQ' });
});

test('a correction needs an unambiguous tag or word and preserves digits', () => {
  const tags = ['Transformer', 'EAGLE-3', 'Speculative Decoding', 'Attention', 'MLA'];
  for (const miss of ['Tranformer', 'Trnasformer', 'Transforemr', 'Transformerz']) {
    assert.equal(suggestTag(miss, tags), 'Transformer');
  }
  assert.equal(suggestTag('Eagle3', tags), 'EAGLE-3');
  assert.equal(suggestTag('Specualtive', tags), 'Speculative');
  assert.equal(suggestTag('Eagle-2', tags), '');
  assert.equal(suggestTag('MAL', tags), '');
  assert.equal(suggestTag('abcdefgh', ['abcdefgi', 'abcdefgj']), '');
});

test('reading-time filters have no gap or overlap', () => {
  for (const minutes of [1, 5, 6, 10, 11, 120]) {
    const matches = ['short', 'medium', 'long'].filter(filter => fitsDuration(minutes, filter));
    assert.deepEqual(matches, [minutes <= 5 ? 'short' : minutes <= 10 ? 'medium' : 'long']);
    assert.equal(fitsDuration(minutes, ''), true);
  }
});
