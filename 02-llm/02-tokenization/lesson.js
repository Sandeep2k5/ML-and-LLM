/* 02-llm / 02 — Tokenization (BPE)
   How text becomes integer ids. Byte-pair encoding is run for real, in this file,
   on a tiny corpus built from the course's toy words, so every pair count and every
   merge on the stage is computed rather than typed. Real-tokenizer ids (cl100k_base)
   were produced with the gpt-tokenizer package and pasted in. */

(function () {
  'use strict';

  var S = LV.S;

  /* ---------------- the shared toy vocabulary ---------------- */
  var VOCAB = ['<eos>', 'the', 'cat', 'sat', 'on', 'mat', 'dog', 'ran'];

  /* ---------------- a real BPE run on a tiny corpus ---------------- */
  var CORPUS = 'the cat sat on the mat the dog sat on the mat the cat ran';
  var WORDS = [], COUNT = {};
  CORPUS.split(' ').forEach(function (w) { if (!(w in COUNT)) { COUNT[w] = 0; WORDS.push(w); } COUNT[w]++; });
  var N_MERGES = 7;

  /* a segmentation is, per word, a list of {s: startChar, t: text} */
  function charSeg(w) { return w.split('').map(function (c, i) { return { s: i, t: c }; }); }
  function pairCounts(seg) {
    var cnt = {}, order = [];
    seg.forEach(function (pcs, wi) {
      for (var i = 0; i < pcs.length - 1; i++) {
        var k = pcs[i].t + '+' + pcs[i + 1].t;
        if (!(k in cnt)) { cnt[k] = 0; order.push(k); }
        cnt[k] += COUNT[WORDS[wi]];
      }
    });
    return order.map(function (k) { var ab = k.split('+'); return { a: ab[0], b: ab[1], n: cnt[k] }; });
  }
  function best(pairs) { var b = pairs[0]; pairs.forEach(function (p) { if (p.n > b.n) b = p; }); return b; }
  function applyMerge(pcs, a, b) {
    var out = [];
    for (var i = 0; i < pcs.length; i++) {
      if (i < pcs.length - 1 && pcs[i].t === a && pcs[i + 1].t === b) { out.push({ s: pcs[i].s, t: a + b, fresh: true }); i++; }
      else out.push({ s: pcs[i].s, t: pcs[i].t });
    }
    return out;
  }
  var STATES = [WORDS.map(charSeg)], PAIRS = [], MERGES = [];
  for (var m = 0; m < N_MERGES; m++) {
    var pc = pairCounts(STATES[m]);
    var bp = best(pc);
    PAIRS.push(pc);
    MERGES.push(bp);
    STATES.push(STATES[m].map(function (pcs) { return applyMerge(pcs, bp.a, bp.b); }));
  }
  PAIRS.push(pairCounts(STATES[N_MERGES]));          /* what is left after the last merge */

  var BASE = [];
  CORPUS.replace(/ /g, '').split('').forEach(function (c) { if (BASE.indexOf(c) < 0) BASE.push(c); });
  var TOY_VOCAB = BASE.concat(MERGES.map(function (mm) { return mm.a + mm.b; }));

  /* encode one word with the learned merges, applied in training order */
  function encodeWordSteps(w) {
    var pcs = charSeg(w), steps = [{ pcs: pcs, merge: null }];
    MERGES.forEach(function (mm, i) {
      var nx = applyMerge(pcs, mm.a, mm.b);
      if (nx.length !== pcs.length) { steps.push({ pcs: nx, merge: i }); pcs = nx; }
    });
    return steps;
  }
  function encodeText(txt) {
    var out = [];
    txt.toLowerCase().split(/\s+/).filter(Boolean).forEach(function (w) {
      var st = encodeWordSteps(w);
      st[st.length - 1].pcs.forEach(function (p) { out.push({ t: p.t, id: TOY_VOCAB.indexOf(p.t) }); });
    });
    return out;
  }

  /* ---------------- layout helpers ---------------- */
  function title(t) {
    return S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, cls: 'center' });
  }
  function note(t, y, w) {
    return S.text({ key: 'note', x: 500, y: y || 540, anchor: 'top', w: w || 860, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function rowTokens(prefix, list, y, opts) {
    opts = opts || {};
    var gap = opts.gap == null ? 8 : opts.gap, size = opts.size || 15, cw = opts.cw || (size * 0.62);
    var widths = list.map(function (it) { var t = typeof it === 'string' ? it : it.t; return Math.max(opts.minW || 30, t.length * cw + 22); });
    var total = widths.reduce(function (a, b) { return a + b; }, 0) + gap * (list.length - 1);
    var x = opts.left != null ? opts.left : (opts.cx == null ? 500 : opts.cx) - total / 2, out = [];
    list.forEach(function (it, i) {
      var t = typeof it === 'string' ? it : it.t;
      var p = { key: prefix + i, x: x, y: y, w: widths[i], h: Math.ceil(size * 1.3) + 10, text: t, size: size, tone: (it.tone) || opts.tone || 'accent', delay: opts.stagger ? i * opts.stagger : undefined };
      if (typeof it === 'object' && it.sub != null) p.sub = it.sub;
      if (opts.from) p.from = opts.from;
      if (it.glow) p.glow = true;
      if (it.dim) p.dim = true;
      out.push(S.token(p));
      x += widths[i] + gap;
    });
    return out;
  }

  /* the BPE workbench: words on the left, pair counts top right, merge list bottom right */
  var WX0 = 120, CW = 36, WY0 = 112, WDY = 52;
  function wordsArea(state, opts) {
    opts = opts || {};
    var seg = state === 'whole' ? WORDS.map(function (w) { return [{ s: 0, t: w }]; }) : STATES[state];
    var out = [S.region({ key: 'wreg', x: 30, y: 82, w: 400, h: 386, title: 'training words (× how often)', tone: 'accent' })];
    seg.forEach(function (pcs, wi) {
      var y = WY0 + wi * WDY;
      out.push(S.text({ key: 'cnt' + wi, x: 62, y: y + 17, anchor: 'center', text: '×' + COUNT[WORDS[wi]], size: 14, bold: true, tone: 'muted', mono: true }));
      pcs.forEach(function (p) {
        var merged = p.t.length > 1 && state !== 'whole';
        var hot = opts.hot && p.fresh;
        out.push(S.token({
          key: 'w' + wi + '_' + p.s, x: WX0 + p.s * CW, y: y, w: p.t.length * CW - 6, h: 34, text: p.t, size: 16,
          tone: hot ? 'orange' : (merged ? 'purple' : (state === 'whole' ? 'accent' : 'neutral')), glow: hot
        }));
      });
    });
    return out;
  }
  function pairBars(stateIdx, hlBest, tone) {
    var pc = PAIRS[stateIdx].slice().sort(function (a, b) { return b.n - a.n; }).slice(0, 6);
    var bi = hlBest ? 0 : null;
    return S.bars({
      key: 'pc', x: 480, y: 86, w: 480, h: 160, values: pc.map(function (p) { return p.n; }),
      labels: pc.map(function (p) { return p.a + '+' + p.b; }), max: 6, digits: 0, tone: tone || 'neutral', hl: bi,
      label: 'adjacent pair counts (top 6)'
    });
  }
  function mergeList(k, hot) {
    var out = [S.region({ key: 'mreg', x: 470, y: 318, w: 500, h: 220, title: 'merge rules learned, in order', tone: 'purple' })];
    for (var i = 0; i < k; i++) {
      var mm = MERGES[i], col = i < 4 ? 0 : 1, row = i < 4 ? i : i - 4;
      out.push(S.token({ key: 'mr' + i, x: 490 + col * 240, y: 342 + row * 46, w: 220, h: 34, size: 14, tone: hot === i ? 'orange' : 'purple', glow: hot === i,
        text: (i + 1) + '.  ' + mm.a + ' + ' + mm.b + ' → ' + mm.a + mm.b, from: hot === i ? 'pc.bar[0]' : undefined }));
    }
    return out;
  }
  function vocabLine(k) {
    return S.text({ key: 'vl', x: 230, y: 482, anchor: 'top', text: 'vocabulary: ' + BASE.length + ' characters + ' + k + ' merges = ' + (BASE.length + k) + ' tokens',
      size: 14, bold: true, tone: 'purple', cls: 'center' });
  }
  function mergeStep(k) {           /* k = 1-based merge number */
    var mm = MERGES[k - 1];
    return [title('Merge ' + k + ':  ' + mm.a + ' + ' + mm.b + '  →  ' + mm.a + mm.b + '   (' + mm.n + ' times)'), wordsArea(k, { hot: true }), pairBars(k - 1, true, 'neutral'), mergeList(k, k - 1), vocabLine(k)];
  }
  function wordsUsing(a, b, st) {
    var hits = [];
    STATES[st].forEach(function (pcs, wi) {
      for (var i = 0; i < pcs.length - 1; i++) if (pcs[i].t === a && pcs[i + 1].t === b) { hits.push(WORDS[wi] + ' ×' + COUNT[WORDS[wi]]); break; }
    });
    return hits.join(', ');
  }

  /* encoding a new word, shown as a column of rows */
  function encodeShow(word, upto) {
    var st = encodeWordSteps(word), out = [];
    st.forEach(function (s, r) {
      if (r > upto) return;
      var y = 140 + r * 92;
      var label = r === 0 ? 'split into characters' : 'apply rule ' + (s.merge + 1) + ':  ' + MERGES[s.merge].a + ' + ' + MERGES[s.merge].b;
      out.push(S.text({ key: 'el' + r, x: 440, y: y + 17, anchor: 'right', text: label, size: 14, bold: r > 0, tone: r > 0 ? 'orange' : 'muted' }));
      s.pcs.forEach(function (p) {
        out.push(S.token({ key: 'e' + r + '_' + p.s, x: 470 + p.s * CW, y: y, w: p.t.length * CW - 6, h: 34, text: p.t, size: 16,
          tone: p.fresh && r > 0 ? 'orange' : (p.t.length > 1 ? 'purple' : 'neutral'), glow: !!(p.fresh && r > 0), from: r > 0 ? ('e' + (r - 1) + '_' + p.s) : undefined }));
      });
    });
    var last = st[st.length - 1].pcs;
    if (upto >= st.length - 1) {
      out.push(S.text({ key: 'eres', x: 500, y: 140 + st.length * 92, anchor: 'top', cls: 'center', size: 15, bold: true, tone: 'green',
        text: '"' + word + '" → ' + last.map(function (p) { return '[' + p.t + ']'; }).join(' ') + '  →  ids ' + JSON.stringify(last.map(function (p) { return TOY_VOCAB.indexOf(p.t); })) }));
    }
    return out;
  }

  var CL = {   /* real cl100k_base results, from gpt-tokenizer */
    sent: { toks: ['the', ' cat', ' sat', ' on', ' the'], ids: [1820, 8415, 7731, 389, 279] }
  };
  function vis(t) { return t.replace(/ /g, '␣'); }

  LV.create({
    glossary: {
      'token': 'The unit of text a model reads and writes: a whole word, a piece of a word, a punctuation mark, or a single byte.',
      'tokenizer': 'The program that turns text into a list of token ids (encode) and back again (decode).',
      'vocabulary': 'The fixed list of every token the tokenizer can produce, each with an integer id.',
      'token id': 'The integer that names a token, i.e. its position in the vocabulary.',
      'out-of-vocabulary': 'A word the tokenizer has no entry for. Word-level tokenizers can only replace it with <unk>.',
      'subword': 'A token that is a piece of a word, like "token" + "ization". Frequent words stay whole; rare ones are built from pieces.',
      'BPE': 'Byte-Pair Encoding: start from single characters (or bytes) and repeatedly merge the most frequent adjacent pair into a new token.',
      'merge rule': 'One learned BPE step, "a + b → ab". The tokenizer is the starting alphabet plus the ordered list of merge rules.',
      'corpus': 'The body of training text the tokenizer (or the model) learns from.',
      'pre-tokenization': 'Splitting text into rough chunks (usually at spaces and punctuation) before BPE runs, so merges never cross a word boundary.',
      'byte-level BPE': 'BPE that starts from the 256 possible byte values instead of characters, so any text at all can be encoded.',
      'UTF-8': 'The standard way to store text as bytes. English letters take 1 byte; other scripts and emoji take 2 to 4.',
      'special token': 'A reserved token such as <eos> that marks structure (end of text, start of a chat turn) and never comes from ordinary text.',
      'encode': 'Text → list of token ids.',
      'decode': 'List of token ids → text.'
    },

    steps: [
      /* ================= 1. Why tokens? ================= */
      {
        chapter: 'Why tokens?',
        title: 'A model can only read numbers',
        text: '<p>On the stage is the sentence from lesson 1, as <span class="c-accent">plain text</span>. A neural network cannot take text directly: every layer inside it is matrix multiplication, and you cannot multiply the letter "c".</p>' +
          '<p>So the first job is to cut the text into pieces called <span class="term">token</span>s and give each piece an integer, its <span class="term">token id</span>. The program that does this is the <span class="term">tokenizer</span>.</p>' +
          '<p>The whole question of this lesson is <b>where to make the cuts</b>. There are three obvious options, and the first two both fail.</p>',
        scene: function () {
          return [
            title('Text has to become integers'),
            S.token({ key: 'raw', x: 500, y: 190, anchor: 'center', text: '"the cat sat on the"', size: 20, tone: 'accent' }),
            S.box({ key: 'tok', x: 500, y: 310, anchor: 'center', w: 220, h: 60, text: 'tokenizer', tone: 'neutral', bold: true, size: 17 }),
            S.token({ key: 'ids', x: 500, y: 430, anchor: 'center', text: '[ ?, ?, ?, … ]', size: 20, tone: 'purple', pulse: true }),
            S.arrow({ key: 'a1', from: 'raw', to: 'tok', tone: 'accent' }),
            S.arrow({ key: 'a2', from: 'tok', to: 'ids', tone: 'purple' }),
            note('Where should the cuts go: between words, between letters, or somewhere in between?', 500, 700)
          ];
        }
      },
      {
        chapter: 'Why tokens?',
        title: 'Option 1: one token per word',
        text: '<p>The obvious choice: cut at spaces and give every word an id. Our sentence becomes 5 tokens.</p>' +
          '<p>The trouble starts with words that are not in the list. Our 8-word vocabulary has "cat" but not "cats", and certainly not "catnap". Those become <code>&lt;unk&gt;</code> ("unknown"), and the model learns nothing about them. That is the <span class="term">out-of-vocabulary</span> problem.</p>' +
          '<p>Making the list bigger does not fix it: English alone has hundreds of thousands of word forms, plus names, typos, code and every other language. The list can never be complete.</p>',
        scene: function () {
          return [
            title('Word-level: short, but brittle'),
            rowTokens('wa', ['the', 'cat', 'sat', 'on', 'the'], 130, { size: 17 }),
            S.text({ key: 'wal', x: 500, y: 188, anchor: 'top', text: '5 tokens, all in the vocabulary', size: 14, tone: 'green', bold: true, cls: 'center' }),
            S.token({ key: 'raw2', x: 500, y: 280, anchor: 'center', text: '"the cats napped"', size: 17, tone: 'accent' }),
            rowTokens('wb', [{ t: 'the', tone: 'accent' }, { t: '<unk>', tone: 'red' }, { t: '<unk>', tone: 'red' }], 340, { size: 17 }),
            S.arrow({ key: 'wba', from: 'raw2', to: 'wb1', tone: 'muted' }),
            S.text({ key: 'wbl', x: 500, y: 398, anchor: 'top', text: '"cats" and "napped" are not in the list, so their meaning is lost', size: 14, tone: 'red', bold: true, cls: 'center' }),
            note('Every unseen word (a plural, a name, a typo) collapses into the same useless <unk> token.', 480, 720)
          ];
        }
      },
      {
        chapter: 'Why tokens?',
        title: 'Option 2: one token per character',
        text: '<p>The opposite extreme: one token per character. Now nothing is ever unknown, and the vocabulary is tiny: a few dozen letters, digits and symbols.</p>' +
          '<p>The price is length. "the cat sat on the" is <b>18</b> characters (counting spaces) instead of 5 words, so the model has to process 18 positions to read 5 words. Lesson 5 shows that attention compares every position with every other one, so 3.6× more tokens means about 13× more comparisons.</p>' +
          '<p>Single letters also carry almost no meaning on their own, so the model has to spend its early layers just reassembling words.</p>',
        scene: function () {
          var chars = 'the cat sat on the'.split('').map(function (c) { return { t: c === ' ' ? '␣' : c, tone: c === ' ' ? 'muted' : 'accent' }; });
          return [
            title('Character-level: robust, but long'),
            rowTokens('wa', ['the', 'cat', 'sat', 'on', 'the'], 130, { size: 17 }),
            S.text({ key: 'wal', x: 500, y: 188, anchor: 'top', text: 'word-level: 5 tokens', size: 14, tone: 'muted', bold: true, cls: 'center' }),
            rowTokens('ch', chars, 280, { size: 16, gap: 6, minW: 40, stagger: 30 }),
            S.text({ key: 'chl', x: 500, y: 336, anchor: 'top', text: 'character-level: ' + 'the cat sat on the'.length + ' tokens (␣ = space)', size: 14, tone: 'orange', bold: true, cls: 'center' }),
            S.box({ key: 'cmp', x: 500, y: 430, anchor: 'center', w: 520, h: 64, mono: true, size: 15, tone: 'orange',
              text: 'attention work ∝ length²\n5² = 25     vs     18² = 324' }),
            note('Short sequences need a big vocabulary. A small vocabulary means long sequences. Neither extreme is good.', 500, 720)
          ];
        }
      },
      {
        chapter: 'Why tokens?',
        title: 'Option 3: subwords, the middle ground',
        text: '<p>Every modern LLM takes the middle road: <span class="term">subword</span> tokens. Common words get a token of their own; rare words are built from a few common pieces.</p>' +
          '<p>These are real splits from <code>cl100k_base</code>, the tokenizer behind GPT-4. "tokenization" is not one token, but it is just <code>token</code> + <code>ization</code>, two pieces the model has seen countless times. A brand-new word still gets a sensible spelling in familiar parts, so nothing is ever <code>&lt;unk&gt;</code>.</p>' +
          '<div class="note key">Frequent things get short codes, rare things get spelled out. That is the same idea as Morse code giving "E" a single dot.</div>',
        scene: function () {
          return [
            title('Subword tokens: real GPT-4 splits'),
            S.text({ key: 'sw0', x: 160, y: 120, anchor: 'right', text: '"tokenization"', size: 15, mono: true, tone: 'muted' }),
            rowTokens('s0', [{ t: 'token', tone: 'purple' }, { t: 'ization', tone: 'purple' }], 104, { left: 180, size: 16 }),
            S.text({ key: 'sw1', x: 160, y: 190, anchor: 'right', text: '"unbelievable"', size: 15, mono: true, tone: 'muted' }),
            rowTokens('s1', [{ t: 'un', tone: 'purple' }, { t: 'belie', tone: 'purple' }, { t: 'vable', tone: 'purple' }], 174, { left: 180, size: 16 }),
            S.text({ key: 'sw2', x: 160, y: 260, anchor: 'right', text: '"strawberry"', size: 15, mono: true, tone: 'muted' }),
            rowTokens('s2', [{ t: 'str', tone: 'purple' }, { t: 'aw', tone: 'purple' }, { t: 'berry', tone: 'purple' }], 244, { left: 180, size: 16 }),
            S.text({ key: 'sw3', x: 160, y: 330, anchor: 'right', text: '"the cat sat"', size: 15, mono: true, tone: 'muted' }),
            rowTokens('s3', [{ t: 'the', tone: 'purple' }, { t: '␣cat', tone: 'purple' }, { t: '␣sat', tone: 'purple' }], 314, { left: 180, size: 16 }),
            S.matrix({ key: 'tbl', x: 590, y: 130, data: [['huge', 'short'], ['~100', 'long'], ['50k–200k', 'short']], cell: 110, cellH: 40, gap: 4, tone: 'neutral', label: 'the trade-off',
              rowLabels: ['words', 'chars', 'subwords'], rowLabelW: 90, colLabels: ['vocab size', 'text length'], hl: { rows: [2], tone: 'green' }, bracket: false }),
            S.text({ key: 'tbln', x: 765, y: 330, anchor: 'top', cls: 'center', size: 14, tone: 'green', bold: true, text: 'subwords: short texts and never <unk>' }),
            note('The common words in the last row each come out as one token. Only rarer words get split.', 430, 700)
          ];
        }
      },

      /* ================= 2. Encode and decode ================= */
      {
        chapter: 'Encode & decode',
        title: 'Encoding: look up each token’s id',
        text: '<p>Back to the course’s toy <span class="term">vocabulary</span> from lesson 1: 8 tokens with ids 0 to 7.</p>' +
          '<p>To <span class="term">encode</span> "the cat sat on the", find each token in the table and write down its id: <code>[1, 2, 3, 4, 1]</code>, shape <code>(5,)</code>.</p>' +
          '<p>Both copies of "the" get id 1. An id identifies <i>which</i> token it is, never <i>where</i> it is. Position is added later (lesson 4).</p>',
        code: 'vocab = ["<eos>", "the", "cat", "sat", "on", "mat", "dog", "ran"]\ntok_to_id = {t: i for i, t in enumerate(vocab)}\nids = [tok_to_id[t] for t in "the cat sat on the".split()]\nprint(ids)   # [1, 2, 3, 4, 1]',
        scene: function () {
          var list = [title('encode: tokens → ids')];
          VOCAB.forEach(function (w, i) {
            var used = [1, 2, 3, 4].indexOf(i) >= 0;
            list.push(S.token({ key: 'vt' + i, x: 100 + i * 115, y: 120, anchor: 'center', w: 90, h: 32, text: w, size: 14, tone: used ? 'orange' : 'neutral', dim: !used, sub: 'id ' + i }));
          });
          list.push(S.region({ key: 'vreg', x: 36, y: 90, w: 928, h: 84, title: 'toy vocabulary (8 tokens)', tone: 'neutral' }));
          ['the', 'cat', 'sat', 'on', 'the'].forEach(function (w, i) {
            list.push(S.token({ key: 'st' + i, x: 260 + i * 120, y: 270, anchor: 'center', w: 80, h: 34, text: w, size: 16, tone: 'accent' }));
          });
          list.push(S.vector({ key: 'ids', x: 500, y: 350, anchor: 'top', values: [1, 2, 3, 4, 1], cell: 80, cellH: 40, gap: 40, tone: 'purple', label: 'token ids', showShape: '(5,)', cellFrom: 'vreg' }));
          for (var i = 0; i < 5; i++) list.push(S.arrow({ key: 'sa' + i, from: 'st' + i + '@bottom', to: 'ids[' + i + ']@top', tone: 'muted', gap: 4 }));
          list.push(note('Encoding is a dictionary lookup. The hard part is deciding what the tokens should be, which is what BPE is for.', 480, 720));
          return list;
        }
      },
      {
        chapter: 'Encode & decode',
        title: 'Decoding: ids back to text',
        text: '<p><span class="term">decode</span> is the reverse: replace each id with its token and join them up. When the model generates id 5, decoding turns it into "mat".</p>' +
          '<p><code>[1, 2, 3, 4, 1, 5]</code> → "the cat sat on the mat". The round trip is exact: decode(encode(text)) gives back the original text.</p>' +
          '<div class="note warn">The model never sees letters at all. It sees <code>[1, 2, 3, 4, 1]</code> and outputs probabilities over ids. Any letters you see are produced by the tokenizer, outside the model.</div>',
        scene: function () {
          var list = [title('decode: ids → tokens → text')];
          VOCAB.forEach(function (w, i) {
            var used = [1, 2, 3, 4, 5].indexOf(i) >= 0;
            list.push(S.token({ key: 'vt' + i, x: 100 + i * 115, y: 120, anchor: 'center', w: 90, h: 32, text: w, size: 14, tone: i === 5 ? 'green' : (used ? 'orange' : 'neutral'), dim: !used, sub: 'id ' + i }));
          });
          list.push(S.region({ key: 'vreg', x: 36, y: 90, w: 928, h: 84, title: 'toy vocabulary (8 tokens)', tone: 'neutral' }));
          list.push(S.vector({ key: 'ids', x: 500, y: 220, anchor: 'top', values: [1, 2, 3, 4, 1, 5], cell: 70, cellH: 40, gap: 30, tone: 'purple', label: 'ids', showShape: '(6,)',
            hl: { cells: [[0, 5]], tone: 'green' } }));
          ['the', 'cat', 'sat', 'on', 'the', 'mat'].forEach(function (w, i) {
            list.push(S.token({ key: 'st' + i, x: 250 + i * 100, y: 380, anchor: 'center', w: 76, h: 34, text: w, size: 16, tone: i === 5 ? 'green' : 'accent', from: 'ids[' + i + ']', delay: i * 70 }));
            list.push(S.arrow({ key: 'sa' + i, from: 'ids[' + i + ']@bottom', to: 'st' + i + '@top', tone: 'muted', gap: 4 }));
          });
          list.push(S.token({ key: 'raw', x: 500, y: 470, anchor: 'center', text: '"the cat sat on the mat"', size: 17, tone: 'green' }));
          return list;
        }
      },
      {
        chapter: 'Encode & decode',
        title: 'Special tokens are not text',
        text: '<p>Id 0, <code>&lt;eos&gt;</code>, is a <span class="term">special token</span>. No ordinary text encodes to it; the tokenizer adds it on purpose to mark structure. In lesson 1 it was how the model said "I am finished".</p>' +
          '<p>Real tokenizers reserve a handful of these: end-of-text, start and end of each chat turn, sometimes padding. The chat template in lesson 1 was built from them.</p>' +
          '<div class="note">If a user types the literal characters "&lt;eos&gt;", a real tokenizer encodes them as ordinary pieces (&lt;, eos, &gt;), never as the special id. Otherwise anyone could end the model’s turn for it.</div>',
        scene: function () {
          var list = [title('Special tokens mark structure')];
          VOCAB.forEach(function (w, i) {
            list.push(S.token({ key: 'vt' + i, x: 100 + i * 115, y: 120, anchor: 'center', w: 90, h: 32, text: w, size: 14, tone: i === 0 ? 'orange' : 'neutral', glow: i === 0, dim: i !== 0, sub: 'id ' + i }));
          });
          list.push(S.region({ key: 'vreg', x: 36, y: 90, w: 928, h: 84, title: 'toy vocabulary (8 tokens)', tone: 'neutral' }));
          list.push(S.vector({ key: 'ids', x: 500, y: 240, anchor: 'top', values: [1, 2, 3, 4, 1, 5, 0], cell: 70, cellH: 40, gap: 20, tone: 'purple', label: 'a complete training example', showShape: '(7,)',
            hl: { cells: [[0, 6]], tone: 'orange' } }));
          list.push(S.text({ key: 'eosl', x: 500, y: 340, anchor: 'top', cls: 'center', size: 14, tone: 'orange', bold: true, text: 'the 0 at the end is <eos>: "the document stops here"' }));
          list.push(S.box({ key: 'chat', x: 500, y: 440, anchor: 'center', w: 640, h: 56, mono: true, size: 14, tone: 'neutral', label: 'real special tokens look like this',
            text: '<|endoftext|>   <|im_start|>   <|im_end|>' }));
          return list;
        }
      },
      {
        chapter: 'Encode & decode',
        title: 'Where a fixed word list breaks',
        text: '<p>Now try to encode "the cats ran". "cats" is not in our 8-token list, so a word-level lookup fails.</p>' +
          '<p>We want a vocabulary that is <b>learned from data</b>: one where "cats" can be built as <code>cat</code> + <code>s</code> because both pieces are in the list. Byte-pair encoding (<span class="term">BPE</span>) builds exactly that kind of vocabulary, one merge at a time.</p>' +
          '<p>The next chapter runs BPE for real on a tiny training text.</p>',
        scene: function () {
          return [
            title('"cats" has no id'),
            rowTokens('fx', [{ t: 'the', tone: 'accent', sub: 'id 1' }, { t: 'cats', tone: 'red', sub: 'id ?' }, { t: 'ran', tone: 'accent', sub: 'id 7' }], 170, { size: 18 }),
            S.text({ key: 'fxl', x: 500, y: 250, anchor: 'top', cls: 'center', size: 15, tone: 'red', bold: true, text: 'lookup fails: "cats" is not one of the 8 entries' }),
            rowTokens('fy', [{ t: 'the', tone: 'purple' }, { t: 'cat', tone: 'purple' }, { t: 's', tone: 'purple' }, { t: 'ran', tone: 'purple' }], 340, { size: 18 }),
            S.text({ key: 'fyl', x: 500, y: 400, anchor: 'top', cls: 'center', size: 15, tone: 'green', bold: true, text: 'what we want: build it from pieces that are in the vocabulary' }),
            S.arrow({ key: 'fxa', from: 'fx1@bottom', to: 'fy1@top', tone: 'orange', dashed: true, gap: 30 })
          ];
        }
      },

      /* ================= 3. Building BPE ================= */
      {
        chapter: 'Building BPE',
        title: 'Start with a training corpus',
        text: '<p>A BPE tokenizer is <i>trained</i>, like a model but far more simply. It needs a <span class="term">corpus</span> of text. Ours is 14 words built from the course vocabulary:</p>' +
          '<p><code>' + CORPUS + '</code></p>' +
          '<p>First the text is split at spaces (<span class="term">pre-tokenization</span>) and identical words are counted: "the" appears ' + COUNT.the + ' times, "cat", "sat", "on" and "mat" twice each, "dog" and "ran" once. Merges will never cross a space, so each word can be handled on its own.</p>',
        scene: function () {
          return [
            title('The corpus, as 7 distinct words with counts'),
            wordsArea('whole'),
            S.box({ key: 'corp', x: 750, y: 275, anchor: 'center', w: 400, h: 110, tone: 'accent', size: 15, mono: true, label: 'corpus.txt (14 words)',
              text: 'the cat sat on the mat\nthe dog sat on the mat\nthe cat ran' }),
            S.arrow({ key: 'cpa', from: 'corp@left', to: 'wreg@right', tone: 'accent', label: 'split + count', labelDy: -14 }),
            S.text({ key: 'note', x: 750, y: 380, anchor: 'top', w: 440, cls: 'wrap center neutraltext', size: 14, text: 'Counting first is just an efficiency trick: "the" × 5 is processed once, then weighted by 5.' })
          ];
        }
      },
      {
        chapter: 'Building BPE',
        title: 'Split every word into characters',
        text: '<p>Every word is broken into single characters. These <span class="c-muted">grey</span> pieces are the starting vocabulary: the ' + BASE.length + ' distinct characters in the corpus, <code>' + BASE.join(' ') + '</code>.</p>' +
          '<p>At this point the tokenizer is a pure character-level tokenizer: it can spell anything made of these letters, but every word is long.</p>' +
          '<p>From here BPE does one thing over and over: find the most common pair of neighbouring pieces and glue it into a new token.</p>',
        scene: function () {
          return [
            title('Start: ' + BASE.length + ' single characters'),
            wordsArea(0),
            S.box({ key: 'basev', x: 700, y: 200, anchor: 'center', w: 460, h: 110, tone: 'neutral', size: 17, mono: true, label: 'starting vocabulary (' + BASE.length + ' tokens)',
              text: BASE.slice(0, 6).join('  ') + '\n' + BASE.slice(6).join('  ') }),
            vocabLine(0)
          ];
        }
      },
      {
        chapter: 'Building BPE',
        title: 'Count every adjacent pair',
        text: '<p>Now count every pair of neighbouring pieces, weighted by how often the word occurs. "a+t" appears inside cat (×2), sat (×2) and mat (×2), so its count is 2 + 2 + 2 = <b>' + PAIRS[0].filter(function (p) { return p.a === 'a' && p.b === 't'; })[0].n + '</b>.</p>' +
          '<p>"t+h" and "h+e" both come only from "the", which occurs 5 times, so each scores 5.</p>' +
          '<p>The <span class="c-orange">highlighted</span> bar is the winner: the most frequent pair in the whole corpus. When two pairs tie, the one seen first wins. Any fixed rule works, as long as training and encoding agree.</p>',
        scene: function () {
          return [
            title('Pair counts over the whole corpus'),
            wordsArea(0),
            pairBars(0, true, 'neutral'),
            vocabLine(0)
          ];
        }
      },
      {
        chapter: 'Building BPE',
        title: 'Merge 1: a + t → at',
        text: '<p>The winning pair, <code>' + MERGES[0].a + ' + ' + MERGES[0].b + '</code> (count ' + MERGES[0].n + '), becomes a new token <span class="c-orange">at</span>. Everywhere those two pieces sit side by side, they are glued into one, in ' + wordsUsing(MERGES[0].a, MERGES[0].b, 0) + '.</p>' +
          '<p>The rule is written into the <span class="c-purple">merge list</span> as rule 1. The vocabulary grows from ' + BASE.length + ' to ' + (BASE.length + 1) + ' tokens. Note that "a" and "t" stay in the vocabulary too: "ran" still needs "a" on its own.</p>' +
          '<p>Each such rule is a <span class="term">merge rule</span>.</p>',
        scene: function () { return mergeStep(1); }
      },
      {
        chapter: 'Building BPE',
        title: 'Merge 2: t + h → th',
        text: '<p>Recount with the new pieces. "a+t" has gone, because it is now a single piece. "c+at", "s+at" and "m+at" have appeared at 2 each.</p>' +
          '<p>The top pair is now <code>t + h</code> with ' + MERGES[1].n + ' (tied with h + e, and t + h was seen first). It merges into <span class="c-orange">th</span>, only inside "the".</p>',
        scene: function () { return mergeStep(2); }
      },
      {
        chapter: 'Building BPE',
        title: 'Merge 3: th + e → the',
        text: '<p>Merges can build on earlier merges. The pair is now <code>th + e</code>, count ' + MERGES[2].n + ', so "the" becomes a single token.</p>' +
          '<p>This is how frequent whole words end up as one token: they are merged piece by piece until nothing is left to merge. The most frequent word in the corpus is fully assembled after just three rules.</p>',
        scene: function () { return mergeStep(3); }
      },
      {
        chapter: 'Building BPE',
        title: 'Merge 4: c + at → cat',
        text: '<p>Four pairs are now tied at 2: <code>c+at</code>, <code>s+at</code>, <code>o+n</code> and <code>m+at</code>. The tie rule picks <code>c + at</code>, the first one seen, and "cat" becomes a token.</p>' +
          '<p>Notice that <span class="c-purple">at</span> was used as a building block. Shared endings like "-at" or "-ing" get merged early because many words contribute to their count. Then whole words are built from them.</p>',
        scene: function () { return mergeStep(4); }
      },
      {
        chapter: 'Building BPE',
        title: 'Merges 5–7: sat, on, mat',
        text: '<p>The next three rounds do the same thing: <code>s + at → sat</code>, <code>o + n → on</code> and <code>m + at → mat</code>, each with count 2.</p>' +
          '<p>The merge list now has 7 rules and the vocabulary is ' + BASE.length + ' + 7 = <b>' + TOY_VOCAB.length + '</b> tokens. Five of the seven distinct words are now single tokens.</p>',
        scene: function () {
          return [title('Merges 5–7'), wordsArea(7, { hot: true }), pairBars(6, true, 'neutral'), mergeList(7, 6), vocabLine(7)];
        }
      },
      {
        chapter: 'Building BPE',
        title: 'When to stop',
        text: '<p>Every pair left (<code>d+o</code>, <code>o+g</code>, <code>r+a</code>, <code>a+n</code>) occurs only <b>once</b>. Merging them would just memorise single words, so we stop here. "dog" and "ran" stay as pieces.</p>' +
          '<p>Real tokenizers stop when the vocabulary reaches a target size chosen in advance, such as 50,000 or 100,000. That size is a design decision: bigger means shorter sequences but a bigger embedding matrix (one row per token, lesson 3).</p>' +
          '<div class="note scale">GPT-2’s tokenizer learned 50,000 merges on top of 256 byte values, plus one special token: 50,257 tokens. Training it is a counting job on a large corpus. It takes minutes to hours, not weeks.</div>',
        scene: function () {
          return [title('All remaining pairs occur once: stop'), wordsArea(7), pairBars(7, false, 'red'), mergeList(7, null), vocabLine(7)];
        }
      },

      /* ================= 4. Encoding new text ================= */
      {
        chapter: 'Encoding new text',
        title: 'The trained tokenizer: an alphabet and a rule list',
        text: '<p>That is the whole trained tokenizer: the ' + BASE.length + ' starting characters plus the 7 merge rules, in order. Each of the ' + TOY_VOCAB.length + ' tokens gets an id.</p>' +
          '<p>The merged tokens get ids 12 to 18, in the order they were learned. This is a <b>different</b> vocabulary from the 8-token one used elsewhere in the course: there "the" was id 1, here it is id ' + TOY_VOCAB.indexOf('the') + '. Ids only mean something relative to their own tokenizer.</p>' +
          '<div class="note warn">A model is tied to the tokenizer it was trained with. Feed it ids from a different tokenizer and every number refers to the wrong row of its embedding matrix, so the output is garbage.</div>',
        scene: function () {
          var list = [title(TOY_VOCAB.length + ' tokens, ids 0–' + (TOY_VOCAB.length - 1))];
          TOY_VOCAB.forEach(function (t, i) {
            var isM = i >= BASE.length;
            var x = isM ? 150 + (i - BASE.length) * 116 : 64 + i * 79;
            list.push(S.token({ key: 'tv' + i, x: x, y: isM ? 330 : 170, anchor: 'center', w: isM ? 90 : 60, h: 34, text: t, size: 16, tone: isM ? 'purple' : 'neutral', sub: 'id ' + i, delay: i * 30 }));
          });
          list.push(S.region({ key: 'tvr1', x: 26, y: 132, w: 948, h: 92, title: 'starting characters (ids 0–' + (BASE.length - 1) + ')', tone: 'neutral' }));
          list.push(S.region({ key: 'tvr2', x: 90, y: 292, w: 820, h: 92, title: 'learned merges (ids ' + BASE.length + '–' + (TOY_VOCAB.length - 1) + '), in learning order', tone: 'purple' }));
          list.push(note('To encode, we never search for the "best" split. We replay the merge rules in the order they were learned.', 450, 720));
          return list;
        }
      },
      {
        chapter: 'Encoding new text',
        title: 'Encode a new word: "that"',
        text: '<p>"that" never appeared in the corpus. To encode it, split it into characters, then go down the merge list in order and apply every rule that matches:</p>' +
          '<p>Rule 1 (<code>a + t</code>) matches the end: <code>t h at</code>. Rule 2 (<code>t + h</code>) matches the start: <code>th at</code>. No later rule matches (there is no "th + at" rule), so we are done.</p>' +
          '<p>A word the tokenizer has never seen came out as 2 meaningful pieces, with no <code>&lt;unk&gt;</code>.</p>',
        scene: function () {
          return [title('"that": apply the rules in order'), encodeShow('that', 9)];
        }
      },
      {
        chapter: 'Encoding new text',
        title: 'Encode "cats": the problem from chapter 2, solved',
        text: '<p>Now the word that broke the word-level vocabulary. <code>c a t s</code> → rule 1 gives <code>c at s</code> → rule 4 gives <code>cat s</code>.</p>' +
          '<p>The result <code>[cat] [s]</code> is exactly what we wanted in chapter 2: the model receives the familiar "cat" token plus a separate "s", and it can learn that a trailing "s" usually means plural.</p>',
        code: 'def encode_word(word, merges):\n    pieces = list(word)                  # ["c","a","t","s"]\n    for a, b in merges:                  # in training order\n        i = 0\n        while i < len(pieces) - 1:\n            if pieces[i] == a and pieces[i+1] == b:\n                pieces[i:i+2] = [a + b]  # glue the pair\n            else:\n                i += 1\n    return pieces                        # ["cat", "s"]',
        codeTitle: 'BPE encoding in plain Python',
        scene: function () {
          return [title('"cats" → [cat] [s]'), encodeShow('cats', 9)];
        }
      },
      {
        chapter: 'Encoding new text',
        title: 'Try it yourself',
        text: '<p>Type anything into the box. It is encoded with the 7 rules learned above, right here in the page.</p>' +
          '<p>Try <code>the cat sat</code> (each word is already a single token), then <code>cats</code>, <code>that</code>, <code>mats</code>, <code>scan</code>, <code>dogs</code>.</p>' +
          '<p>Then try a word with a letter the corpus never had, like <code>zebra</code>. The <span class="c-red">red</span> pieces have <b>no id at all</b>. Our toy alphabet only has ' + BASE.length + ' letters, which is exactly the gap the next chapter closes.</p>',
        scene: function (S, ctx) {
          var txt = ctx.state.txt == null ? 'the cats sat' : ctx.state.txt;
          var enc = encodeText(txt).slice(0, 14);
          var list = [title('Your text, tokenized by our toy BPE')];
          list.push(S.html({ key: 'ui', x: 250, y: 90, w: 500, h: 70,
            html: '<div style="font-size:13px;font-weight:600;margin-bottom:6px">text to encode</div>' +
              '<input id="tin" type="text" maxlength="40" value="the cats sat" style="width:100%;font:15px var(--mono, monospace);padding:6px 8px">' }));
          if (!enc.length) {
            list.push(S.text({ key: 'empty', x: 500, y: 260, anchor: 'top', cls: 'center', size: 15, tone: 'muted', text: '(type something)' }));
          } else {
            list.push(rowTokens('it', enc.map(function (e) {
              return { t: e.t, tone: e.id < 0 ? 'red' : (e.t.length > 1 ? 'purple' : 'neutral'), sub: e.id < 0 ? 'no id' : 'id ' + e.id };
            }), 240, { size: 16, gap: 8 }));
          }
          var known = enc.filter(function (e) { return e.id >= 0; }).length;
          list.push(S.text({ key: 'cnt', x: 500, y: 340, anchor: 'top', cls: 'center', size: 15, bold: true, tone: known === enc.length ? 'green' : 'red',
            text: enc.length + ' tokens' + (known === enc.length ? '' : ' (' + (enc.length - known) + ' with no id)') + '  ·  ids ' + JSON.stringify(enc.map(function (e) { return e.id; })) }));
          list.push(note('Spaces are dropped here because we split at them first. Real tokenizers keep the space as part of the next token, which you will see shortly.', 440, 720));
          return list;
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var inp = el.querySelector('#tin');
          if (!inp) return;
          var v = ctx.state.txt == null ? 'the cats sat' : ctx.state.txt;
          if (inp.value !== v) inp.value = v;
          function onInput() { ctx.state.txt = inp.value; ctx.refresh(); }
          inp.addEventListener('input', onInput);
          return function () { inp.removeEventListener('input', onInput); };
        }
      },

      /* ================= 5. Real tokenizers ================= */
      {
        chapter: 'Real tokenizers',
        title: 'Byte-level BPE: nothing is ever unknown',
        text: '<p>Real tokenizers fix the "zebra" problem by not starting from characters at all. They start from <b>bytes</b>. Any text, in any language, is stored as <span class="term">UTF-8</span> bytes, and there are only 256 possible byte values.</p>' +
          '<p>So the starting vocabulary is all 256 bytes, which guarantees every possible input can be encoded. BPE merges are then learned on top, exactly as you just saw. This is <span class="term">byte-level BPE</span>, used by GPT-2, GPT-4 and Llama 3.</p>' +
          '<p>English letters are 1 byte each. "ß" is 2 bytes (<code>c3 9f</code>). The cat emoji 🐈 is 4 bytes (<code>f0 9f 90 88</code>), and GPT-4’s tokenizer spends 3 tokens on it.</p>',
        scene: function () {
          var bytes = ['f0', '9f', '90', '88'];
          var list = [title('Start from the 256 byte values')];
          list.push(S.box({ key: 'b256', x: 500, y: 140, anchor: 'center', w: 620, h: 64, mono: true, size: 15, tone: 'neutral', label: 'starting vocabulary',
            text: '00 01 02 … 61(a) 62(b) 63(c) … fe ff   = 256 tokens' }));
          list.push(S.token({ key: 'emo', x: 200, y: 300, anchor: 'center', text: '🐈', size: 30, tone: 'accent', sub: 'U+1F408' }));
          bytes.forEach(function (b, i) {
            list.push(S.token({ key: 'by' + i, x: 420 + i * 80, y: 300, anchor: 'center', w: 60, h: 34, text: b, size: 16, tone: 'neutral', from: 'emo', delay: i * 90 }));
          });
          list.push(S.arrow({ key: 'ema', from: 'emo@right', to: 'by0@left', tone: 'muted', label: 'UTF-8', labelDy: -14 }));
          list.push(S.text({ key: 'byl', x: 540, y: 340, anchor: 'top', cls: 'center', size: 14, tone: 'muted', text: '4 bytes, each one already in the vocabulary' }));
          list.push(S.token({ key: 'zz', x: 500, y: 440, anchor: 'center', text: '"zebra" → z e b r a are bytes 7a 65 62 72 61, so they always encode', size: 14, tone: 'green' }));
          return list;
        }
      },
      {
        chapter: 'Real tokenizers',
        title: 'The space belongs to the next token',
        text: '<p>Real tokenizers do not throw spaces away. The space is glued to the <b>front</b> of the following word. Here is our sentence through GPT-4’s <code>cl100k_base</code> tokenizer (␣ marks a space):</p>' +
          '<p><code>the · ␣cat · ␣sat · ␣on · ␣the</code> → <code>[1820, 8415, 7731, 389, 279]</code>.</p>' +
          '<p>Look at the two "the"s: the first has no space and is id <b>1820</b>, the second is "␣the", id <b>279</b>. To the model these are different tokens. Likewise "cat" (4719), "␣cat" (8415) and "Cat" (27899) are three separate ids.</p>' +
          '<div class="note warn">Capitalisation and leading spaces change the tokens. "Hello world" and "hello world" share no first token (9906 vs 15339). The model has to learn that they mean the same thing.</div>',
        scene: function () {
          var list = [title('cl100k_base: "the cat sat on the"')];
          list.push(rowTokens('cl', CL.sent.toks.map(function (t, i) { return { t: vis(t), tone: 'purple', sub: 'id ' + CL.sent.ids[i], glow: i === 0 || i === 4 }; }), 140, { size: 17, gap: 14 }));
          list.push(S.text({ key: 'cll', x: 500, y: 210, anchor: 'top', cls: 'center', size: 14, tone: 'orange', bold: true, text: '"the" (1820) and "␣the" (279) are different tokens' }));
          var vars = [['cat', 4719], ['␣cat', 8415], ['Cat', 27899], ['␣CAT', 45081]];
          vars.forEach(function (v, i) {
            list.push(S.token({ key: 'cv' + i, x: 230 + i * 180, y: 340, anchor: 'center', w: 110, h: 36, text: v[0], size: 17, tone: 'purple', sub: 'id ' + v[1], delay: i * 80 }));
          });
          list.push(S.region({ key: 'cvr', x: 140, y: 300, w: 720, h: 104, title: 'four spellings of cat, four unrelated ids', tone: 'purple' }));
          list.push(note('A leading space is part of a token, which is why the same word in mid-sentence and at the start of a line can tokenize differently.', 450, 760));
          return list;
        }
      },
      {
        chapter: 'Real tokenizers',
        title: 'Using a real tokenizer in code',
        text: '<p>In practice you never write BPE yourself. Libraries ship the trained merge list. With OpenAI’s <code>tiktoken</code>:</p>' +
          '<ul><li>line 3: <code>encode</code> gives the 5 ids you just saw</li>' +
          '<li>line 4: decoding each id separately shows the pieces, with their leading spaces</li>' +
          '<li>line 5: decoding the whole list gives back the exact original string</li></ul>' +
          '<p>Hugging Face’s <code>AutoTokenizer.from_pretrained("gpt2")</code> works the same way. For "the cat sat on the" it gives <code>[1169, 3797, 3332, 319, 262]</code>: same 5 pieces, different ids, because it is a different vocabulary.</p>',
        scene: function () {
          return [
            title('tiktoken, the tokenizer library for GPT-4'),
            S.code({ key: 'cd', x: 70, y: 90, w: 860, h: 260, title: 'tokenize.py', lang: 'py', hl: [3],
              code: 'import tiktoken\nenc = tiktoken.get_encoding("cl100k_base")\nids = enc.encode("the cat sat on the")    # [1820, 8415, 7731, 389, 279]\npieces = [enc.decode([i]) for i in ids]  # [\'the\', \' cat\', \' sat\', \' on\', \' the\']\ntext = enc.decode(ids)                   # \'the cat sat on the\'\nprint(enc.n_vocab)                       # about 100k tokens' }),
            note('Tokenizing is cheap and runs on the CPU before the model starts. The ids are what get sent to the GPU.', 400, 700)
          ];
        }
      },
      {
        chapter: 'Real tokenizers',
        title: 'Why LLMs struggle to spell and count',
        text: '<p>Because the model sees tokens, not letters, some "easy" questions are oddly hard for it.</p>' +
          '<p>"How many r’s in strawberry?" With no leading space, cl100k gives <code>str · aw · berry</code>. With one, " strawberry" is a <b>single</b> token, id 73700. Either way the model never sees the individual letters. It has to have memorised what is inside each token.</p>' +
          '<p>Numbers are similar: "12345" becomes <code>123 · 45</code>, so digit-by-digit arithmetic does not line up with the tokens.</p>' +
          '<div class="note analogy">It is like being asked to count the letters in a word you have only ever seen as a single Chinese character. You might know the answer, but you cannot simply look.</div>',
        scene: function () {
          return [
            title('Tokens hide the letters'),
            S.text({ key: 'q1', x: 160, y: 150, anchor: 'right', text: '"strawberry"', size: 15, mono: true, tone: 'muted' }),
            rowTokens('k1', [{ t: 'str', tone: 'purple', sub: '496' }, { t: 'aw', tone: 'purple', sub: '675' }, { t: 'berry', tone: 'purple', sub: '15717' }], 132, { left: 180, size: 17 }),
            S.text({ key: 'q2', x: 160, y: 250, anchor: 'right', text: '" strawberry"', size: 15, mono: true, tone: 'muted' }),
            rowTokens('k2', [{ t: '␣strawberry', tone: 'orange', sub: '73700', glow: true }], 232, { left: 180, size: 17 }),
            S.text({ key: 'q3', x: 160, y: 350, anchor: 'right', text: '"12345"', size: 15, mono: true, tone: 'muted' }),
            rowTokens('k3', [{ t: '123', tone: 'purple', sub: '4513' }, { t: '45', tone: 'purple', sub: '1774' }], 332, { left: 180, size: 17 }),
            S.box({ key: 'why', x: 760, y: 250, anchor: 'center', w: 330, h: 150, tone: 'orange', size: 15,
              text: 'The model receives\n[73700]\nand is asked how many r’s\nare inside it.' }),
            note('Real cl100k_base ids. The numbers under each token are what the model actually receives.', 450, 700)
          ];
        }
      },
      {
        chapter: 'Real tokenizers',
        title: 'You pay, and run out of room, in tokens',
        text: '<p>Context windows (lesson 9) and API prices are measured in tokens, not words or characters, so the token count of a text matters.</p>' +
          '<p>For English, a token averages roughly 4 characters, or about ¾ of a word. The sentence below is 48 characters and 10 tokens.</p>' +
          '<p>Other languages can cost more, because the merges were learned mostly from English. "The cat sat on the mat." is 7 tokens. The same sentence in Japanese, 猫がマットの上に座った, is 11 characters but <b>13</b> tokens.</p>',
        scene: function () {
          var s = ['Token', 'ization', ' is', ' how', ' a', ' language', ' model', ' reads', ' text', '.'];
          return [
            title('48 characters → 10 tokens'),
            rowTokens('ct', s.map(function (t, i) { return { t: vis(t), tone: i % 2 ? 'neutral' : 'purple' }; }), 140, { size: 15, gap: 3 }),
            S.text({ key: 'ctl', x: 500, y: 196, anchor: 'top', cls: 'center', size: 14, tone: 'muted', text: 'alternating colours just show where one token ends and the next begins' }),
            S.bars({ key: 'lang', x: 260, y: 270, w: 480, h: 170, values: [7, 13], labels: ['English (23 chars)', 'Japanese (11 chars)'], max: 14, digits: 0, tone: 'purple', hl: 1,
              label: 'tokens for "The cat sat on the mat." and its Japanese translation' })
          ];
        }
      },
      {
        chapter: 'Real tokenizers',
        title: 'Hand-off: ids go to the embedding table',
        text: '<p>The tokenizer’s job ends here: text in, a list of integer ids out. For our toy sentence that is <code>[1, 2, 3, 4, 1]</code>, shape <code>(5,)</code>.</p>' +
          '<p>The vocabulary size sets the height of the embedding matrix in the next lesson: one row per token id. Our toy has 8 rows. GPT-2 has 50,257 rows, cl100k about 100k, Llama 3 has 128,256.</p>' +
          '<p>Next lesson: what is inside those rows, and why "cat" and "dog" end up close together.</p>',
        scene: function () {
          var E8 = [[0.0, 0.0, 0.0, 0.0], [0.2, 0.1, 0.0, 0.3], [0.9, 0.1, 0.8, 0.2], [0.1, 0.9, 0.2, 0.7], [0.3, 0.2, 0.1, 0.6], [0.8, 0.0, 0.9, 0.1], [0.9, 0.2, 0.7, 0.3], [0.1, 0.8, 0.3, 0.8]];
          return [
            title('Text → ids → (next lesson) embeddings'),
            S.token({ key: 'raw', x: 150, y: 150, anchor: 'center', text: '"the cat sat on the"', size: 15, tone: 'accent' }),
            S.box({ key: 'tok', x: 150, y: 260, anchor: 'center', w: 180, h: 54, text: 'tokenizer', tone: 'neutral', bold: true, size: 15 }),
            S.vector({ key: 'ids', x: 150, y: 330, anchor: 'top', values: [1, 2, 3, 4, 1], cell: 40, cellH: 34, tone: 'purple', label: 'ids', showShape: '(5,)' }),
            S.arrow({ key: 'a1', from: 'raw', to: 'tok', tone: 'accent' }),
            S.arrow({ key: 'a2', from: 'tok', to: 'ids', tone: 'purple' }),
            S.matrix({ key: 'E', x: 540, y: 120, data: E8, cell: 46, cellH: 28, gap: 3, tone: 'purple', digits: 1, label: 'embedding matrix E (lesson 3)', showShape: '8 × 4  (vocab × d_model)',
              rowLabels: VOCAB.map(function (w, i) { return i + ' ' + w; }), rowLabelW: 70, hl: { rows: [1, 2, 3, 4], tone: 'orange' } }),
            S.arrow({ key: 'a3', from: 'ids@right', to: 'E@left', tone: 'orange', label: 'one row per id', labelDy: -14, dashed: true }),
            note('One row per vocabulary entry: the tokenizer decides how tall this matrix is.', 500, 700)
          ];
        }
      }
    ],

    summary: [
      'A model only reads integers, so the <b>tokenizer</b> cuts text into tokens and maps each to an id (encode), and maps ids back to text (decode).',
      'Word-level vocabularies break on unseen words (<code>&lt;unk&gt;</code>); character-level ones make sequences very long. <b>Subwords</b> sit in between.',
      '<b>BPE</b> training: start from characters (or bytes), count adjacent pairs, merge the most frequent into a new token, repeat until the vocabulary is big enough.',
      'Encoding replays the learned merge rules in order, so a new word like "cats" becomes known pieces: <code>[cat] [s]</code>.',
      'Real tokenizers are <b>byte-level</b> (no unknowns ever) and attach the leading space to tokens: "the" and "␣the" are different ids.',
      'Tokens explain real behaviour: spelling and digit-counting mistakes, non-English text costing more, and limits and prices counted in tokens.'
    ],

    quiz: [
      {
        q: 'In the BPE run, why was <code>a + t</code> merged before <code>t + h</code>?',
        options: ['Because a comes before t in the alphabet', 'Because a+t occurred 6 times in the corpus and t+h only 5', 'Because "at" is a real English word', 'Because shorter merges always go first'],
        answer: 1,
        why: 'BPE always merges the most frequent adjacent pair. a+t occurs in cat ×2, sat ×2 and mat ×2 = 6, while t+h only occurs in "the", 5 times.'
      },
      {
        q: 'Using the 7 learned rules, how is the unseen word <code>mats</code> encoded?',
        options: ['[&lt;unk&gt;]', '[m] [a] [t] [s]', '[mat] [s]', '[ma] [ts]'],
        answer: 2,
        why: 'Split into m a t s, apply rule 1 (a + t) to get m at s, then rule 7 (m + at) to get mat s. No rule merges "mat + s", so it stops at [mat] [s].'
      },
      {
        q: 'Why do modern tokenizers start BPE from the 256 byte values instead of from characters?',
        options: ['Bytes are faster to multiply', 'So that any text in any language, emoji included, can always be encoded with no unknown tokens', 'Because characters cannot be merged', 'To make the vocabulary smaller than 256'],
        answer: 1,
        why: 'Every piece of text is a sequence of UTF-8 bytes, and all 256 byte values are in the starting vocabulary, so nothing can fall outside it. Merges on top keep common text short.'
      },
      {
        q: 'In cl100k_base, "the cat sat on the" encodes to <code>[1820, 8415, 7731, 389, 279]</code>. Why do the two "the"s get different ids?',
        options: ['Ids encode the position of the token', 'The second one is "␣the", with its leading space, which is a different token', 'The tokenizer is random', 'The first one is capitalised'],
        answer: 1,
        why: 'Real tokenizers keep the space attached to the start of the following word, so "the" (1820) and "␣the" (279) are separate vocabulary entries. Ids never encode position.'
      },
      {
        q: 'You doubled your tokenizer’s vocabulary size. What is the main trade-off?',
        options: ['Texts become longer in tokens, but the model gets smaller', 'Texts become shorter in tokens, but the embedding matrix (one row per token) gets bigger', 'Nothing changes for the model', 'The model can no longer handle unseen words'],
        answer: 1,
        why: 'More merges mean more text fits into single tokens, so sequences get shorter, but every token needs its own row in the embedding (and unembedding) matrix.'
      }
    ]
  });
})();
