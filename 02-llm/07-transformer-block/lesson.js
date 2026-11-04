/* 02-llm / 07 — The Transformer Block
   One pre-norm transformer block run on the shared toy sentence "the cat sat"
   (X from lesson 05), every number computed below from the inputs. */

(function () {
  'use strict';

  /* ================= the numbers ================= */
  var TOK = ['the', 'cat', 'sat'];
  var DIM = ['d0', 'd1', 'd2', 'd3'];
  var X = [[0.2, 0.2, 0.0, 0.4], [1.0, 0.1, 0.9, 0.2], [0.1, 0.8, 0.2, 0.6]];
  var Wq = [[1, 0], [0, 1], [1, 0], [0, 1]];
  var Wk = [[0, 1], [1, 0], [1, 0], [0, 1]];
  var Wv = [[1, 0], [0, 1], [0.5, 0.5], [0, 1]];
  var Wo = [[0.5, 0, 0.5, 0], [0, 0.5, 0, 0.5]];
  var W1 = [
    [0.5, -0.5, 0.5, 0.0, 0.5, -0.5, 0.0, 0.5],
    [0.0, 0.5, -0.5, 0.5, 0.5, 0.0, -0.5, 0.0],
    [0.5, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5, -0.5],
    [-0.5, 0.5, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5]
  ];
  var W2 = [
    [0.2, 0.0, 0.1, 0.0], [0.0, 0.2, 0.0, 0.1], [0.1, 0.0, 0.2, 0.0], [0.0, 0.1, 0.0, 0.2],
    [-0.1, 0.1, 0.0, 0.0], [0.1, 0.0, -0.1, 0.1], [0.0, -0.1, 0.1, 0.0], [0.0, 0.0, 0.1, -0.1]
  ];
  var EPS = 1e-5;

  function mm(A, B) {
    return A.map(function (r) {
      return B[0].map(function (_, j) { return r.reduce(function (s, v, k) { return s + v * B[k][j]; }, 0); });
    });
  }
  function add(A, B) { return A.map(function (r, i) { return r.map(function (v, j) { return v + B[i][j]; }); }); }
  function mean(r) { return r.reduce(function (a, b) { return a + b; }, 0) / r.length; }
  function vari(r) { var m = mean(r); return r.reduce(function (a, b) { return a + (b - m) * (b - m); }, 0) / r.length; }
  function ln(A) {
    return A.map(function (r) {
      var m = mean(r), s = Math.sqrt(vari(r) + EPS);
      return r.map(function (x) { return (x - m) / s; });
    });
  }
  function relu(A) { return A.map(function (r) { return r.map(function (v) { return Math.max(0, v); }); }); }

  function block(Xin) {
    var o = {};
    o.L1 = ln(Xin);
    o.Q = mm(o.L1, Wq); o.K = mm(o.L1, Wk); o.V = mm(o.L1, Wv);
    o.S = o.Q.map(function (q) { return o.K.map(function (k) { return (q[0] * k[0] + q[1] * k[1]) / Math.SQRT2; }); });
    o.P = o.S.map(function (r, i) {
      var e = r.map(function (v, j) { return j <= i ? Math.exp(v) : 0; });
      var s = e.reduce(function (a, b) { return a + b; }, 0);
      return e.map(function (v) { return v / s; });
    });
    o.O = mm(o.P, o.V);
    o.AO = mm(o.O, Wo);
    o.H = add(Xin, o.AO);
    o.L2 = ln(o.H);
    o.Z = mm(o.L2, W1);
    o.R = relu(o.Z);
    o.F = mm(o.R, W2);
    o.Y = add(o.H, o.F);
    return o;
  }

  function clean(M) { return M.map(function (r) { return r.map(function (v) { return Math.abs(v) < 0.005 ? 0 : v; }); }); }
  var B = block(X);
  var L1 = B.L1, Q = B.Q, K = B.K, V = B.V, P = B.P, O = B.O, AO = B.AO, H = B.H, L2 = B.L2, Z = B.Z, R = B.R, F = B.F, Y = B.Y;

  /* stacking the same toy block N times (real models use new weights per layer) */
  var STACK = [X];
  for (var n = 1; n <= 12; n++) STACK.push(block(STACK[n - 1]).Y);
  function norm(r) { return Math.sqrt(r.reduce(function (a, b) { return a + b * b; }, 0)); }

  var catMean = mean(X[1]);
  var catDev = X[1].map(function (v) { return v - catMean; });
  var catVar = vari(X[1]);
  var catStd = Math.sqrt(catVar + EPS);
  var rowMeans = X.map(mean);
  var rowStds = X.map(function (r) { return Math.sqrt(vari(r)); });

  function f2(v) { var s = v.toFixed(2); return s === '-0.00' ? '0.00' : s; }
  function f4(v) { var s = v.toFixed(4); return s === '-0.0000' ? '0.0000' : s; }
  function pct(v) { return (v * 100).toFixed(1) + '%'; }
  function col(M, j) { return M.map(function (r) { return r[j]; }); }

  var negZ = [], negZcount = 0;
  Z.forEach(function (r, i) { r.forEach(function (v, j) { if (v < 0) { negZ.push([i, j]); negZcount++; } }); });

  /* parameter counts */
  var toyParams = 3 * 4 * 2 + 2 * 4 + 4 * 8 + 8 * 4 + 2 * (4 + 4);
  function blockParams(d, ff) { return 4 * d * d + 4 * d + 2 * d * ff + ff + d + 4 * d; }
  var gpt2Block = blockParams(768, 3072);

  /* ================= stage helpers ================= */
  var S = LV.S;
  var MX = 110;   /* centre of the block map on the left */
  var CX = 602;   /* centre of the main area */

  function title(t, x) {
    return S.text({ key: 'ttl', x: x == null ? CX : x, y: 24, anchor: 'top', text: t, size: 20, bold: true, tone: 'neutral', cls: 'center' });
  }
  function note(t, y, opt) {
    opt = opt || {};
    return S.text({ key: 'n', x: opt.x == null ? CX : opt.x, y: y == null ? 500 : y, anchor: 'top', w: opt.w || 700, cls: 'wrap center neutraltext', size: opt.size || 13.5, text: t });
  }
  function work(t, y, opt) {
    opt = opt || {};
    return S.box({ key: 'work', x: opt.x == null ? CX : opt.x, y: y, anchor: 'top', w: opt.w || 680, h: opt.h || 50, text: t, tone: opt.tone || 'orange', mono: true, size: opt.size || 14, bold: true, label: opt.label });
  }
  function ext(base, extra) {
    var o = {}, k;
    for (k in base) o[k] = base[k];
    for (k in extra || {}) o[k] = extra[k];
    return o;
  }

  /* lay matrices out left-to-right between x0 and x1 with their bodies centred on bodyCY.
     ops: glyphs drawn between neighbours, e.g. ['·', '='] */
  function lay(specs, ops, x0, x1, bodyCY, opKeys) {
    var gs = specs.map(function (s) { return S.matrixGeom(ext(s, { x: 0, y: 0, anchor: 'tl' })); });
    var total = gs.reduce(function (a, g) { return a + g.w; }, 0);
    var gap = specs.length > 1 ? (x1 - x0 - total) / (specs.length - 1) : 0;
    var out = [], x = x0;
    specs.forEach(function (s, i) {
      var g = gs[i];
      var y = bodyCY - (g.body.y + g.body.h / 2);
      out.push(S.matrix(ext(s, { x: x, y: y, anchor: 'tl' })));
      x += g.w;
      if (i < specs.length - 1) {
        if (ops && ops[i]) out.push(S.text({ key: (opKeys && opKeys[i]) || ('op' + i), x: x + gap / 2, y: bodyCY, anchor: 'center', text: ops[i], size: 26, bold: true, tone: 'muted' }));
        x += gap;
      }
    });
    return out;
  }

  /* --- the block map that lives on the left from step 2 onwards --- */
  var MAP_Y = { in: 66, ln1: 126, att: 184, add1: 248, ln2: 308, ffn: 366, add2: 430, out: 492 };
  function map(focus) {
    focus = focus || [];
    if (typeof focus === 'string') focus = [focus];
    function F(k) { return focus.indexOf(k) >= 0 || focus.indexOf('all') >= 0; }
    function tn(k, base) { return F(k) ? 'orange' : base; }
    var res = F('res');
    return [
      S.region({ key: 'mReg', x: 20, y: 98, w: 182, h: 372, title: 'one transformer block', tone: 'purple' }),
      S.token({ key: 'mIn', x: MX, y: MAP_Y.in, anchor: 'center', text: 'X  (3×4)', tone: tn('in', 'accent'), size: 13, glow: F('in') }),
      S.box({ key: 'mLn1', x: MX, y: MAP_Y.ln1, anchor: 'center', w: 130, h: 32, text: 'LayerNorm 1', tone: tn('ln1', 'purple'), size: 13, glow: F('ln1') }),
      S.box({ key: 'mAtt', x: MX, y: MAP_Y.att, anchor: 'center', w: 130, h: 46, text: 'causal\nattention', tone: tn('att', 'purple'), size: 13, bold: true, glow: F('att') }),
      S.token({ key: 'mAdd1', x: MX, y: MAP_Y.add1, anchor: 'center', text: '+', tone: tn('add1', 'neutral'), size: 16, bold: true, glow: F('add1') }),
      S.box({ key: 'mLn2', x: MX, y: MAP_Y.ln2, anchor: 'center', w: 130, h: 32, text: 'LayerNorm 2', tone: tn('ln2', 'purple'), size: 13, glow: F('ln2') }),
      S.box({ key: 'mFfn', x: MX, y: MAP_Y.ffn, anchor: 'center', w: 130, h: 46, text: 'feed-forward\nnetwork', tone: tn('ffn', 'purple'), size: 13, bold: true, glow: F('ffn') }),
      S.token({ key: 'mAdd2', x: MX, y: MAP_Y.add2, anchor: 'center', text: '+', tone: tn('add2', 'neutral'), size: 16, bold: true, glow: F('add2') }),
      S.token({ key: 'mOut', x: MX, y: MAP_Y.out, anchor: 'center', text: 'Y  (3×4)', tone: tn('out', 'green'), size: 13, glow: F('out') }),
      S.arrow({ key: 'ma1', from: 'mIn@bottom', to: 'mLn1@top', tone: 'muted', gap: 3 }),
      S.arrow({ key: 'ma2', from: 'mLn1@bottom', to: 'mAtt@top', tone: 'muted', gap: 3 }),
      S.arrow({ key: 'ma3', from: 'mAtt@bottom', to: 'mAdd1@top', tone: 'muted', gap: 3 }),
      S.arrow({ key: 'ma4', from: 'mAdd1@bottom', to: 'mLn2@top', tone: 'muted', gap: 3 }),
      S.arrow({ key: 'ma5', from: 'mLn2@bottom', to: 'mFfn@top', tone: 'muted', gap: 3 }),
      S.arrow({ key: 'ma6', from: 'mFfn@bottom', to: 'mAdd2@top', tone: 'muted', gap: 3 }),
      S.arrow({ key: 'ma7', from: 'mAdd2@bottom', to: 'mOut@top', tone: 'muted', gap: 3 }),
      S.arrow({ key: 'mr1', points: [[MX, 90], [32, 90], [32, MAP_Y.add1], 'mAdd1@left'], tone: res || F('add1') ? 'orange' : 'muted', width: res ? 3 : 2, flow: res }),
      S.arrow({ key: 'mr2', points: [[MX, 272], [32, 272], [32, MAP_Y.add2], 'mAdd2@left'], tone: res || F('add2') ? 'orange' : 'muted', width: res ? 3 : 2, flow: res })
    ];
  }
  function withMap(focus, list) { return map(focus).concat(list); }

  /* --- matrix specs reused across steps (stable keys) --- */
  var MX_X = { key: 'X', data: X, cell: 50, cellH: 34, tone: 'accent', label: 'X', showShape: true, rowLabels: TOK, digits: 2 };
  var MX_L1 = { key: 'L1', data: L1, cell: 52, cellH: 34, tone: 'purple', label: 'LN₁(X)', showShape: true, rowLabels: TOK, digits: 2 };

  /* ================= glossary ================= */
  var glossary = {
    'transformer block': 'The repeating unit of a transformer: LayerNorm → attention → add, then LayerNorm → feed-forward network → add. An LLM is many identical-shaped blocks stacked on top of each other.',
    'sublayer': 'One of the two halves of a transformer block: the attention sublayer or the feed-forward sublayer. Each one reads the token vectors and writes back a change.',
    'LayerNorm': 'Layer normalisation. For each token vector separately: subtract its mean, divide by its standard deviation, then scale by learned γ and shift by learned β.',
    'residual connection': 'A shortcut that adds a sublayer\'s input to its output: y = x + f(x). The sublayer only has to learn the change f(x), not the whole new vector.',
    'residual stream': 'The running (tokens × d_model) matrix that flows straight through every block. Sublayers read from it and add their results back into it.',
    'feed-forward network': 'A small two-layer neural network applied to every token vector on its own: expand to d_ff, apply a non-linearity, project back to d_model. Also called the MLP.',
    'd_model': 'The width of every token vector inside the model. 4 in our toy, 768 in GPT-2 small, 4096 in Llama 3 8B.',
    'd_ff': 'The width of the feed-forward network\'s hidden layer — usually 4 × d_model. 8 in our toy.',
    'ReLU': 'Rectified Linear Unit: max(0, z). Negative numbers become 0, positive numbers pass through unchanged.',
    'output projection': 'The matrix W_O that maps the (concatenated) attention-head outputs back to width d_model, so the result can be added to the residual stream.',
    'standard deviation': 'How spread out a list of numbers is: the square root of the average squared distance from the mean.',
    'gamma and beta': 'The two learned vectors of a LayerNorm (length d_model each). After normalising, every dimension is multiplied by γ and shifted by β. They start at 1 and 0.',
    'pre-norm': 'The block layout used by GPT-2 and almost every modern LLM: x + Sublayer(LayerNorm(x)). The normalisation sits on the side branch, never on the residual stream itself.',
    'post-norm': 'The original 2017 block layout: LayerNorm(x + Sublayer(x)). The normalisation sits on the main path; harder to train when the stack is deep.',
    'vanishing gradient': 'When the gradient shrinks a little at every layer on its way back, so the early layers barely learn. Residual connections are the main cure in transformers.',
    'causal mask': 'The rule that a token may only attend to itself and earlier tokens. Future positions get a score of −∞, so their softmax weight is exactly 0 (lesson 06).'
  };

  /* ================= steps ================= */
  var steps = [];

  /* ---------------- chapter 1: the big picture ---------------- */
  steps.push({
    chapter: 'The big picture',
    title: 'Where the block sits in an LLM',
    text: '<p>This is the whole language model from end to end. Tokens become vectors (<span class="c-accent">embedding + position</span>, lessons 03–04), ' +
      'then pass through a tall stack of identical-looking <span class="term">transformer block</span>s (<span class="c-purple">purple</span>), and finally get turned into next-token scores (<span class="c-green">green</span>, lesson 08).</p>' +
      '<p>Almost all of the model — its parameters, its compute, its "intelligence" — lives inside those blocks. This lesson opens one up and runs our toy sentence <b>"the cat sat"</b> through it, number by number.</p>' +
      '<div class="note key">You already know the most complicated part of a block: attention (lessons 05–06). A block is attention plus three simpler pieces glued around it.</div>',
    scene: function () {
      return [
        title('An LLM is a stack of transformer blocks', 500),
        S.token({ key: 'p.t0', x: 80, y: 250, anchor: 'center', text: 'the', tone: 'accent', size: 15 }),
        S.token({ key: 'p.t1', x: 80, y: 300, anchor: 'center', text: 'cat', tone: 'accent', size: 15 }),
        S.token({ key: 'p.t2', x: 80, y: 350, anchor: 'center', text: 'sat', tone: 'accent', size: 15 }),
        S.box({ key: 'p.emb', x: 250, y: 300, anchor: 'center', w: 130, h: 70, text: 'embedding\n+ position', tone: 'accent', size: 14, sub: 'lessons 03–04' }),
        S.region({ key: 'p.reg', x: 365, y: 140, w: 250, h: 320, title: 'N transformer blocks', tone: 'purple' }),
        S.box({ key: 'p.b1', x: 490, y: 190, anchor: 'center', w: 180, h: 44, text: 'block 1', tone: 'purple', bold: true, glow: true }),
        S.box({ key: 'p.b2', x: 490, y: 255, anchor: 'center', w: 180, h: 44, text: 'block 2', tone: 'purple', bold: true }),
        S.text({ key: 'p.dots', x: 490, y: 320, anchor: 'center', text: '⋮', size: 24, tone: 'purple' }),
        S.box({ key: 'p.bN', x: 490, y: 400, anchor: 'center', w: 180, h: 44, text: 'block N', tone: 'purple', bold: true }),
        S.box({ key: 'p.ln', x: 715, y: 300, anchor: 'center', w: 130, h: 60, text: 'final\nLayerNorm', tone: 'purple', size: 14 }),
        S.box({ key: 'p.out', x: 893, y: 300, anchor: 'center', w: 140, h: 70, text: 'logits →\nnext token', tone: 'green', size: 14, sub: 'lesson 08' }),
        S.arrow({ key: 'p.a0', from: 'p.t1', to: 'p.emb', tone: 'muted' }),
        S.arrow({ key: 'p.a1', from: 'p.emb', to: 'p.reg', tone: 'muted', flow: true }),
        S.arrow({ key: 'p.a2', from: 'p.reg', to: 'p.ln', tone: 'muted', flow: true }),
        S.arrow({ key: 'p.a3', from: 'p.ln', to: 'p.out', tone: 'muted', flow: true }),
        S.arrow({ key: 'p.ab1', from: 'p.b1', to: 'p.b2', tone: 'purple' }),
        note('GPT-2 small has N = 12 blocks, GPT-3 has 96. Every block takes a (tokens × d_model) matrix in and hands a matrix of exactly the same shape to the next one.', 500, { x: 500, w: 760 })
      ];
    }
  });

  steps.push({
    chapter: 'The big picture',
    title: 'Inside one block: six pieces',
    text: '<p>On the left is the map of one block, which stays with us for the whole lesson. The orange piece is always "where we are now".</p>' +
      '<p>Read it top to bottom. The input <span class="c-accent">X</span> goes through a <span class="term">LayerNorm</span>, then attention, then is <b>added back</b> to itself. ' +
      'Then the same pattern again with a <span class="term">feed-forward network</span> in place of attention.</p>' +
      '<p>The two lines on the far left that skip around attention and the feed-forward network are <span class="term">residual connection</span>s. They are why the block says "add", not "replace".</p>' +
      '<div class="formula">H = X + Attention(LN₁(X))<br>Y = H + FFN(LN₂(H))</div>' +
      '<p>Those two lines are the entire block. The rest of the lesson is just doing them with real numbers.</p>',
    scene: function () {
      var items = [
        ['ln1', 'mLn1', 'LayerNorm: rescale every token vector to mean 0, spread 1'],
        ['att', 'mAtt', 'Attention: each token gathers information from earlier tokens'],
        ['add1', 'mAdd1', 'Add: attention\'s result is added to the original X'],
        ['ln2', 'mLn2', 'LayerNorm again, on the updated vectors'],
        ['ffn', 'mFfn', 'Feed-forward network: each token is processed on its own'],
        ['add2', 'mAdd2', 'Add again → the block\'s output Y']
      ];
      var out = [title('One block = two sublayers, each wrapped the same way')];
      items.forEach(function (it, i) {
        out.push(S.text({ key: 'c.' + it[0], x: 270, y: MAP_Y[it[0]], anchor: 'left', text: (i + 1) + '.  ' + it[2], size: 14.5, tone: i === 1 || i === 4 ? 'purple' : 'neutral', bold: i === 1 || i === 4 }));
        out.push(S.arrow({ key: 'c.a' + i, from: 'c.' + it[0] + '@left', to: it[1] + '@right', tone: 'muted', dashed: true, gap: 6 }));
      });
      out.push(note('Pattern: normalise → sublayer → add. It happens twice per block, once around attention and once around the feed-forward network.', 530, { x: 590, w: 720 }));
      return withMap([], out);
    }
  });

  steps.push({
    chapter: 'The big picture',
    title: 'Communicate, then compute',
    text: '<p>The two sublayers have very different jobs, and seeing the difference is the key to the whole block.</p>' +
      '<ul><li><b>Attention</b> (left) is the only place where tokens exchange information. "sat" can pull in something from "cat" and "the". Because of the <span class="term">causal mask</span>, information only flows from earlier tokens to later ones.</li>' +
      '<li><b>The feed-forward network</b> (right) never looks sideways. It takes one token\'s vector, transforms it, and hands it back. The <i>same</i> network, with the same weights, is applied to each token separately.</li></ul>' +
      '<div class="note analogy">A meeting followed by desk work. In the meeting (attention) everyone hears what the earlier speakers said. Back at their desks (feed-forward), each person thinks through what they heard, alone.</div>',
    scene: function () {
      return withMap(['att', 'ffn'], [
        title('Attention mixes tokens · the FFN works on each token alone'),
        S.region({ key: 'cr.a', x: 230, y: 95, w: 360, h: 330, title: 'attention: across tokens', tone: 'orange' }),
        S.token({ key: 'ca.t0', x: 290, y: 320, anchor: 'center', text: 'the', tone: 'accent', size: 15 }),
        S.token({ key: 'ca.t1', x: 410, y: 320, anchor: 'center', text: 'cat', tone: 'accent', size: 15 }),
        S.token({ key: 'ca.t2', x: 530, y: 320, anchor: 'center', text: 'sat', tone: 'accent', size: 15 }),
        S.arrow({ key: 'ca.a01', from: 'ca.t0', to: 'ca.t1', tone: 'orange', width: 2.5 }),
        S.arrow({ key: 'ca.a12', from: 'ca.t1', to: 'ca.t2', tone: 'orange', width: 2.5 }),
        S.arrow({ key: 'ca.a02', points: ['ca.t0@top', [290, 200], [530, 200], 'ca.t2@top'], tone: 'orange', width: 2.5, label: 'earlier → later only', labelDy: -12 }),
        S.text({ key: 'ca.n', x: 410, y: 385, anchor: 'center', text: 'information moves between rows', size: 13, tone: 'muted' }),
        S.region({ key: 'cr.f', x: 620, y: 95, w: 360, h: 330, title: 'feed-forward: within each token', tone: 'orange' }),
        S.token({ key: 'cf.t0', x: 690, y: 175, anchor: 'center', text: 'the', tone: 'accent', size: 15 }),
        S.token({ key: 'cf.t1', x: 690, y: 260, anchor: 'center', text: 'cat', tone: 'accent', size: 15 }),
        S.token({ key: 'cf.t2', x: 690, y: 345, anchor: 'center', text: 'sat', tone: 'accent', size: 15 }),
        S.box({ key: 'cf.f0', x: 860, y: 175, anchor: 'center', w: 120, h: 46, text: 'FFN', tone: 'purple', bold: true }),
        S.box({ key: 'cf.f1', x: 860, y: 260, anchor: 'center', w: 120, h: 46, text: 'FFN', tone: 'purple', bold: true }),
        S.box({ key: 'cf.f2', x: 860, y: 345, anchor: 'center', w: 120, h: 46, text: 'FFN', tone: 'purple', bold: true }),
        S.arrow({ key: 'cf.a0', from: 'cf.t0', to: 'cf.f0', tone: 'orange', both: true }),
        S.arrow({ key: 'cf.a1', from: 'cf.t1', to: 'cf.f1', tone: 'orange', both: true }),
        S.arrow({ key: 'cf.a2', from: 'cf.t2', to: 'cf.f2', tone: 'orange', both: true }),
        S.text({ key: 'cf.n', x: 800, y: 400, anchor: 'center', text: 'same weights, one row at a time', size: 13, tone: 'muted' }),
        note('Every block does both: first communicate, then compute. Stack 12 blocks and the model gets 12 rounds of "listen, then think".', 470, { w: 720 })
      ]);
    }
  });

  steps.push({
    chapter: 'The big picture',
    title: 'The input: X, the same 3 × 4 matrix as lesson 05',
    text: '<p>Here is what enters the block: <span class="c-accent">X</span>, one row per token, one column per dimension. It is exactly the X from the self-attention lesson — ' +
      'each row is a token\'s embedding plus its position vector.</p>' +
      '<p>Shape: <b>(3, 4)</b> = 3 tokens × <span class="term">d_model</span> = 4. Keep an eye on that shape. Everything inside the block changes the numbers, but the block\'s output will be (3, 4) too.</p>' +
      '<div class="note">From here on, every number on screen is computed from X and the weights shown. Values are displayed rounded to 2 decimals.</div>',
    scene: function () {
      return withMap('in', [
        title('X — what goes into the block'),
        S.matrix(ext(MX_X, { x: CX, y: 210, anchor: 'center', cell: 66, cellH: 42, colLabels: DIM, cellSize: 15 })),
        S.text({ key: 'xin.l', x: CX, y: 340, anchor: 'top', text: 'row = one token\'s vector · column = one of the d_model = 4 dimensions', size: 13.5, tone: 'muted' }),
        note('X = E[ids] + P: the token embeddings for "the", "cat", "sat" plus the toy positional vectors for positions 0, 1, 2 — lessons 03 and 04.', 420, { w: 680 })
      ]);
    }
  });

  /* ---------------- chapter 2: LayerNorm ---------------- */
  var MEANV = { key: 'mu', data: rowMeans.map(function (v) { return [v]; }), cell: 58, cellH: 34, tone: 'muted', label: 'mean', digits: 2 };
  var STDV = { key: 'sd', data: rowStds.map(function (v) { return [v]; }), cell: 58, cellH: 34, tone: 'muted', label: 'std', digits: 2 };
  function lnRow(extraX, muHl, sdHl) {
    var x = ext(MX_X, extraX || {});
    return lay([x, ext(MEANV, muHl ? { hl: { rows: [1], tone: 'orange' }, focus: true } : {}), ext(STDV, sdHl ? { hl: { rows: [1], tone: 'orange' }, focus: true } : {})], [], 240, 760, 195);
  }

  steps.push({
    chapter: 'LayerNorm',
    title: 'Why normalise before each sublayer?',
    text: '<p>Look at the three rows of <span class="c-accent">X</span> and their summary numbers on the right. Each token vector has a different centre (<b>mean</b>) and a different spread (<b><span class="term">standard deviation</span></b>). "cat" averages 0.55, "the" only 0.20.</p>' +
      '<p>Deep inside a model this gets much worse: every block <i>adds</i> to the vectors, so by layer 12 some are many times larger than others (you will see this happen in the last chapter).</p>' +
      '<p><span class="term">LayerNorm</span> fixes it: for every token, separately, it shifts the vector to mean 0 and rescales it to spread 1. Attention and the FFN then always receive inputs on the same scale, which keeps training stable.</p>',
    scene: function () {
      return withMap('ln1', lnRow().concat([
        title('Each token vector has its own centre and spread'),
        note('LayerNorm will make every row have mean 0 and standard deviation 1 — without changing the pattern within the row.', 340, { w: 680 })
      ]));
    }
  });

  steps.push({
    chapter: 'LayerNorm',
    title: 'Step 1: the mean of one token\'s vector',
    text: '<p>Follow one row: <span class="c-orange">"cat"</span>, <code>[1.00, 0.10, 0.90, 0.20]</code>. LayerNorm works <b>across the row</b> — across the 4 dimensions of this one token.</p>' +
      '<p>First, its mean: add the four numbers and divide by 4.</p>' +
      '<div class="formula">μ = (1.00 + 0.10 + 0.90 + 0.20) / 4 = ' + f2(catMean) + '</div>',
    scene: function () {
      return withMap('ln1', lnRow({ hl: { rows: [1], tone: 'orange' }, focus: true }, true, false).concat([
        title('μ = average of the row'),
        work('μ = (1.00 + 0.10 + 0.90 + 0.20) / 4 = ' + f4(catMean), 350, { label: 'mean of the "cat" row' })
      ]));
    }
  });

  steps.push({
    chapter: 'LayerNorm',
    title: 'Step 2: how spread out is the row?',
    text: '<p>Subtract the mean from each number to get the <b>deviations</b>: how far each dimension sits from the centre. Then square them, average them (that is the <b>variance</b>), and take the square root (the <span class="term">standard deviation</span>).</p>' +
      '<div class="formula">σ² = (0.45² + 0.45² + 0.35² + 0.35²) / 4 = ' + f4(catVar) + '<br>σ = √(σ² + ε) = ' + f4(catStd) + '</div>' +
      '<p>ε (epsilon, 0.00001) is a tiny number added so we never divide by zero if a row happens to be all the same value.</p>',
    scene: function () {
      return withMap('ln1', lnRow({ hl: { rows: [1], tone: 'orange' }, focus: true }, false, true).concat([
        title('σ = how far the numbers sit from their mean'),
        S.vector({ key: 'dev', x: CX, y: 340, anchor: 'top', values: catDev, cell: 66, cellH: 36, tone: 'orange', digits: 2, label: 'deviations  x − μ', labels: DIM }),
        work('σ = √((0.45² + 0.45² + 0.35² + 0.35²)/4 + ε) = ' + f4(catStd), 455, { label: 'standard deviation of the "cat" row' })
      ]));
    }
  });

  steps.push({
    chapter: 'LayerNorm',
    title: 'Step 3: subtract the mean, divide by the spread',
    text: '<p>Divide every deviation by σ = ' + f4(catStd) + '. The "cat" row becomes <code>[' + L1[1].map(f2).join(', ') + ']</code>.</p>' +
      '<p>Check it: these four numbers average to 0 and their standard deviation is 1. The <i>pattern</i> survived — d0 and d2 are still high, d1 and d3 still low — but the absolute level and size are gone.</p>' +
      '<div class="note warn">LayerNorm does not squash values into [0, 1] or make them positive. Normalised values are typically between about −2 and +2, and half of them are negative.</div>',
    scene: function () {
      return withMap('ln1', lnRow({ hl: { rows: [1], tone: 'orange' }, focus: true }, false, false).concat([
        title('(x − μ) / σ  →  mean 0, spread 1'),
        S.vector({ key: 'dev', x: 420, y: 345, anchor: 'top', values: catDev, cell: 58, cellH: 36, tone: 'orange', digits: 2, label: 'x − μ', labels: DIM }),
        S.vector({ key: 'lncat', x: 790, y: 345, anchor: 'top', values: L1[1], cell: 58, cellH: 36, tone: 'purple', digits: 2, label: '(x − μ) / σ', labels: DIM }),
        S.arrow({ key: 'lnA', from: 'dev@right', to: 'lncat@left', tone: 'orange', label: '÷ ' + f2(catStd), gap: 10 }),
        note('Mean of the new row: 0.00. Standard deviation: 1.00. Same shape of pattern, standard size.', 470, { w: 680 })
      ]));
    }
  });

  steps.push({
    chapter: 'LayerNorm',
    title: 'All three rows, plus learned γ and β',
    text: '<p>Do the same to every row independently and you get <span class="c-purple">LN₁(X)</span>, still <b>(3, 4)</b>.</p>' +
      '<p>A real LayerNorm has one more step: multiply each dimension by a learned scale <b>γ</b> (gamma) and add a learned shift <b>β</b> (beta) — the <span class="term">gamma and beta</span> vectors, length 4 each. ' +
      'They let the model undo the normalisation where that helps. They start as γ = 1, β = 0, which is what we use, so LN₁(X) is just the normalised rows.</p>' +
      '<div class="note warn">LayerNorm normalises <b>each token (row)</b> over its features. It never mixes information between tokens — "the" is normalised using only the numbers of "the". (BatchNorm, common in image models, normalises each column across a batch instead.)</div>',
    code: 'import numpy as np\n\ndef layer_norm(x, gamma, beta, eps=1e-5):\n    mu  = x.mean(axis=-1, keepdims=True)  # per row\n    var = x.var(axis=-1, keepdims=True)   # per row\n    return gamma * (x - mu) / np.sqrt(var + eps) + beta\n\nX = np.array([[0.2,0.2,0.0,0.4],[1.0,0.1,0.9,0.2],[0.1,0.8,0.2,0.6]])\nL1 = layer_norm(X, np.ones(4), np.zeros(4))   # (3, 4)',
    codeTitle: 'LayerNorm in numpy',
    scene: function () {
      return withMap('ln1', lay([MX_X, ext(MX_L1, { cellFrom: 'X' })], ['→'], 250, 940, 180, ['lnOp']).concat([
        title('LN₁(X): every row now has mean 0 and spread 1'),
        S.vector({ key: 'gam', x: 420, y: 330, anchor: 'top', values: [1, 1, 1, 1], cell: 46, cellH: 32, tone: 'purple', label: 'γ (learned scale)', labels: DIM }),
        S.vector({ key: 'bet', x: 780, y: 330, anchor: 'top', values: [0, 0, 0, 0], cell: 46, cellH: 32, tone: 'purple', label: 'β (learned shift)', labels: DIM }),
        S.box({ key: 'work', x: CX, y: 455, anchor: 'top', w: 560, h: 50, text: 'LN(x) = γ · (x − μ) / σ + β', tone: 'purple', mono: true, size: 16, bold: true, label: 'per row' })
      ]));
    }
  });

  /* ---------------- chapter 3: the attention sublayer ---------------- */
  var MX_L1s = ext(MX_L1, { cell: 46, cellH: 32 });
  function qkvSpecs(focus) {
    var b = { cell: 50, cellH: 32, tone: 'purple', showShape: true, digits: 2 };
    return [
      ext(MX_L1s, focus ? { dim: true } : {}),
      ext(b, { key: 'Q', data: Q, label: 'Q = LN₁·Wq' }),
      ext(b, { key: 'K', data: K, label: 'K = LN₁·Wk' }),
      ext(b, { key: 'V', data: V, label: 'V = LN₁·Wv' })
    ];
  }

  steps.push({
    chapter: 'Attention sublayer',
    title: 'Queries, keys and values from the normalised rows',
    text: '<p>The attention sublayer now runs exactly as in lesson 05, but on <span class="c-purple">LN₁(X)</span> instead of raw X. Same weights <code>Wq, Wk, Wv</code> (each 4 × 2), so:</p>' +
      '<div class="formula">(3, 4) · (4, 2) → (3, 2) for each of Q, K, V</div>' +
      '<p>Because the input is now normalised, the numbers are different from lesson 05 — larger, centred around 0. That is fine; it is the same machinery.</p>' +
      '<div class="note">In lesson 05 we fed X straight into attention to keep the arithmetic friendly. Inside a real block, attention always sees the LayerNorm output.</div>',
    scene: function () {
      return withMap('att', lay(qkvSpecs(), ['→', '', ''], 240, 975, 200, ['qOp', 'qOp2', 'qOp3']).concat([
        title('LN₁(X) → Q, K, V  (each 3 × 2)'),
        note('Wq = [[1,0],[0,1],[1,0],[0,1]]   Wk = [[0,1],[1,0],[1,0],[0,1]]   Wv = [[1,0],[0,1],[0.5,0.5],[0,1]] — the same 4 × 2 weights as lesson 05.', 360, { w: 720, size: 13 })
      ]));
    }
  });

  var maskCells = [[0, 1], [0, 2], [1, 2]];
  var MX_P = { key: 'P', data: P, cell: 64, cellH: 36, tone: 'orange', label: 'causal attention weights', showShape: true, rowLabels: TOK, colLabels: TOK, digits: 2, heat: true, hl: { cells: maskCells, tone: 'red' } };

  steps.push({
    chapter: 'Attention sublayer',
    title: 'Causal attention weights',
    text: '<p>Scores <code>QKᵀ / √2</code>, the <span class="term">causal mask</span> (<span class="c-red">red</span>: future tokens, weight exactly 0), then a softmax per row — all from lessons 05–06. Each row sums to 1 and says how much that token listens to each token.</p>' +
      '<ul><li>"the" can only see itself: 100%.</li>' +
      '<li>"cat" puts ' + pct(P[1][1]) + ' on itself and ' + pct(P[1][0]) + ' on "the".</li>' +
      '<li>"sat" puts ' + pct(P[2][0]) + ' on "the".</li></ul>' +
      '<p>Shape: (3, 2) · (2, 3) → <b>(3, 3)</b> — one weight for every (query token, key token) pair.</p>',
    scene: function () {
      var specs = qkvSpecs(true);
      return withMap('att', [
        title('softmax(mask(QKᵀ / √2)): who listens to whom'),
        S.matrix(ext(specs[1], { x: 250, y: 78, anchor: 'tl', dim: true })),
        S.matrix(ext(specs[2], { x: 250, y: 226, anchor: 'tl', dim: true })),
        S.matrix(ext(specs[3], { x: 250, y: 374, anchor: 'tl' })),
        S.matrix(ext(MX_P, { x: 690, y: 210, anchor: 'center' })),
        S.arrow({ key: 'qkB', from: 'K@right', to: 'P@left', tone: 'muted', label: 'Q·Kᵀ/√2 → mask → softmax', labelDy: -14, gap: 10 }),
        note('Rows sum to 1. Red cells are the future — masked to 0 so no token can peek ahead.', 400, { x: 690, w: 480 })
      ]);
    }
  });

  steps.push({
    chapter: 'Attention sublayer',
    title: 'Weighted sum of values: O (3 × 2)',
    text: '<p>Each token\'s attention output is its weights times the value vectors: <code>O = P · V</code>, <b>(3, 3) · (3, 2) → (3, 2)</b>.</p>' +
      '<p>For <span class="c-orange">"cat"</span>: ' + f2(P[1][0]) + ' × V<sub>the</sub> + ' + f2(P[1][1]) + ' × V<sub>cat</sub> = <code>[' + O[1].map(f2).join(', ') + ']</code>. ' +
      'It is mostly cat\'s own value, with a little of "the" blended in.</p>' +
      '<p>This is the moment information crosses between tokens. Nowhere else in the block does a row get to see another row.</p>',
    scene: function () {
      var pv = lay([
        ext(MX_P, { cell: 56, hl: [{ cells: maskCells, tone: 'red' }, { rows: [1], tone: 'orange' }], focus: true }),
        { key: 'V', data: V, cell: 50, cellH: 36, tone: 'purple', showShape: true, digits: 2, label: 'V' },
        { key: 'O', data: O, cell: 56, cellH: 36, tone: 'orange', showShape: true, digits: 2, label: 'O = P·V', hl: { rows: [1], tone: 'orange' }, cellFrom: 'V' }
      ], ['·', '='], 240, 960, 200, ['pvOp', 'pvEq']);
      return withMap('att', pv.concat([
        title('O = P · V   (3 × 3) · (3 × 2) → (3 × 2)'),
        work(f2(P[1][0]) + ' × [' + V[0].map(f2).join(', ') + ']  +  ' + f2(P[1][1]) + ' × [' + V[1].map(f2).join(', ') + ']  =  [' + O[1].map(f2).join(', ') + ']', 380, { label: '"cat" row: a weighted average of value vectors', size: 13.5, w: 700 })
      ]));
    }
  });

  steps.push({
    chapter: 'Attention sublayer',
    title: 'Back to width 4: the output projection W_O',
    text: '<p>O is only 2 wide, but the token vectors are 4 wide. We cannot add a (3, 2) matrix to a (3, 4) one. So attention ends with one more learned matrix, the <span class="term">output projection</span> <span class="c-purple">W_O</span> (2 × 4):</p>' +
      '<div class="formula">O · W_O : (3, 2) · (2, 4) → (3, 4)</div>' +
      '<p>Our toy W_O simply copies each of the 2 numbers into two places at half size, so the "cat" row <code>[' + O[1].map(f2).join(', ') + ']</code> becomes <code>[' + AO[1].map(f2).join(', ') + ']</code>.</p>' +
      '<div class="note scale">With multi-head attention (lesson 06), h heads each produce (3, d_k). They are concatenated side by side into (3, h · d_k) — usually exactly d_model — and W_O (d_model × d_model) mixes the heads together. GPT-2 small: 12 heads × 64 = 768.</div>',
    code: '# all shapes for our toy: (3, d)\nQ, K, V = L1 @ Wq, L1 @ Wk, L1 @ Wv   # (3,2)\nS = Q @ K.T / np.sqrt(2)              # (3,3)\nS[np.triu_indices(3, k=1)] = -np.inf  # mask\nP = np.exp(S)\nP /= P.sum(-1, keepdims=True)         # softmax\nO = P @ V                             # (3,2)\nattn_out = O @ Wo                     # (3,4)',
    codeTitle: 'the attention sublayer',
    scene: function () {
      var r = lay([
        { key: 'O', data: O, cell: 56, cellH: 36, tone: 'purple', showShape: true, digits: 2, label: 'O', rowLabels: TOK },
        { key: 'Wo', data: Wo, cell: 46, cellH: 36, tone: 'purple', showShape: true, digits: 1, label: 'W_O (learned)' },
        { key: 'AO', data: AO, cell: 56, cellH: 36, tone: 'orange', showShape: true, digits: 2, label: 'attention output', cellFrom: 'O' }
      ], ['·', '='], 240, 970, 210, ['pvOp', 'pvEq']);
      return withMap('att', r.concat([
        title('O · W_O : (3 × 2) · (2 × 4) → (3 × 4)'),
        note('The attention output now has exactly the shape of X. That is not a coincidence — it has to, because next it gets added to X.', 380, { w: 700 })
      ]));
    }
  });

  /* ---------------- chapter 4: residual connections ---------------- */
  function addSpecs(hlCell) {
    var hl = hlCell ? { cells: [hlCell], tone: 'orange' } : null;
    var b = { cell: 44, cellH: 34, showShape: true, digits: 2 };
    return [
      ext(MX_X, ext(b, { hl: hl })),
      ext(b, { key: 'AO', data: AO, tone: 'orange', label: 'attention output', hl: hl }),
      ext(b, { key: 'H', data: H, tone: 'accent', label: 'H = X + attn', hl: hl, cellFrom: 'AO' })
    ];
  }

  steps.push({
    chapter: 'Residual connections',
    title: 'Add, don\'t replace: H = X + attention',
    text: '<p>Here is the first <span class="term">residual connection</span> (the orange skip line on the map). Instead of passing on only what attention produced, the block <b>adds</b> it to the original input:</p>' +
      '<div class="formula">H = X + Attention(LN₁(X))   (3, 4) + (3, 4) → (3, 4)</div>' +
      '<p>Element by element: "cat", d0 is <code>' + f2(X[1][0]) + ' + ' + f2(AO[1][0]) + ' = ' + f2(H[1][0]) + '</code>. Twelve additions, that is all.</p>' +
      '<p>Notice that X skipped past LayerNorm entirely: the normalised copy was only used to <i>compute</i> attention. What gets updated is the original, un-normalised X.</p>',
    scene: function () {
      return withMap(['add1', 'res'], lay(addSpecs([1, 0]), ['+', '='], 230, 975, 190, ['pvOp', 'pvEq']).concat([
        title('H = X + attention output'),
        work('H[cat][d0] = ' + f2(X[1][0]) + ' + ' + f2(AO[1][0]) + ' = ' + f2(H[1][0]), 330, { w: 460, label: 'one cell of twelve' }),
        note('Same shape in, same shape out — that is why W_O had to project back to width 4.', 430, { w: 680 })
      ]));
    }
  });

  steps.push({
    chapter: 'Residual connections',
    title: 'Why add? The sublayer only learns a change',
    text: '<p>Look at one token. The "cat" vector <span class="c-accent">before</span>, the <span class="c-orange">change</span> attention proposed, and the result <span class="c-accent">after</span>.</p>' +
      '<p>With the residual connection, attention does not have to reproduce everything that was already in the vector — it only has to produce a <b>delta</b>: "here is what I learned from the other tokens, add it on". ' +
      'If a block has nothing useful to add, it can output something close to 0 and the vector passes through untouched.</p>' +
      '<div class="note analogy">Editing a shared document with suggestions instead of retyping it. Each reviewer (sublayer) adds comments and edits on top of the draft; nobody has to rewrite the document from scratch, and nothing is lost if a reviewer has nothing to say.</div>',
    scene: function () {
      var b = { cell: 58, cellH: 38, digits: 2, labels: DIM };
      return withMap(['add1', 'res'], [
        title('x + Δx: the vector is updated, not replaced'),
        S.vector(ext(b, { key: 'vx', x: 250, y: 150, values: X[1], tone: 'accent', label: '"cat" before (row of X)' })),
        S.text({ key: 'vop1', x: 520, y: 197, anchor: 'center', text: '+', size: 26, bold: true, tone: 'muted' }),
        S.vector(ext(b, { key: 'vd', x: 550, y: 150, values: AO[1], tone: 'orange', label: 'Δ from attention' })),
        S.vector(ext(b, { key: 'vh', x: 400, y: 290, values: H[1], tone: 'accent', label: '"cat" after (row of H)', glow: true })),
        S.arrow({ key: 'vA1', from: 'vx@bottom', to: 'vh@top', tone: 'muted', gap: 8 }),
        S.arrow({ key: 'vA2', from: 'vd@bottom', to: 'vh@top', tone: 'orange', gap: 8 }),
        note('Without the "+", attention\'s 2 numbers per token would be everything the next layer gets — the original word identity would be thrown away.', 430, { w: 700 })
      ]);
    }
  });

  steps.push({
    chapter: 'Residual connections',
    title: 'A highway for gradients',
    text: '<p>The second reason is training. Backpropagation (Foundations lesson 06) sends gradients backwards through every layer. A block computes <code>y = x + f(x)</code>, so its derivative is:</p>' +
      '<div class="formula">∂y/∂x = 1 + ∂f/∂x</div>' +
      '<p>That <b>1</b> is the skip line: the gradient can travel straight back through every "+" unchanged (<span class="c-orange">orange</span>), no matter how many blocks there are. ' +
      'Without it, the gradient has to pass through every sublayer, getting multiplied by many small numbers, and the early layers barely learn — the <span class="term">vanishing gradient</span> problem.</p>' +
      '<div class="note">This is why transformers can be 96 blocks deep. Before residual connections (2015, ResNet), networks deeper than about 20 layers were very hard to train.</div>',
    scene: function () {
      var out = [title('The "+" lets the gradient skip every sublayer')];
      var xs = [320, 480, 640, 800];
      xs.forEach(function (x, i) {
        out.push(S.box({ key: 'gh.b' + i, x: x, y: 330, anchor: 'center', w: 120, h: 56, text: 'block ' + (i + 1) + '\nf(x)', tone: 'purple', size: 13 }));
        out.push(S.token({ key: 'gh.p' + i, x: x + 40, y: 230, anchor: 'center', text: '+', tone: 'neutral', bold: true, size: 14 }));
        out.push(S.arrow({ key: 'gh.d' + i, points: [[x - 40, 232], [x - 40, 302]], tone: 'muted' }));
        out.push(S.arrow({ key: 'gh.u' + i, points: [[x + 40, 302], 'gh.p' + i + '@bottom'], tone: 'muted' }));
      });
      out.push(S.arrow({ key: 'gh.fw', points: [[250, 230], [970, 230]], tone: 'muted', width: 2, allowOverlap: true }));
      out.push(S.text({ key: 'gh.fl', x: 970, y: 250, anchor: 'tr', text: 'forward', size: 12.5, tone: 'muted' }));
      out.push(S.arrow({ key: 'gh.bw', points: [[970, 170], [250, 170]], tone: 'orange', width: 3.5, flow: true, label: 'backward along the skip line: gradient × 1 at every "+"', labelDy: -14 }));
      out.push(S.arrow({ key: 'gh.bw2', points: [[970, 420], [250, 420]], tone: 'red', width: 2, dashed: true, label: 'backward through the sublayers only: × ∂f/∂x each time — can shrink to nothing', labelDy: 18 }));
      out.push(note('Our toy has 1 block, so this does not matter for it. GPT-3 has 96 — it matters a lot.', 500, { w: 700 }));
      return withMap('res', out);
    }
  });

  steps.push({
    chapter: 'Residual connections',
    title: 'The residual stream',
    text: '<p>Put the two ideas together and a cleaner picture of the whole model appears. There is one main channel, the <span class="term">residual stream</span> — the (3, 4) matrix — running straight from the embeddings to the output.</p>' +
      '<p>Every sublayer does the same two things: it <b>reads</b> from the stream (through a LayerNorm) and <b>writes</b> its result back by adding it. Attention writes "what I gathered from other tokens"; the FFN writes "what I worked out about this token".</p>' +
      '<div class="note key">The block never replaces the stream. After 12 blocks, the vector for a token is its original embedding plus 24 accumulated updates.</div>',
    scene: function () {
      var out = [title('Sublayers read from the stream and add back into it')];
      var names = ['attn 1', 'FFN 1', 'attn 2', 'FFN 2'];
      var xs = [340, 510, 680, 850];
      out.push(S.arrow({ key: 'rs.s', points: [[240, 340], [970, 340]], tone: 'accent', width: 7, flow: true, label: 'residual stream  (3 × 4)', labelDy: 24 }));
      xs.forEach(function (x, i) {
        out.push(S.box({ key: 'rs.b' + i, x: x, y: 200, anchor: 'center', w: 110, h: 50, text: names[i], tone: 'purple', bold: true }));
        out.push(S.arrow({ key: 'rs.r' + i, points: [[x - 30, 334], [x - 30, 226]], tone: 'muted', label: i === 0 ? 'read (LN)' : null, labelDx: -36 }));
        out.push(S.arrow({ key: 'rs.w' + i, points: [[x + 30, 226], [x + 30, 334]], tone: 'orange', width: 2.5, label: i === 0 ? 'write (+)' : null, labelDx: 34 }));
      });
      out.push(S.region({ key: 'rs.k1', x: 270, y: 150, w: 320, h: 125, title: 'block 1', tone: 'purple' }));
      out.push(S.region({ key: 'rs.k2', x: 610, y: 150, w: 320, h: 125, title: 'block 2', tone: 'purple' }));
      out.push(note('Reading happens through a LayerNorm; writing is a plain "+". The stream itself is never normalised inside the stack.', 430, { w: 700 }));
      return withMap('res', out);
    }
  });

  /* ---------------- chapter 5: feed-forward network ---------------- */
  var MX_H = { key: 'H', data: H, cell: 50, cellH: 34, tone: 'accent', label: 'H', showShape: true, rowLabels: TOK, digits: 2 };
  var MX_L2 = { key: 'L2', data: L2, cell: 50, cellH: 34, tone: 'purple', label: 'LN₂(H)', showShape: true, rowLabels: TOK, digits: 2 };

  steps.push({
    chapter: 'Feed-forward network',
    title: 'Normalise again: LN₂(H)',
    text: '<p>The second half of the block starts exactly like the first: a LayerNorm (with its own γ and β) on the current stream <span class="c-accent">H</span>. Same recipe, row by row: subtract the mean, divide by the spread.</p>' +
      '<p>Shape is unchanged: <b>(3, 4) → (3, 4)</b>. The FFN will only ever see <span class="c-purple">LN₂(H)</span>; H itself waits on the skip line to be added to at the end.</p>',
    scene: function () {
      return withMap('ln2', lay([MX_H, ext(MX_L2, { cellFrom: 'H' })], ['→'], 250, 940, 200, ['lnOp']).concat([
        title('LN₂(H): the FFN\'s input, one row at a time'),
        note('Check one row: "cat" in H is [' + H[1].map(f2).join(', ') + '], mean ' + f2(mean(H[1])) + ' — after LN₂ it is [' + L2[1].map(f2).join(', ') + '], mean 0, spread 1.', 360, { w: 700 })
      ]));
    }
  });

  /* FFN layout: LN2 on the left, W1 above, Z below W1 */
  var W1S = { key: 'W1', data: W1, cell: 46, cellH: 28, gap: 3, tone: 'purple', label: 'W₁ (learned)  4 × 8', digits: 1, cellSize: 12.5 };
  var ZS = { key: 'Z', data: Z, cell: 46, cellH: 34, gap: 3, tone: 'orange', label: 'Z = LN₂(H) · W₁', showShape: true, digits: 2, cellSize: 12.5 };
  var W1X = 520, W1Y = 64;
  function ffnGrid(opts) {
    opts = opts || {};
    var gW = S.matrixGeom(ext(W1S, { x: W1X, y: W1Y }));
    var zy = gW.y + gW.h + 22;
    var gZ = S.matrixGeom(ext(ZS, { x: W1X, y: zy }));
    var l2 = ext(MX_L2, { cell: 46, cellH: 34, gap: 3 });
    var gL = S.matrixGeom(ext(l2, { x: 0, y: 0 }));
    var ly = gZ.body.y - (gL.body.y - gL.y);
    var out = [
      S.matrix(ext(l2, { x: W1X - 30 - gL.w, y: ly, hl: opts.lHl, focus: !!opts.lHl })),
      S.matrix(ext(W1S, { x: W1X, y: W1Y, hl: opts.wHl, focus: !!opts.wHl })),
      S.matrix(ext(ZS, { x: W1X, y: zy, label: opts.zLabel || ZS.label, tone: opts.zTone || ZS.tone, data: opts.zData || Z, hl: opts.zHl, focus: opts.zFocus, cellFrom: opts.zFrom }))
    ];
    out.push(S.text({ key: 'ffOp', x: W1X - 15, y: gZ.body.cy, anchor: 'center', text: '·', size: 26, bold: true, tone: 'muted' }));
    return { list: out, bottom: gZ.y + gZ.h };
  }

  steps.push({
    chapter: 'Feed-forward network',
    title: 'Expand: 4 dimensions → 8',
    text: '<p>The <span class="term">feed-forward network</span> is a tiny two-layer neural network — the same kind as in the Foundations section. Its first layer multiplies by <span class="c-purple">W₁</span> and makes each token vector <b>wider</b>:</p>' +
      '<div class="formula">(3, 4) · (4, 8) → (3, 8)</div>' +
      '<p>8 is <span class="term">d_ff</span>, the hidden width, and it is almost always 4 × d_model. Each of the 8 columns of W₁ is one "detector" that asks: how strongly does this token\'s vector match my pattern?</p>' +
      '<p>Read the layout like a multiplication table: row <i>i</i> of LN₂(H) meets column <i>j</i> of W₁ above, and their dot product lands in Z directly below that column.</p>',
    scene: function () {
      var g = ffnGrid({ zFrom: 'W1' });
      return withMap('ffn', g.list.concat([title('First layer: widen every token vector to d_ff = 8')]));
    }
  });

  var zprod = col(W1, 0).map(function (w, k) { return L2[1][k] * w; });
  steps.push({
    chapter: 'Feed-forward network',
    title: 'One hidden unit, by hand',
    text: '<p>Take <span class="c-orange">"cat"</span> (row 1 of LN₂(H)) and hidden unit 0 (column 0 of W₁). Multiply pairwise and add — the dot product from lesson 1:</p>' +
      '<div class="formula">[' + L2[1].map(f2).join(', ') + ']<br>· [' + col(W1, 0).map(function (v) { return v.toFixed(1); }).join(', ') + ']<br>= ' + zprod.map(f2).join(' + ') + ' = ' + f2(Z[1][0]) + '</div>' +
      '<p>A large positive value means "cat" strongly matches unit 0\'s pattern (high d0 and d2, low d3). There are 24 of these dot products in Z — 3 tokens × 8 units.</p>' +
      '<div class="note">Real FFN layers also add a bias vector b₁ (and b₂ later). Ours are zero to keep the arithmetic visible.</div>',
    scene: function () {
      var g = ffnGrid({ lHl: { rows: [1], tone: 'orange' }, wHl: { cols: [0], tone: 'orange' }, zHl: { cells: [[1, 0]], tone: 'orange' }, zFocus: true });
      return withMap('ffn', g.list.concat([
        title('Z[cat][0] = row "cat" · column 0'),
        work(zprod.map(f2).join(' + ') + ' = ' + f2(Z[1][0]), g.bottom + 30, { w: 520, label: 'products, then sum (rounded to 2 dp)' })
      ]));
    }
  });

  steps.push({
    chapter: 'Feed-forward network',
    title: 'ReLU: negatives become 0',
    text: '<p>Between the two layers sits a non-linearity. We use <span class="term">ReLU</span>: <code>max(0, z)</code>. The ' + negZcount + ' <span class="c-red">red</span> cells were negative and are now 0; the positive ones pass through untouched.</p>' +
      '<p>Why bother? Without it, two matrix multiplies in a row collapse into one (W₁·W₂ is just another matrix), and the FFN could only compute linear functions. ReLU lets each hidden unit act like a switch: <b>on</b> when its pattern is present, <b>off</b> otherwise.</p>' +
      '<p>Notice that each token switches on a different set of units: "the" and "sat" mostly light up units 1 and 3, while "cat" lights up 0 and 2. Different tokens, different switches.</p>' +
      '<div class="note scale">GPT-2 uses GELU, a smooth version of ReLU. Llama and most newer models use SwiGLU, which has a third weight matrix that gates the hidden units — but the expand → non-linearity → contract shape is the same.</div>',
    scene: function () {
      var zeros = [];
      R.forEach(function (r, i) { r.forEach(function (v, j) { if (v === 0) zeros.push([i, j]); }); });
      var g = ffnGrid({ zData: R, zHl: { cells: zeros, tone: 'red' }, zLabel: 'ReLU(Z) = max(0, Z)', zTone: 'neutral' });
      return withMap('ffn', g.list.concat([
        title('ReLU switches each hidden unit on or off'),
        work('ReLU(z) = max(0, z):   ' + f2(Z[0][0]) + ' → 0     ' + f2(Z[0][1]) + ' → ' + f2(R[0][1]), g.bottom + 30, { w: 560, label: 'two cells of the "the" row', tone: 'red' })
      ]));
    }
  });

  /* contraction layout: R on the left, W2 above-right, F below W2 */
  var W2S = { key: 'W2', data: W2, cell: 46, cellH: 24, gap: 3, tone: 'purple', label: 'W₂ (learned)  8 × 4', digits: 1, cellSize: 12 };
  var RS = { key: 'Z', data: R, cell: 42, cellH: 34, gap: 3, tone: 'orange', label: 'ReLU(Z)', showShape: true, rowLabels: TOK, digits: 2, cellSize: 12 };
  var FS = { key: 'F', data: clean(F), cell: 50, cellH: 34, gap: 3, tone: 'orange', label: 'FFN output = ReLU(Z)·W₂', showShape: true, digits: 2 };
  function contractGrid(opts) {
    opts = opts || {};
    var wx = 700, wy = 58;
    var gW = S.matrixGeom(ext(W2S, { x: wx, y: wy }));
    var fy = gW.y + gW.h + 22;
    var gF = S.matrixGeom(ext(FS, { x: wx, y: fy }));
    var gR = S.matrixGeom(ext(RS, { x: 0, y: 0 }));
    var ry = gF.body.y - (gR.body.y - gR.y);
    return {
      list: [
        S.matrix(ext(RS, { x: wx - 30 - gR.w, y: ry, hl: opts.rHl, focus: !!opts.rHl })),
        S.matrix(ext(W2S, { x: wx, y: wy })),
        S.matrix(ext(FS, { x: wx, y: fy, hl: opts.fHl, focus: !!opts.fHl, cellFrom: opts.fFrom })),
        S.text({ key: 'ffOp', x: wx - 15, y: gF.body.cy, anchor: 'center', text: '·', size: 26, bold: true, tone: 'muted' })
      ],
      bottom: gF.y + gF.h
    };
  }

  steps.push({
    chapter: 'Feed-forward network',
    title: 'Contract: 8 dimensions → 4',
    text: '<p>The second layer multiplies by <span class="c-purple">W₂</span> and brings each token back to width d_model:</p>' +
      '<div class="formula">(3, 8) · (8, 4) → (3, 4)</div>' +
      '<p>Each row of W₂ says what a hidden unit <i>writes</i> into the 4 dimensions when it is switched on. Only the active (non-zero) units contribute, so the output for each token is a sum of the "write vectors" of the units it switched on.</p>' +
      '<p>For "cat": units 0, 2, 4 and 6 are on, giving <code>[' + F[1].map(f2).join(', ') + ']</code>.</p>',
    code: 'Z = L2 @ W1            # (3,8)  expand\nRz = np.maximum(0, Z)   # ReLU\nffn_out = Rz @ W2       # (3,4)  contract',
    codeTitle: 'the feed-forward sublayer',
    scene: function () {
      var g = contractGrid({ fFrom: 'W2' });
      return withMap('ffn', g.list.concat([
        title('Second layer: back to d_model = 4'),
        note('Expand → switch → contract. The FFN holds twice as many parameters as attention: 2 × 4 × 8 = 64 here, 2 × 768 × 3072 ≈ 4.7 million per block in GPT-2 small.', g.bottom + 26, { w: 720, size: 13 })
      ]));
    }
  });

  steps.push({
    chapter: 'Feed-forward network',
    title: 'Each token on its own',
    text: '<p>Highlight one row of ReLU(Z) and the matching row of the output: the <span class="c-orange">"cat"</span> output depends <b>only</b> on the "cat" row. Changing "the" or "sat" would not move a single number in it.</p>' +
      '<p>So the FFN is the same little network applied 3 times, once per token — in practice as one matrix multiply over all rows at once, which is why it is fast on a GPU.</p>' +
      '<div class="note warn">"Position-wise" or "token-wise" in papers means exactly this: the FFN is shared across positions but never mixes them. If a token needs information from another token, it must have gathered it in the attention step before.</div>',
    deeper: '<p>A useful way to think about the FFN: each column of W₁ is a <b>key</b> (a pattern to detect) and the matching row of W₂ is a <b>value</b> (what to write when that pattern is seen). Research on real models finds individual FFN units that fire on things like "inside a quotation" or "a city name", and write facts associated with them. Much of what an LLM "knows" is thought to be stored in these FFN weights.</p>',
    scene: function () {
      var g = contractGrid({ rHl: { rows: [1], tone: 'orange' }, fHl: { rows: [1], tone: 'orange' } });
      return withMap('ffn', g.list.concat([
        title('Row "cat" in → row "cat" out, nothing else involved'),
        note('Attention mixes rows. The FFN mixes columns within a row. A block needs both.', g.bottom + 26, { w: 700 })
      ]));
    }
  });

  steps.push({
    chapter: 'Feed-forward network',
    title: 'Second residual: Y = H + FFN',
    text: '<p>The FFN\'s output is added onto the stream, exactly like attention\'s was. This is the second skip line on the map:</p>' +
      '<div class="formula">Y = H + FFN(LN₂(H))   (3, 4) + (3, 4) → (3, 4)</div>' +
      '<p>For "cat", d0: <code>' + f2(H[1][0]) + ' + ' + f2(F[1][0]) + ' = ' + f2(Y[1][0]) + '</code>. ' +
      'Where the FFN wrote 0 (e.g. "cat", d3), the stream passes through unchanged.</p>',
    scene: function () {
      var b = { cell: 44, cellH: 34, showShape: true, digits: 2, hl: { cells: [[1, 0]], tone: 'orange' } };
      return withMap(['add2', 'res'], lay([
        ext(MX_H, b),
        ext(b, { key: 'F', data: clean(F), tone: 'orange', label: 'FFN output' }),
        ext(b, { key: 'Y', data: Y, tone: 'green', label: 'Y = H + FFN', cellFrom: 'F' })
      ], ['+', '='], 230, 975, 190, ['pvOp', 'pvEq']).concat([
        title('Y = H + FFN output'),
        work('Y[cat][d0] = ' + f2(H[1][0]) + ' + ' + f2(F[1][0]) + ' = ' + f2(Y[1][0]), 330, { w: 460, label: 'one cell of twelve' })
      ]));
    }
  });

  steps.push({
    chapter: 'Feed-forward network',
    title: 'The block\'s output',
    text: '<p>That is one complete transformer block. <span class="c-accent">X</span> went in, <span class="c-green">Y</span> comes out — and both are <b>(3, 4)</b>.</p>' +
      '<p>Same shape, but different meaning: each row of Y is no longer just "this word at this position". The "sat" row has absorbed information from "the" and "cat" (attention), and has been transformed by the FFN. Two updates were added to each row.</p>' +
      '<div class="formula">H = X + Attn(LN₁(X))<br>Y = H + FFN(LN₂(H))</div>',
    scene: function () {
      return withMap(['in', 'out'], lay([
        ext(MX_X, { cell: 56, cellH: 36, colLabels: DIM }),
        { key: 'Y', data: Y, cell: 56, cellH: 36, tone: 'green', label: 'Y', showShape: true, rowLabels: TOK, colLabels: DIM, digits: 2 }
      ], ['→'], 250, 960, 200, ['lnOp']).concat([
        title('X (3 × 4)  →  one block  →  Y (3 × 4)'),
        S.box({ key: 'work', x: CX, y: 340, anchor: 'top', w: 640, h: 50, text: 'Y − X = attention update + FFN update', tone: 'orange', mono: true, size: 15, bold: true, label: 'what the block contributed' }),
        note('Because the output has the input\'s shape, it can be fed straight into another block. That is the last chapter.', 440, { w: 700 })
      ]));
    }
  });

  /* ---------------- chapter 6: stacking ---------------- */
  steps.push({
    chapter: 'Stacking N blocks',
    title: 'Stack them: the output of one block is the input of the next',
    text: '<p>Since a block maps (3, 4) → (3, 4), you can chain as many as you like. Block 2 takes Y from block 1 as its X, block 3 takes block 2\'s output, and so on up to block N.</p>' +
      '<p>Every block has the same <i>structure</i> but its <b>own weights</b> — its own Wq, Wk, Wv, W_O, W₁, W₂ and two pairs of γ, β. Early blocks tend to handle local, surface patterns; later ones build up more abstract features.</p>' +
      '<div class="note">On the next step we stack our toy block, re-using the same toy weights each time just to see what happens to the numbers. A real model would have different weights in each layer.</div>',
    scene: function () {
      var out = [title('N blocks in a row, each with its own weights')];
      var xs = [355, 500, 645, 845];
      out.push(S.token({ key: 'st.in', x: 250, y: 260, anchor: 'center', text: 'X', tone: 'accent', size: 16, bold: true }));
      ['block 1', 'block 2', 'block 3', 'block N'].forEach(function (t, i) {
        out.push(S.box({ key: 'st.b' + i, x: xs[i], y: 260, anchor: 'center', w: 110, h: 66, text: t, tone: 'purple', bold: true, sub: 'weights θ' + (i < 3 ? (i + 1) : 'N') }));
      });
      out.push(S.text({ key: 'st.dots', x: 745, y: 260, anchor: 'center', text: '· · ·', size: 22, tone: 'purple' }));
      out.push(S.token({ key: 'st.out', x: 950, y: 260, anchor: 'center', text: 'Y', tone: 'green', size: 16, bold: true }));
      out.push(S.arrow({ key: 'st.a0', from: 'st.in', to: 'st.b0', tone: 'muted', flow: true }));
      out.push(S.arrow({ key: 'st.a1', from: 'st.b0', to: 'st.b1', tone: 'muted', flow: true, label: '3×4', labelDy: -12 }));
      out.push(S.arrow({ key: 'st.a2', from: 'st.b1', to: 'st.b2', tone: 'muted', flow: true, label: '3×4', labelDy: -12 }));
      out.push(S.arrow({ key: 'st.a3', from: 'st.b3', to: 'st.out', tone: 'muted', flow: true }));
      out.push(note('Every arrow carries a (3 × 4) matrix — the residual stream. The model\'s depth is just how many blocks it pushes the stream through.', 400, { w: 720 }));
      return withMap([], out);
    }
  });

  steps.push({
    chapter: 'Stacking N blocks',
    title: 'Try it: the residual stream grows with depth',
    text: '<p>Drag the slider to push our toy sentence through 1 to 12 blocks. The bars show the size (length) of each token\'s vector in the stream; the matrices show the stream itself and the same stream after a final LayerNorm.</p>' +
      '<p>Watch the stream grow: every block <b>adds</b> something and nothing ever subtracts the old content, so the vectors get longer layer after layer. Real models show the same steady growth.</p>' +
      '<p>That is exactly why each sublayer reads through a LayerNorm, and why there is one <b>final LayerNorm</b> after the last block: whatever the size of the stream, what gets used is always back on a standard scale (right-hand matrix).</p>',
    scene: function (S2, ctx) {
      var N = ctx.state.N == null ? 1 : ctx.state.N;
      var Yn = STACK[N];
      var norms = Yn.map(norm);
      return withMap([], [
        title('Push "the cat sat" through N blocks'),
        S.html({
          key: 'ui', x: 240, y: 76, w: 330, h: 84,
          html: '<div style="font-size:14px;font-weight:600;margin-bottom:6px">number of blocks N = <span id="nv">1</span></div>' +
            '<input id="nslider" type="range" min="0" max="12" step="1" value="1" style="width:100%">' +
            '<div style="font-size:12px;color:var(--muted);margin-top:3px">0 = the raw input X · 12 = GPT-2 small depth</div>'
        }),
        S.bars({ key: 'nb', x: 640, y: 70, w: 320, h: 190, values: norms, labels: TOK, max: 25, tone: 'accent', digits: 2, label: 'length of each token vector |row|' }),
        S.matrix({ key: 'Yn', x: 240, y: 330, data: Yn, cell: 58, cellH: 34, tone: 'accent', label: 'residual stream after N blocks', showShape: true, rowLabels: TOK, digits: 2 }),
        S.matrix({ key: 'Yln', x: 640, y: 330, data: ln(Yn), cell: 58, cellH: 34, tone: 'green', label: 'after final LayerNorm', showShape: true, digits: 2 }),
        note('Left matrix: grows without limit. Right matrix: always mean 0, spread 1 per row.', 515, { w: 700 })
      ]);
    },
    onEnter: function (ctx) {
      var el = ctx.el('ui');
      if (!el) return;
      var slider = el.querySelector('#nslider');
      var out = el.querySelector('#nv');
      if (!slider) return;
      var N = ctx.state.N == null ? 1 : ctx.state.N;
      slider.value = String(N);
      out.textContent = String(N);
      function onInput() {
        ctx.state.N = parseInt(slider.value, 10);
        out.textContent = String(ctx.state.N);
        ctx.refresh();
      }
      slider.addEventListener('input', onInput);
      return function () { slider.removeEventListener('input', onInput); };
    }
  });

  var lastLn = ln(Y)[2];
  steps.push({
    chapter: 'Stacking N blocks',
    title: 'After the last block: final LayerNorm, then logits',
    text: '<p>When the stream leaves the last block, the model applies the <b>final LayerNorm</b> and then uses only what it needs. To predict the next token after "the cat sat", it takes the <b>last row</b> — the "sat" position, which (thanks to the causal attention in every block) has seen the whole sentence.</p>' +
      '<p>That one normalised 4-number vector is multiplied by an <b>unembedding</b> matrix (4 × 8, one column per vocabulary token) to give 8 logits — one score per word. Turning those into a chosen token is lesson 08.</p>' +
      '<p>With our single toy block, the final-LayerNormed "sat" vector would be <code>[' + lastLn.map(f2).join(', ') + ']</code>.</p>',
    scene: function () {
      return withMap('out', [
        title('Last row → final LayerNorm → logits over the vocabulary'),
        S.matrix({ key: 'Yn', x: 240, y: 150, data: Y, cell: 50, cellH: 34, tone: 'green', label: 'Y (last block output)', showShape: true, rowLabels: TOK, digits: 2, hl: { rows: [2], tone: 'orange' }, focus: true }),
        S.vector({ key: 'lastv', x: 560, y: 220, values: lastLn, cell: 50, cellH: 34, tone: 'orange', digits: 2, label: 'LN_final("sat")', showShape: '1 × 4' }),
        S.box({ key: 'unemb', x: 900, y: 245, anchor: 'center', w: 150, h: 60, text: '· W_unembed\n(4 × 8)', tone: 'purple', size: 13.5 }),
        S.box({ key: 'logits', x: 900, y: 380, anchor: 'center', w: 150, h: 54, text: '8 logits\n→ lesson 08', tone: 'green', size: 13.5 }),
        S.arrow({ key: 'lA1', from: 'Yn@right', to: 'lastv@left', tone: 'orange', label: 'take row "sat"', labelDy: -14, gap: 10 }),
        S.arrow({ key: 'lA2', from: 'lastv@right', to: 'unemb@left', tone: 'muted', gap: 8 }),
        S.arrow({ key: 'lA3', from: 'unemb@bottom', to: 'logits@top', tone: 'muted', flow: true }),
        note('During training every row predicts its own next token at once ("the"→"cat", "cat"→"sat", …). At generation time only the last row is needed.', 460, { w: 720 })
      ]);
    }
  });

  steps.push({
    chapter: 'Stacking N blocks',
    title: 'Pre-norm vs post-norm',
    text: '<p>If you read the original 2017 "Attention Is All You Need" paper, the block looks slightly different. It puts the LayerNorm <i>after</i> the add, on the main path: <span class="term">post-norm</span>.</p>' +
      '<p>GPT-2 and almost every LLM since use <span class="term">pre-norm</span>, the version in this lesson: LayerNorm sits on the side branch, before the sublayer, and the residual stream itself is never normalised.</p>' +
      '<p>Why it won: in post-norm the gradient has to pass through a LayerNorm at every block on its way back, so the clean "× 1" highway from the residual chapter is broken. Pre-norm keeps the highway intact, so deep stacks train stably without delicate learning-rate warm-up tricks.</p>',
    scene: function () {
      function col2(pref, x, items, tones) {
        var out = [];
        var ys = [130, 195, 260, 325];
        items.forEach(function (t, i) {
          out.push(S.box({ key: pref + i, x: x, y: ys[i], anchor: 'center', w: 150, h: 40, text: t, tone: tones[i], size: 13.5, bold: t === '+' }));
          if (i) out.push(S.arrow({ key: pref + 'a' + i, from: pref + (i - 1) + '@bottom', to: pref + i + '@top', tone: 'muted', gap: 3 }));
        });
        return out;
      }
      var out = [title('Where the LayerNorm sits: two layouts')];
      out = out.concat(col2('po', 420, ['x', 'sublayer', '+', 'LayerNorm'], ['accent', 'purple', 'neutral', 'orange']));
      out = out.concat(col2('pr', 780, ['x', 'LayerNorm', 'sublayer', '+'], ['accent', 'orange', 'purple', 'neutral']));
      out.push(S.arrow({ key: 'po.sk', points: ['po0@left', [320, 130], [320, 260], 'po2@left'], tone: 'muted', dashed: true }));
      out.push(S.arrow({ key: 'pr.sk', points: ['pr0@left', [680, 130], [680, 325], 'pr3@left'], tone: 'orange', width: 2.5 }));
      out.push(S.text({ key: 'po.t', x: 420, y: 380, anchor: 'top', text: 'post-norm (2017)\nLN(x + Sublayer(x))', size: 14, tone: 'muted', cls: 'center', mono: true }));
      out.push(S.text({ key: 'pr.t', x: 780, y: 380, anchor: 'top', text: 'pre-norm (GPT-2 onward)\nx + Sublayer(LN(x))', size: 14, tone: 'orange', cls: 'center', mono: true, bold: true }));
      out.push(note('Same parts, different order. The pre-norm skip line (orange) goes from input to output with nothing in the way.', 480, { w: 720 }));
      return withMap('res', out);
    }
  });

  steps.push({
    chapter: 'Stacking N blocks',
    title: 'Real sizes',
    text: '<p>Our toy block has <b>' + toyParams + '</b> learned numbers: Wq, Wk, Wv (24), W_O (8), W₁ (32), W₂ (32) and two LayerNorms (16).</p>' +
      '<p>A real block is the same structure scaled up. With d_ff = 4 × d_model, attention has about <b>4 · d²</b> parameters (Wq, Wk, Wv, W_O) and the FFN about <b>8 · d²</b>, so roughly <b>12 · d²</b> per block.</p>' +
      '<div class="note scale">GPT-2 small: d = 768 → ' + (gpt2Block / 1e6).toFixed(2) + ' million parameters per block, × 12 blocks ≈ ' + (gpt2Block * 12 / 1e6).toFixed(0) + ' million. Add the 50,257 × 768 embedding table (≈ 39 million) and you get the famous 124 million. Two thirds of every block is the FFN.</div>',
    scene: function () {
      var rows = [
        ['model', 'd_model', 'blocks', 'heads', 'd_ff', 'params'],
        ['our toy', '4', '1', '1', '8', String(toyParams)],
        ['GPT-2 small', '768', '12', '12', '3,072', '124 M'],
        ['GPT-3', '12,288', '96', '96', '49,152', '175 B'],
        ['Llama 3 8B', '4,096', '32', '32', '14,336*', '8 B']
      ];
      var html = '<table style="width:100%;border-collapse:collapse;font-size:15px">' + rows.map(function (r, i) {
        return '<tr>' + r.map(function (c, j) {
          var st = 'padding:9px 10px;border-bottom:1px solid var(--line, rgba(128,128,128,.3));text-align:' + (j ? 'right' : 'left') + ';';
          if (i === 0) st += 'font-weight:700;color:var(--muted);font-size:13px;';
          if (i === 1) st += 'color:var(--orange, #e8590c);font-weight:600;';
          if (j === 0 && i) st += 'font-weight:600;';
          return '<td style="' + st + '">' + c + '</td>';
        }).join('') + '</tr>';
      }).join('') + '</table>';
      return withMap([], [
        title('Same block, very different sizes'),
        S.html({ key: 'tbl', x: 250, y: 80, w: 700, h: 280, html: html }),
        S.bars({ key: 'pb', x: 330, y: 380, w: 520, h: 120, values: [4 * 768 * 768 / 1e6, 2 * 768 * 3072 / 1e6], labels: ['attention (4d²)', 'FFN (8d²)'], max: 5, tone: 'purple', digits: 2, label: 'GPT-2 small, millions of parameters per block', barW: 120 }),
        S.text({ key: 'tblN', x: 600, y: 562, anchor: 'top', text: '* Llama uses SwiGLU (three FFN matrices) and grouped-query attention, so its per-block count is not exactly 12·d².', size: 12, tone: 'muted', cls: 'center' })
      ]);
    }
  });

  var CODE = [
    'import torch.nn as nn',
    '',
    'class Block(nn.Module):',
    '    def __init__(self, d_model=768, n_heads=12, d_ff=3072):',
    '        super().__init__()',
    '        self.ln1  = nn.LayerNorm(d_model)',
    '        self.attn = nn.MultiheadAttention(d_model, n_heads,',
    '                                          batch_first=True)',
    '        self.ln2  = nn.LayerNorm(d_model)',
    '        self.ffn  = nn.Sequential(nn.Linear(d_model, d_ff),',
    '                                  nn.GELU(),',
    '                                  nn.Linear(d_ff, d_model))',
    '',
    '    def forward(self, x, causal_mask):',
    '        h = self.ln1(x)',
    '        x = x + self.attn(h, h, h, attn_mask=causal_mask)[0]',
    '        x = x + self.ffn(self.ln2(x))',
    '        return x',
    '',
    'blocks = nn.ModuleList([Block() for _ in range(12)])'
  ].join('\n');

  steps.push({
    chapter: 'Stacking N blocks',
    title: 'The whole block in PyTorch',
    text: '<p>Everything in this lesson, in about 15 lines of real PyTorch, with GPT-2 small\'s sizes.</p>' +
      '<ul><li>Lines 6–12: the four learned pieces — two LayerNorms, attention (which contains Wq, Wk, Wv and W_O), and the FFN (W₁, GELU, W₂).</li>' +
      '<li>Lines 15–17 (highlighted): the forward pass. It is literally the two formulas: <code>x = x + attn(ln1(x))</code>, <code>x = x + ffn(ln2(x))</code>. The <code>x +</code> is the residual connection.</li>' +
      '<li>Line 20: stack 12 of them.</li></ul>' +
      '<p><code>x</code> has shape <b>(batch, tokens, d_model)</b> going in and coming out — our (3, 4) with a batch dimension in front.</p>',
    scene: function () {
      return withMap([], [
        title('class Block — the map on the left, as code'),
        S.code({ key: 'code', x: 240, y: 70, w: 740, h: 460, title: 'block.py', lang: 'py', hl: [15, 16, 17], code: CODE })
      ]);
    }
  });

  /* ================= create ================= */
  LV.create({
    glossary: glossary,
    steps: steps,
    summary: [
      'A <b>transformer block</b> is two sublayers, each wrapped the same way: <code>H = X + Attn(LN₁(X))</code>, then <code>Y = H + FFN(LN₂(H))</code>.',
      '<b>LayerNorm</b> rescales each token vector on its own to mean 0 and spread 1 (then learned γ, β), so every sublayer sees inputs on a steady scale.',
      '<b>Attention</b> is the only step where tokens exchange information; the output projection W_O brings it back to width d_model.',
      'The <b>feed-forward network</b> expands each token to d_ff = 4·d_model, applies ReLU/GELU, and contracts back — the same network for every token, never mixing them. It holds about ⅔ of the parameters.',
      '<b>Residual connections</b> add each sublayer\'s result to a running residual stream: sublayers only learn changes, and gradients get a straight "× 1" path back through deep stacks.',
      'Input and output are both <b>(tokens × d_model)</b>, so blocks stack N times; a final LayerNorm and the unembedding turn the last row into next-token logits.'
    ],
    quiz: [
      {
        q: 'Inside one block, where can the vector for "sat" receive information from the vector for "cat"?',
        options: ['In the feed-forward network', 'In LayerNorm', 'In the attention sublayer only', 'In both residual additions'],
        answer: 2,
        why: 'Attention is the only operation that combines different rows. LayerNorm and the FFN process each token\'s row on its own, and the residual "+" adds a row to its own update.'
      },
      {
        q: 'LayerNorm is applied to X = [[0.2, 0.2, 0.0, 0.4], …]. Which numbers are used to normalise the first row?',
        options: ['Only the four numbers of that row', 'The first column across all three tokens', 'Every number in X', 'The same row in every sequence of the training batch'],
        answer: 0,
        why: 'LayerNorm computes one mean and one standard deviation per token vector, across its d_model features. Normalising per column across tokens or a batch would be BatchNorm, which transformers do not use.'
      },
      {
        q: 'Why does the attention output have to be multiplied by W_O before the residual addition?',
        options: ['To apply the causal mask', 'To bring it from width d_k (or h · d_k) back to d_model so it can be added to X', 'To normalise it', 'To turn it into probabilities'],
        answer: 1,
        why: 'Addition needs equal shapes. Our O is (3, 2) and X is (3, 4); W_O (2 × 4) maps O to (3, 4). With multiple heads, W_O also mixes the concatenated head outputs.'
      },
      {
        q: 'A block computes y = x + f(x). What is the main benefit for training a 96-block model?',
        options: ['It halves the number of parameters', 'The gradient can flow back through the "+" with a factor of 1, so early blocks still learn', 'It makes attention causal', 'It keeps values between 0 and 1'],
        answer: 1,
        why: '∂y/∂x = 1 + ∂f/∂x. The 1 gives every block a direct path for the gradient, avoiding the vanishing gradient that comes from multiplying through many sublayers.'
      },
      {
        q: 'In our toy, the FFN maps 4 → 8 → 4. What would happen if you removed the ReLU between the two matrices?',
        options: ['Nothing — ReLU only speeds things up', 'The output would have a different shape', 'W₁ · W₂ would collapse into a single 4 × 4 matrix, so the FFN could only compute linear functions', 'The FFN would start mixing tokens'],
        answer: 2,
        why: 'Two linear maps in a row are one linear map. The non-linearity (ReLU, GELU, SwiGLU) is what lets the hidden units act as switches and gives the FFN its expressive power.'
      },
      {
        q: 'You stack 12 toy blocks and the token vectors keep getting longer. What in the architecture keeps this from breaking the sublayers?',
        options: ['The causal mask', 'Each sublayer reads the stream through a LayerNorm, and a final LayerNorm is applied before the logits', 'The softmax in attention', 'W_O shrinks the stream at every block'],
        answer: 1,
        why: 'Every addition grows the residual stream, but sublayers only ever see LN(stream), and the output head sees LN_final(stream), so they always work on standard-scale inputs.'
      }
    ]
  });
})();
