/* ==========================================================================
   player.js — the step player used by every lesson.
   Classic script, no modules, no build step. Exposes window.LV.

     LV.create({ title, steps, summary, quiz, glossary })
     LV.S        primitive constructors (box, text, matrix, arrow, ...)
     LV.esc      html-escape helper

   See docs/AUTHORING.md for the full API.
   ========================================================================== */
(function () {
  'use strict';

  /* ======================================================================
     0. small helpers
     ====================================================================== */

  var ESCMAP = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) { return ESCMAP[c]; });
  }
  function stripHtml(h) {
    return String(h == null ? '' : h)
      .replace(/<br\s*\/?>/gi, ' ')
      .replace(/<\/(p|li|div|h[1-6])>/gi, '. ')
      .replace(/<[^>]*>/g, '')
      .replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&').replace(/&lt;/g, '<')
      .replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'")
      .replace(/\s*\.\s*\./g, '.')
      .replace(/\s+/g, ' ').trim();
  }
  function isArr(a) { return Object.prototype.toString.call(a) === '[object Array]'; }
  function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }
  function num(v) { return typeof v === 'number' && isFinite(v); }

  function store(k, v) {
    try {
      if (arguments.length > 1) { window.localStorage.setItem(k, v); return v; }
      return window.localStorage.getItem(k);
    } catch (e) { return null; }
  }

  /* text size estimation — used for geometry (arrow aiming) and for sizing
     boxes/tokens that were not given an explicit width. */
  function longestLine(t) {
    var lines = String(t == null ? '' : t).split('\n'), m = 0;
    for (var i = 0; i < lines.length; i++) if (lines[i].length > m) m = lines[i].length;
    return m;
  }
  function estW(t, size, mono, bold) {
    var f = mono ? 0.605 : 0.545;
    if (bold) f += 0.022;
    return Math.ceil(longestLine(t) * (size || 14) * f);
  }
  function estH(t, size) {
    var n = String(t == null ? '' : t).split('\n').length;
    return Math.ceil(n * (size || 14) * 1.4);
  }

  /* number formatting for matrix / vector / bar cells */
  function fmt(v, digits) {
    if (v == null) return '';
    if (typeof v !== 'number') return String(v);
    if (!isFinite(v)) return v > 0 ? '∞' : '-∞';
    if (num(digits)) return v.toFixed(digits);
    if (Math.abs(v - Math.round(v)) < 1e-9) return String(Math.round(v));
    var a = Math.abs(v);
    if (a >= 100) return v.toFixed(1);
    if (a < 0.001 && a > 0) return v.toExponential(1);
    return v.toFixed(2);
  }

  /* anchor -> percentage offsets applied as the 2nd translate() */
  var ANCH = {
    tl: [0, 0], top: [-50, 0], tr: [-100, 0],
    left: [0, -50], center: [-50, -50], right: [-100, -50],
    bl: [0, -100], bottom: [-50, -100], br: [-100, -100]
  };

  var STAGE_W = 1000, STAGE_H = 600;

  /* ======================================================================
     1. primitive constructors
     ====================================================================== */

  function mk(kind) {
    return function (p) {
      var o = {}, k;
      for (k in p) if (Object.prototype.hasOwnProperty.call(p, k)) o[k] = p[k];
      o.kind = kind;
      return o;
    };
  }

  var S = {
    box: mk('box'),
    token: mk('token'),
    text: mk('text'),
    html: mk('html'),
    region: mk('region'),
    arrow: mk('arrow'),
    matrix: mk('matrix'),
    vector: mk('vector'),
    bars: mk('bars'),
    code: mk('code'),
    doc: mk('doc')
  };

  /* ======================================================================
     2. expansion: composite primitives -> atoms
        atom kinds: box | token | text | html | seg | head
        every atom carries an absolute x,y plus an anchor, and (for
        composite internals) explicit w/h so geometry is exact.
     ====================================================================== */

  function flat(list, out) {
    out = out || [];
    if (list == null || list === false) return out;
    if (!isArr(list)) { out.push(list); return out; }
    for (var i = 0; i < list.length; i++) {
      var it = list[i];
      if (it == null || it === false || it === true) continue;
      if (isArr(it)) flat(it, out); else out.push(it);
    }
    return out;
  }

  /* copy the shared presentation props from a spec onto an atom */
  var PASS = ['tone', 'opacity', 'z', 'rotate', 'scale', 'dim', 'pulse', 'glow',
    'delay', 'dur', 'from', 'enter', 'tip', 'cls', 'style', 'size', 'mono',
    'bold', 'italic', 'allowOverlap', 'align'];
  function pass(spec, atom, only) {
    for (var i = 0; i < PASS.length; i++) {
      var k = PASS[i];
      if (only && only.indexOf(k) < 0) continue;
      if (spec[k] !== undefined && atom[k] === undefined) atom[k] = spec[k];
    }
    return atom;
  }

  /* resolved size of an atom, for the geometry map */
  function atomSize(a) {
    var size = a.size || 14, w = a.w, h = a.h;
    if (w == null) {
      if (a.kind === 'token') w = estW(a.text, size, true, a.bold) + 20;
      else if (a.kind === 'box') w = estW(a.text, size, a.mono, a.bold) + 22;
      else if (a.kind === 'text') w = estW(a.text, size, a.mono, a.bold);
      else w = 120;
    }
    if (h == null) {
      if (a.kind === 'token') h = Math.ceil(size * 1.3) + 9;
      else if (a.kind === 'box') h = estH(a.text, size) + 12;
      else if (a.kind === 'text') h = estH(a.text, size);
      else h = 48;
    }
    return { w: w, h: h };
  }

  function gbox(a) {
    var s = atomSize(a), an = ANCH[a.anchor || 'tl'] || ANCH.tl;
    var x = (a.x || 0) + an[0] / 100 * s.w;
    var y = (a.y || 0) + an[1] / 100 * s.h;
    return { x: x, y: y, w: s.w, h: s.h, cx: x + s.w / 2, cy: y + s.h / 2 };
  }

  /* ---------- matrix geometry (public as LV.S.matrixGeom) ---------- */
  function matrixGeom(p) {
    var data = p.data || [[0]];
    var rows = data.length, cols = (data[0] || []).length;
    var cw = p.cell == null ? 46 : p.cell;
    var ch = p.cellH == null ? 34 : p.cellH;
    var gap = p.gap == null ? 4 : p.gap;
    var brk = p.bracket === false ? 0 : 8;
    var rlw = p.rowLabels ? (p.rowLabelW == null ? 54 : p.rowLabelW) : 0;
    var topLabel = p.label ? 21 : 0;
    var colH = p.colLabels ? 18 : 0;
    var shapeH = p.showShape ? 17 : 0;

    var bodyW = cols * cw + Math.max(0, cols - 1) * gap;
    var bodyH = rows * ch + Math.max(0, rows - 1) * gap;
    var offX = rlw + brk;
    var offY = topLabel + colH;
    var w = offX + bodyW + brk;
    var h = offY + bodyH + shapeH;

    var an = ANCH[p.anchor || 'tl'] || ANCH.tl;
    var ox = (p.x || 0) + an[0] / 100 * w;
    var oy = (p.y || 0) + an[1] / 100 * h;

    return {
      rows: rows, cols: cols, w: w, h: h, x: ox, y: oy,
      cx: ox + w / 2, cy: oy + h / 2,
      cellW: cw, cellH: ch, gap: gap,
      body: { x: ox + offX, y: oy + offY, w: bodyW, h: bodyH, cx: ox + offX + bodyW / 2, cy: oy + offY + bodyH / 2 },
      cell: function (r, c) {
        var x = ox + offX + c * (cw + gap), y = oy + offY + r * (ch + gap);
        return { x: x, y: y, w: cw, h: ch, cx: x + cw / 2, cy: y + ch / 2 };
      },
      colX: function (c) { return ox + offX + c * (cw + gap) + cw / 2; },
      rowY: function (r) { return oy + offY + r * (ch + gap) + ch / 2; }
    };
  }
  S.matrixGeom = matrixGeom;
  S.vectorGeom = function (p) {
    return matrixGeom(toMatrixSpec(p));
  };

  function toMatrixSpec(p) {
    var o = {}, k;
    for (k in p) if (Object.prototype.hasOwnProperty.call(p, k)) o[k] = p[k];
    var vals = p.data || p.values || [];
    if (p.vertical) {
      o.data = vals.map(function (v) { return [v]; });
      if (p.labels) { o.rowLabels = p.labels; delete o.colLabels; }
    } else {
      o.data = [vals];
      if (p.labels) { o.colLabels = p.labels; delete o.rowLabels; }
    }
    return o;
  }

  /* normalise the hl option into a lookup */
  function hlMap(hl, rows, cols) {
    var out = { cell: {}, any: false };
    if (!hl) return out;
    var list = isArr(hl) ? hl : [hl];
    for (var i = 0; i < list.length; i++) {
      var h = list[i];
      if (!h) continue;
      var tone = h.tone || 'orange';
      var j, r, c;
      if (h.cells) for (j = 0; j < h.cells.length; j++) {
        out.cell[h.cells[j][0] + ',' + h.cells[j][1]] = tone; out.any = true;
      }
      if (h.rows) for (j = 0; j < h.rows.length; j++) {
        r = h.rows[j];
        for (c = 0; c < cols; c++) { out.cell[r + ',' + c] = tone; out.any = true; }
      }
      if (h.cols) for (j = 0; j < h.cols.length; j++) {
        c = h.cols[j];
        for (r = 0; r < rows; r++) { out.cell[r + ',' + c] = tone; out.any = true; }
      }
    }
    return out;
  }

  /* ---------- the expanders ---------- */
  var EXPAND = {};

  function simple(kind, base) {
    return function (p, out) {
      var a = pass(p, { kind: kind, base: base, key: p.key, x: p.x, y: p.y, w: p.w, h: p.h, anchor: p.anchor, text: p.text, html: p.html, ov: 1 });
      out.atoms.push(a);
      out.geom[p.key] = gbox(a);
      labelsFor(p, out, out.geom[p.key]);
    };
  }

  /* label (above) and sub (below) captions available on most primitives */
  function labelsFor(p, out, g) {
    if (p.label) {
      var la = { kind: 'text', base: 'lv-text', key: p.key + '.label', x: g.cx, y: g.y - 6, anchor: 'bottom', text: p.label, size: p.labelSize || 12, bold: true, tone: p.labelTone || p.tone, ov: 0 };
      out.atoms.push(la); out.geom[la.key] = gbox(la);
    }
    if (p.sub) {
      var sa = { kind: 'text', base: 'lv-text', key: p.key + '.sub', x: g.cx, y: g.y + g.h + 6, anchor: 'top', text: p.sub, size: p.subSize || 11.5, tone: p.subTone || 'muted', ov: 0 };
      out.atoms.push(sa); out.geom[sa.key] = gbox(sa);
    }
  }

  EXPAND.box = simple('box', 'lv-box');
  EXPAND.token = simple('token', 'lv-token');
  EXPAND.html = simple('html', 'lv-html');

  EXPAND.text = function (p, out) {
    var a = pass(p, {
      kind: 'text', base: 'lv-text', key: p.key, x: p.x, y: p.y, w: p.w, h: p.h,
      anchor: p.anchor, text: p.text, html: p.html, ov: 1
    });
    if (p.w != null) a.wrapText = true;
    out.atoms.push(a);
    out.geom[p.key] = gbox(a);
    labelsFor(p, out, out.geom[p.key]);
  };

  EXPAND.region = function (p, out) {
    var a = pass(p, {
      kind: 'box', base: 'lv-region', key: p.key, x: p.x, y: p.y,
      w: p.w == null ? 200 : p.w, h: p.h == null ? 120 : p.h, anchor: p.anchor, ov: 0
    });
    out.atoms.push(a);
    var g = gbox(a);
    out.geom[p.key] = g;
    if (p.title) {
      var t = {
        kind: 'text', base: 'lv-region-title', key: p.key + '.title',
        x: g.x + 14, y: g.y, anchor: 'left', text: p.title,
        size: p.titleSize || 11.5, tone: p.tone, z: (p.z || 0) + 1, ov: 0
      };
      out.atoms.push(t);
      out.geom[t.key] = gbox(t);
    }
  };

  EXPAND.matrix = function (p, out, isVector) {
    var g = matrixGeom(p);
    var data = p.data;
    var hl = hlMap(p.hl, g.rows, g.cols);
    var tone = p.tone || 'neutral';
    var vmin = Infinity, vmax = -Infinity, r, c, v;
    if (p.heat) {
      for (r = 0; r < g.rows; r++) for (c = 0; c < g.cols; c++) {
        v = data[r][c];
        if (num(v)) { if (v < vmin) vmin = v; if (v > vmax) vmax = v; }
      }
      if (!isFinite(vmin)) { vmin = 0; vmax = 1; }
      if (vmax === vmin) vmax = vmin + 1;
    }
    var n = 0;
    for (r = 0; r < g.rows; r++) {
      for (c = 0; c < g.cols; c++) {
        var cg = g.cell(r, c);
        var ht = hl.cell[r + ',' + c];
        var a = {
          kind: 'box', base: 'lv-cell', key: p.key + '[' + r + '][' + c + ']',
          x: cg.x, y: cg.y, w: cg.w, h: cg.h, anchor: 'tl',
          text: fmt(data[r][c], p.digits),
          tone: ht || tone, size: p.cellSize || 13, ov: 0,
          z: p.z, from: p.cellFrom, dur: p.dur
        };
        if (p.dim || (p.focus && hl.any && !ht)) a.dim = true;
        if (p.heat && num(data[r][c])) {
          a.cls = 'heat';
          a.style = { '--heat': ((data[r][c] - vmin) / (vmax - vmin) * 0.8 + 0.06).toFixed(3) };
        }
        if (p.stagger) a.delay = (p.delay || 0) + n * p.stagger;
        else if (p.delay) a.delay = p.delay;
        if (p.cellTip && p.cellTip[r] && p.cellTip[r][c]) a.tip = p.cellTip[r][c];
        out.atoms.push(a);
        out.geom[a.key] = { x: cg.x, y: cg.y, w: cg.w, h: cg.h, cx: cg.cx, cy: cg.cy };
        n++;
      }
    }
    /* brackets */
    if (p.bracket !== false) {
      var by = g.body.y - 3, bh = g.body.h + 6;
      out.atoms.push({ kind: 'box', base: 'lv-brk l', key: p.key + '.bl', x: g.body.x - 8, y: by, w: 8, h: bh, anchor: 'tl', tone: tone, ov: 0, z: p.z, dim: p.dim });
      out.atoms.push({ kind: 'box', base: 'lv-brk r', key: p.key + '.br', x: g.body.x + g.body.w, y: by, w: 8, h: bh, anchor: 'tl', tone: tone, ov: 0, z: p.z, dim: p.dim });
    }
    /* labels */
    var i, t;
    if (p.rowLabels) for (i = 0; i < p.rowLabels.length && i < g.rows; i++) {
      t = {
        kind: 'text', base: 'lv-text right', key: p.key + '.r[' + i + ']',
        x: g.body.x - 13, y: g.rowY(i), anchor: 'right', text: String(p.rowLabels[i]),
        size: p.labelSize || 12, tone: p.labelTone || 'muted', mono: p.labelMono !== false, ov: 0, z: p.z
      };
      out.atoms.push(t); out.geom[t.key] = gbox(t);
    }
    if (p.colLabels) for (i = 0; i < p.colLabels.length && i < g.cols; i++) {
      t = {
        kind: 'text', base: 'lv-text center', key: p.key + '.c[' + i + ']',
        x: g.colX(i), y: g.body.y - 5, anchor: 'bottom', text: String(p.colLabels[i]),
        size: p.labelSize || 12, tone: p.labelTone || 'muted', mono: p.labelMono !== false, ov: 0, z: p.z
      };
      out.atoms.push(t); out.geom[t.key] = gbox(t);
    }
    if (p.label) {
      t = {
        kind: 'text', base: 'lv-text', key: p.key + '.label',
        x: g.x, y: g.y, anchor: 'tl', text: p.label,
        size: p.titleSize || 13, bold: true, tone: p.labelTone2 || tone, ov: 0, z: p.z
      };
      out.atoms.push(t); out.geom[t.key] = gbox(t);
    }
    if (p.showShape) {
      t = {
        kind: 'text', base: 'lv-text center', key: p.key + '.shape',
        x: g.body.cx, y: g.body.y + g.body.h + 3, anchor: 'top',
        text: (typeof p.showShape === 'string' ? p.showShape : g.rows + ' × ' + g.cols),
        size: 11.5, tone: 'muted', mono: true, ov: 0, z: p.z
      };
      out.atoms.push(t); out.geom[t.key] = gbox(t);
    }
    out.geom[p.key] = { x: g.x, y: g.y, w: g.w, h: g.h, cx: g.cx, cy: g.cy };
    out.geom[p.key + '.body'] = g.body;
    out.rects.push({ key: p.key, box: out.geom[p.key], allowOverlap: p.allowOverlap });
  };

  EXPAND.vector = function (p, out) {
    var ms = toMatrixSpec(p);
    EXPAND.matrix(ms, out, true);
    /* convenience aliases v[i] -> v[0][i] (or v[i][0] when vertical) */
    var g = matrixGeom(ms), i, n = p.vertical ? g.rows : g.cols;
    for (i = 0; i < n; i++) {
      var key = p.key + '[' + i + ']';
      var src = p.vertical ? (p.key + '[' + i + '][0]') : (p.key + '[0][' + i + ']');
      out.alias[key] = src;
      out.geom[key] = out.geom[src];
    }
  };

  EXPAND.bars = function (p, out) {
    var vals = p.values || [], labels = p.labels || [];
    var n = vals.length;
    var w = p.w == null ? 320 : p.w, h = p.h == null ? 170 : p.h;
    var an = ANCH[p.anchor || 'tl'] || ANCH.tl;
    var topLabel = p.label ? 20 : 0;
    var totalH = h + topLabel + (labels.length ? 18 : 0);
    var ox = (p.x || 0) + an[0] / 100 * w;
    var oy = (p.y || 0) + an[1] / 100 * totalH;
    var chartY = oy + topLabel;
    var max = p.max == null ? Math.max.apply(null, vals.concat([0])) : p.max;
    if (!(max > 0)) max = 1;
    var tone = p.tone || 'accent';
    var hlSet = {};
    if (p.hl != null) (isArr(p.hl) ? p.hl : [p.hl]).forEach(function (i) { hlSet[i] = p.hlTone || 'orange'; });
    var gap = p.barGap == null ? 8 : p.barGap;
    var step = n ? (w - gap * (n - 1)) / n : w;
    var bw = p.barW == null ? Math.min(step, 56) : p.barW;
    var valH = p.showValues === false ? 0 : 15;
    var i;

    /* baseline */
    out.atoms.push({ kind: 'box', base: 'lv-axis', key: p.key + '.axis', x: ox, y: chartY + h, w: w, h: 1.5, anchor: 'tl', tone: 'muted', ov: 0, z: p.z });

    for (i = 0; i < n; i++) {
      var v = num(vals[i]) ? vals[i] : 0;
      var bh = clamp(v / max, 0, 1) * (h - valH);
      var bx = ox + i * (step + gap) + (step - bw) / 2;
      var t = hlSet[i] || tone;
      out.atoms.push({
        kind: 'box', base: 'lv-bar', key: p.key + '.bar[' + i + ']',
        x: bx, y: chartY + h, w: bw, h: Math.max(bh, 1.5), anchor: 'bl',
        tone: t, ov: 0, z: p.z, dim: p.dim || (p.focus && !hlSet[i] && p.hl != null) || undefined,
        delay: p.stagger ? (p.delay || 0) + i * p.stagger : p.delay, dur: p.dur, enter: 'grow'
      });
      out.geom[p.key + '.bar[' + i + ']'] = { x: bx, y: chartY + h - bh, w: bw, h: bh, cx: bx + bw / 2, cy: chartY + h - bh / 2 };
      if (p.showValues !== false) {
        var va = {
          kind: 'text', base: 'lv-text center', key: p.key + '.val[' + i + ']',
          x: bx + bw / 2, y: chartY + h - bh - 3, anchor: 'bottom',
          text: fmt(v, p.digits == null ? 2 : p.digits), size: p.valSize || 11.5,
          tone: t, mono: true, bold: !!hlSet[i], ov: 0, z: p.z,
          delay: p.stagger ? (p.delay || 0) + i * p.stagger : p.delay
        };
        out.atoms.push(va); out.geom[va.key] = gbox(va);
      }
      if (labels[i] != null) {
        var la = {
          kind: 'text', base: 'lv-text center', key: p.key + '.lbl[' + i + ']',
          x: bx + bw / 2, y: chartY + h + 5, anchor: 'top', text: String(labels[i]),
          size: p.labelSize || 11.5, tone: hlSet[i] ? t : 'muted', mono: p.labelMono !== false,
          bold: !!hlSet[i], ov: 0, z: p.z
        };
        out.atoms.push(la); out.geom[la.key] = gbox(la);
      }
    }
    if (p.label) {
      var tl = {
        kind: 'text', base: 'lv-text', key: p.key + '.label', x: ox, y: oy, anchor: 'tl',
        text: p.label, size: p.titleSize || 13, bold: true, tone: tone, ov: 0, z: p.z
      };
      out.atoms.push(tl); out.geom[tl.key] = gbox(tl);
    }
    out.geom[p.key] = { x: ox, y: oy, w: w, h: totalH, cx: ox + w / 2, cy: oy + totalH / 2 };
    out.geom[p.key + '.chart'] = { x: ox, y: chartY, w: w, h: h, cx: ox + w / 2, cy: chartY + h / 2 };
    out.rects.push({ key: p.key, box: out.geom[p.key], allowOverlap: p.allowOverlap });
  };

  /* ---------- code ---------- */
  var PY_KW = 'False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield self print len range enumerate zip'.split(' ');
  var JS_KW = 'await async break case catch class const continue default delete do else export extends false finally for function if import in instanceof let new null return super switch this throw true try typeof var void while yield of'.split(' ');

  function highlight(code, lang) {
    var kw = (lang === 'js' || lang === 'javascript' || lang === 'json') ? JS_KW : PY_KW;
    var cmt = (lang === 'js' || lang === 'javascript') ? '//' : '#';
    var out = '', i = 0, n = code.length;
    function isW(c) { return /[A-Za-z0-9_$]/.test(c); }
    while (i < n) {
      var c = code[i];
      /* comment to end of line */
      if (code.substr(i, cmt.length) === cmt) {
        var e = code.indexOf('\n', i); if (e < 0) e = n;
        out += '<span class="tk-com">' + esc(code.slice(i, e)) + '</span>'; i = e; continue;
      }
      /* strings */
      if (c === '"' || c === "'" || c === '`') {
        var q = c, j = i + 1;
        if (code.substr(i, 3) === q + q + q) {
          j = code.indexOf(q + q + q, i + 3);
          j = j < 0 ? n : j + 3;
        } else {
          while (j < n && code[j] !== q) { if (code[j] === '\\') j++; j++; }
          j = Math.min(j + 1, n);
        }
        out += '<span class="tk-str">' + esc(code.slice(i, j)) + '</span>'; i = j; continue;
      }
      /* numbers */
      if (/[0-9]/.test(c) && (i === 0 || !isW(code[i - 1]))) {
        var k = i; while (k < n && /[0-9.eE_]/.test(code[k])) k++;
        out += '<span class="tk-num">' + esc(code.slice(i, k)) + '</span>'; i = k; continue;
      }
      /* words */
      if (/[A-Za-z_$]/.test(c)) {
        var w = i; while (w < n && isW(code[w])) w++;
        var word = code.slice(i, w);
        if (kw.indexOf(word) >= 0) out += '<span class="tk-key">' + esc(word) + '</span>';
        else if (code[w] === '(') out += '<span class="tk-fn">' + esc(word) + '</span>';
        else out += esc(word);
        i = w; continue;
      }
      out += esc(c); i++;
    }
    return out;
  }

  function codeHtml(p) {
    var lines = String(p.code == null ? '' : p.code).replace(/\t/g, '    ').split('\n');
    while (lines.length && !lines[lines.length - 1].trim()) lines.pop();
    var hl = {}, i;
    if (p.hl != null) (isArr(p.hl) ? p.hl : [p.hl]).forEach(function (l) { hl[l] = 1; });
    var showNums = p.lineNumbers !== false;
    var body = '';
    for (i = 0; i < lines.length; i++) {
      body += '<span class="row' + (hl[i + 1] ? ' hl' : '') + '">' +
        (showNums ? '<span class="ln">' + (i + 1) + '</span>' : '') +
        (p.plain ? esc(lines[i]) : highlight(lines[i], p.lang)) + '\n</span>';
    }
    var head = p.title ? '<div class="lv-code-h">' + esc(p.title) + '</div>' : '';
    return head + '<pre style="font-size:' + (p.size || 12.5) + 'px"><code>' + body + '</code></pre>';
  }

  EXPAND.code = function (p, out) {
    var a = pass(p, {
      kind: 'html', base: 'lv-code', key: p.key, x: p.x, y: p.y,
      w: p.w == null ? 380 : p.w, h: p.h, anchor: p.anchor, html: codeHtml(p), ov: 1
    }, ['tone', 'opacity', 'z', 'dim', 'glow', 'pulse', 'delay', 'dur', 'from', 'enter', 'cls', 'style', 'allowOverlap']);
    out.atoms.push(a);
    out.geom[p.key] = gbox(a);
    out.rects.push({ key: p.key, box: out.geom[p.key], allowOverlap: p.allowOverlap });
  };

  /* ---------- doc: a file card ---------- */
  EXPAND.doc = function (p, out) {
    var w = p.w == null ? 132 : p.w, h = p.h == null ? 150 : p.h;
    var an = ANCH[p.anchor || 'tl'] || ANCH.tl;
    var ox = (p.x || 0) + an[0] / 100 * w, oy = (p.y || 0) + an[1] / 100 * h;
    var tone = p.tone || 'neutral';
    out.atoms.push(pass(p, {
      kind: 'box', base: 'lv-doc', key: p.key, x: ox, y: oy, w: w, h: h, anchor: 'tl', ov: 1, tone: tone
    }, ['opacity', 'z', 'rotate', 'scale', 'dim', 'pulse', 'glow', 'delay', 'dur', 'from', 'enter', 'tip', 'cls', 'style', 'allowOverlap']));
    out.geom[p.key] = { x: ox, y: oy, w: w, h: h, cx: ox + w / 2, cy: oy + h / 2 };

    var padX = 11, cy = oy + 11, z = (p.z || 0) + 1;
    if (p.icon) {
      var ic = { kind: 'text', base: 'lv-doc-icon', key: p.key + '.icon', x: ox + padX, y: cy, anchor: 'tl', text: p.icon, size: p.iconSize || 17, tone: tone, ov: 0, z: z, dim: p.dim, delay: p.delay };
      out.atoms.push(ic); out.geom[ic.key] = gbox(ic); cy += 24;
    }
    if (p.title) {
      var ti = { kind: 'text', base: 'lv-doc-title', key: p.key + '.title', x: ox + padX, y: cy, anchor: 'tl', text: p.title, size: p.titleSize || 12, tone: tone, ov: 0, z: z, dim: p.dim, delay: p.delay };
      out.atoms.push(ti); out.geom[ti.key] = gbox(ti); cy += estH(p.title, p.titleSize || 12) + 7;
    }
    var lines = p.lines, i;
    if (typeof lines === 'number') {
      var lw = w - padX * 2;
      for (i = 0; i < lines; i++) {
        var frac = (i % 4 === 3) ? 0.6 : (i % 3 === 2 ? 0.86 : 1);
        var ln = { kind: 'box', base: 'lv-doc-line', key: p.key + '.line[' + i + ']', x: ox + padX, y: cy + i * 9, w: lw * frac, h: 3.5, anchor: 'tl', tone: tone, ov: 0, z: z, dim: p.dim, delay: p.delay };
        out.atoms.push(ln); out.geom[ln.key] = gbox(ln);
      }
    } else if (isArr(lines)) {
      for (i = 0; i < lines.length; i++) {
        var tx = { kind: 'text', base: 'lv-doc-txt', key: p.key + '.line[' + i + ']', x: ox + padX, y: cy + i * 13, anchor: 'tl', text: String(lines[i]), size: p.lineSize || 11, ov: 0, z: z, dim: p.dim, delay: p.delay };
        out.atoms.push(tx); out.geom[tx.key] = gbox(tx);
      }
    }
    if (p.sub) {
      var sa = { kind: 'text', base: 'lv-text center', key: p.key + '.sub', x: ox + w / 2, y: oy + h + 6, anchor: 'top', text: p.sub, size: 11.5, tone: 'muted', ov: 0, z: z, dim: p.dim };
      out.atoms.push(sa); out.geom[sa.key] = gbox(sa);
    }
    out.rects.push({ key: p.key, box: out.geom[p.key], allowOverlap: p.allowOverlap });
  };

  /* ---------- arrow ---------- */
  function sidePoint(g, side, gap) {
    gap = gap == null ? 8 : gap;
    switch (side) {
      case 'top': return [g.cx, g.y - gap];
      case 'bottom': return [g.cx, g.y + g.h + gap];
      case 'left': return [g.x - gap, g.cy];
      case 'right': return [g.x + g.w + gap, g.cy];
      default: return [g.cx, g.cy];
    }
  }
  function autoSide(from, to) {
    var dx = to.cx - from.cx, dy = to.cy - from.cy;
    if (Math.abs(dx) >= Math.abs(dy)) return dx >= 0 ? 'right' : 'left';
    return dy >= 0 ? 'bottom' : 'top';
  }
  function opposite(s) {
    return { top: 'bottom', bottom: 'top', left: 'right', right: 'left', center: 'center' }[s] || 'center';
  }

  EXPAND.arrow = function (p, out) {
    var refs = p.points ? p.points.slice() : [p.from, p.to];
    var gap = p.gap;
    var resolved = [], i;
    for (i = 0; i < refs.length; i++) {
      var r = refs[i];
      if (r == null) { out.errors.push('arrow "' + p.key + '" has a missing endpoint'); return; }
      if (isArr(r) && num(r[0]) && num(r[1])) { resolved.push({ pt: [r[0], r[1]] }); continue; }
      var s = String(r), side = null, at = s.indexOf('@');
      if (at >= 0) { side = s.slice(at + 1); s = s.slice(0, at); }
      var key = out.alias[s] || s;
      var g = out.geom[key];
      if (!g) { out.errors.push('arrow "' + p.key + '" points at unknown key "' + s + '"'); return; }
      resolved.push({ box: g, side: side });
    }
    /* turn boxes into points, choosing sides that face the neighbour */
    var pts = [];
    for (i = 0; i < resolved.length; i++) {
      var r2 = resolved[i];
      if (r2.pt) { pts.push(r2.pt); continue; }
      var side = r2.side;
      if (!side) {
        var nb = null;
        for (var j = i + 1; j < resolved.length; j++) { if (resolved[j]) { nb = resolved[j]; break; } }
        if (!nb && i > 0) nb = resolved[i - 1];
        var nbox = nb ? (nb.box || { cx: nb.pt[0], cy: nb.pt[1], x: nb.pt[0], y: nb.pt[1], w: 0, h: 0 }) : null;
        if (nbox) {
          side = autoSide(r2.box, nbox);
          if (i > 0 && !resolved[i - 1].pt) {
            /* last endpoint: face the previous one */
            if (i === resolved.length - 1) side = opposite(autoSide(resolved[i - 1].box, r2.box));
          } else if (i === resolved.length - 1 && i > 0) {
            side = opposite(autoSide({ cx: pts[i - 1][0], cy: pts[i - 1][1], x: pts[i - 1][0], y: pts[i - 1][1], w: 0, h: 0 }, r2.box));
          }
        } else side = 'center';
      }
      pts.push(sidePoint(r2.box, side, gap));
    }
    if (pts.length < 2) { out.errors.push('arrow "' + p.key + '" needs at least two points'); return; }

    var aw = p.width == null ? 2 : p.width;
    var tone = p.tone || 'neutral';
    var cls = [];
    if (p.flow) cls.push('flow'); else if (p.dashed) cls.push('dashed');
    if (p.cls) cls.push(p.cls);
    var clsStr = cls.join(' ');
    var longest = -1, li = 0;

    for (i = 0; i < pts.length - 1; i++) {
      var a0 = pts[i], a1 = pts[i + 1];
      var dx = a1[0] - a0[0], dy = a1[1] - a0[1];
      var len = Math.sqrt(dx * dx + dy * dy);
      var ang = Math.atan2(dy, dx) * 180 / Math.PI;
      if (len > longest) { longest = len; li = i; }
      /* leave room for the head on the final segment */
      var shrinkEnd = (i === pts.length - 2 && p.head !== false) ? 8 : 0;
      var shrinkStart = (i === 0 && p.both) ? 8 : 0;
      var ux = len ? dx / len : 1, uy = len ? dy / len : 0;
      out.atoms.push({
        kind: 'seg', base: 'lv-ln', key: p.key + '#' + i,
        x: a0[0] + ux * shrinkStart, y: a0[1] + uy * shrinkStart,
        w: Math.max(0, len - shrinkEnd - shrinkStart), h: aw,
        anchor: 'left', rotate: ang, tone: tone, cls: clsStr,
        opacity: p.opacity, z: p.z, dim: p.dim, delay: p.delay, dur: p.dur,
        enter: p.enter, ov: 0, style: { '--aw': aw + 'px' }
      });
      out.geom[p.key + '#' + i] = {
        x: Math.min(a0[0], a1[0]), y: Math.min(a0[1], a1[1]),
        w: Math.abs(dx), h: Math.abs(dy), cx: (a0[0] + a1[0]) / 2, cy: (a0[1] + a1[1]) / 2
      };
    }
    /* heads */
    function head(at, from, key) {
      var dx = at[0] - from[0], dy = at[1] - from[1];
      var len = Math.sqrt(dx * dx + dy * dy) || 1;
      var ang = Math.atan2(dy, dx) * 180 / Math.PI;
      out.atoms.push({
        kind: 'head', base: 'lv-head', key: key,
        x: at[0] - dx / len * 9, y: at[1] - dy / len * 9,
        anchor: 'left', rotate: ang, tone: tone, opacity: p.opacity, z: p.z,
        dim: p.dim, delay: p.delay, dur: p.dur, ov: 0
      });
    }
    if (p.head !== false) head(pts[pts.length - 1], pts[pts.length - 2], p.key + '#head');
    if (p.both) head(pts[0], pts[1], p.key + '#head0');

    if (p.label) {
      var m0 = pts[li], m1 = pts[li + 1];
      var la = {
        kind: 'text', base: 'lv-alabel', key: p.key + '.label',
        x: (m0[0] + m1[0]) / 2 + (p.labelDx || 0), y: (m0[1] + m1[1]) / 2 + (p.labelDy || 0),
        anchor: 'center', text: p.label, size: p.labelSize || 12, tone: tone,
        z: (p.z || 0) + 2, dim: p.dim, delay: p.delay, ov: 0
      };
      out.atoms.push(la); out.geom[la.key] = gbox(la);
    }
    out.geom[p.key] = out.geom[p.key + '#' + li];
  };

  /* ---------- build a scene into atoms + geometry ---------- */
  function build(items) {
    var out = { atoms: [], geom: {}, rects: [], errors: [], alias: {} };
    var seen = {}, i, it;
    var arrows = [];
    for (i = 0; i < items.length; i++) {
      it = items[i];
      if (!it || !it.kind) { out.errors.push('scene item ' + i + ' is not a primitive'); continue; }
      if (it.key == null || it.key === '') { out.errors.push('a ' + it.kind + ' is missing its key'); continue; }
      if (seen[it.key]) { out.errors.push('duplicate key "' + it.key + '"'); continue; }
      seen[it.key] = 1;
      if (it.kind === 'arrow') { arrows.push(it); continue; }
      var fn = EXPAND[it.kind];
      if (!fn) { out.errors.push('unknown primitive kind "' + it.kind + '" (key "' + it.key + '")'); continue; }
      try { fn(it, out); }
      catch (e) { out.errors.push('primitive "' + it.key + '" (' + it.kind + ') failed: ' + e.message); }
    }
    for (i = 0; i < arrows.length; i++) {
      try { EXPAND.arrow(arrows[i], out); }
      catch (e) { out.errors.push('arrow "' + arrows[i].key + '" failed: ' + e.message); }
    }
    /* duplicate atom keys (two primitives producing the same derived key) */
    var ak = {};
    for (i = 0; i < out.atoms.length; i++) {
      var k = out.atoms[i].key;
      if (ak[k]) out.errors.push('duplicate element key "' + k + '"');
      ak[k] = 1;
    }
    /* collect overlap participants */
    for (i = 0; i < out.atoms.length; i++) {
      var a = out.atoms[i];
      if (a.ov) out.rects.push({ key: a.key, box: out.geom[a.key], allowOverlap: a.allowOverlap, dim: a.dim });
    }
    return out;
  }

  /* ======================================================================
     3. renderer — keyed diff
     ====================================================================== */

  var BASECLS = { box: 'lv-box', token: 'lv-token', text: 'lv-text', html: 'lv-html', seg: 'lv-ln', head: 'lv-head' };

  function Renderer(el) {
    this.el = el;
    this.els = {};
    this.exiting = {};
    this.geom = {};
    this.speed = 1;
  }

  Renderer.prototype.baseDur = function () { return 560 / this.speed; };

  Renderer.prototype.clsOf = function (a) {
    var c = 'lv-el ' + (a.base || BASECLS[a.kind] || 'lv-box') + ' lv-t-' + (a.tone || 'neutral');
    if (a.mono) c += ' mono';
    if (a.bold) c += ' bold';
    if (a.italic) c += ' italic';
    if (a.align === 'left' || a.align === 'right') c += ' al-' + a.align;
    if (a.dim) c += ' dim';
    if (a.pulse) c += ' pulse';
    if (a.glow) c += ' glow';
    if (a.wrapText) c += ' wrap';
    if (a.tip) c += ' lv-tip';
    if (a.cls) c += ' ' + a.cls;
    return c;
  };

  Renderer.prototype.make = function (a) {
    var el = document.createElement('div');
    el.__kind = a.kind;
    return el;
  };

  /* apply the final (or, with phase==='in', the entry) style */
  Renderer.prototype.apply = function (el, a, animate, phase) {
    var sp = this.speed, dur = (a.dur == null ? 560 : a.dur) / sp;
    var delay = (a.delay || 0) / sp;
    el.style.setProperty('--eldur', dur + 'ms');
    el.style.transitionDelay = (animate && phase !== 'in' ? delay : 0) + 'ms';

    var cls = this.clsOf(a);
    if (el.className !== cls) el.className = cls;

    /* content */
    var content = a.html != null ? '\x00html' + a.html : (a.text == null ? '' : String(a.text));
    if (el.__content !== content) {
      if (a.html != null) el.innerHTML = a.html;
      else el.textContent = a.text == null ? '' : String(a.text);
      el.__content = content;
    }

    /* inline style (before the explicit properties so it can never clobber them) */
    var newKeys = [];
    if (a.style) {
      if (typeof a.style === 'string') {
        a.style.split(';').forEach(function (d) {
          var c = d.indexOf(':');
          if (c > 0) {
            var kk = d.slice(0, c).trim(), vv = d.slice(c + 1).trim();
            if (kk) { el.style.setProperty(kk, vv); newKeys.push(kk); }
          }
        });
      } else {
        for (var sk in a.style) { el.style.setProperty(sk, a.style[sk]); newKeys.push(sk); }
      }
    }
    if (el.__styleKeys) {
      for (var oi = 0; oi < el.__styleKeys.length; oi++) {
        if (newKeys.indexOf(el.__styleKeys[oi]) < 0) el.style.removeProperty(el.__styleKeys[oi]);
      }
    }
    el.__styleKeys = newKeys;

    /* size */
    var w = a.w, h = a.h;
    if (phase === 'in' && a.kind === 'seg') w = 0;
    if (phase === 'in' && a.enter === 'grow' && a.h != null) h = 0;
    el.style.width = w == null ? '' : w + 'px';
    el.style.height = h == null ? '' : h + 'px';

    /* font + misc */
    el.style.fontSize = a.size == null ? '' : a.size + 'px';
    el.style.zIndex = a.z == null ? '' : String(a.z);
    if (a.tip) el.setAttribute('data-tip', a.tip); else el.removeAttribute('data-tip');


    /* position */
    var x = a.x || 0, y = a.y || 0, scale = a.scale == null ? 1 : a.scale;
    var op = a.opacity == null ? 1 : a.opacity;
    if (phase === 'in') {
      if (a.from != null) {
        var g = isArr(a.from) ? { cx: a.from[0], cy: a.from[1] } : this.geom[a.from];
        if (g) {
          var mine = this.geom[a.key];
          var dx = mine ? (g.cx - mine.cx) : 0, dy = mine ? (g.cy - mine.cy) : 0;
          x += dx; y += dy;
          op = 0.15;
        } else { op = 0; scale *= 0.9; }
      } else if (a.kind === 'seg' || a.enter === 'grow') {
        /* width/height grow handles the entry */
      } else {
        op = 0;
        scale *= 0.9;
      }
    }
    var an = ANCH[a.anchor || 'tl'] || ANCH.tl;
    el.style.opacity = String(op);
    el.style.transform = 'translate(' + x + 'px,' + y + 'px) translate(' + an[0] + '%,' + an[1] + '%) rotate(' + (a.rotate || 0) + 'deg) scale(' + scale + ')';
  };

  Renderer.prototype.exit = function (key, animate) {
    var el = this.els[key];
    if (!el) return;
    delete this.els[key];
    var self = this;
    if (!animate) { el.parentNode && el.parentNode.removeChild(el); return; }
    el.style.transitionDelay = '0ms';
    el.style.opacity = '0';
    var tr = el.style.transform;
    el.style.transform = tr.replace(/scale\([^)]*\)/, 'scale(0.88)');
    var t = setTimeout(function () {
      el.parentNode && el.parentNode.removeChild(el);
      delete self.exiting[key];
    }, this.baseDur() + 60);
    this.exiting[key] = { el: el, timer: t };
  };

  Renderer.prototype.render = function (built, animate) {
    var i, k, a, el, next = {}, revived = [];
    this.geom = built.geom;
    for (i = 0; i < built.atoms.length; i++) next[built.atoms[i].key] = built.atoms[i];

    /* revive anything that was mid-exit */
    for (k in next) {
      if (this.exiting[k]) {
        clearTimeout(this.exiting[k].timer);
        this.els[k] = this.exiting[k].el;
        delete this.exiting[k];
        revived.push(k);
      }
    }
    /* exits */
    for (k in this.els) if (!next[k]) this.exit(k, animate);

    /* creates + updates */
    var creates = [];
    for (i = 0; i < built.atoms.length; i++) {
      a = built.atoms[i];
      el = this.els[a.key];
      if (el && el.__kind !== a.kind) {
        el.parentNode && el.parentNode.removeChild(el);
        el = null;
        delete this.els[a.key];
      }
      if (el) {
        this.apply(el, a, animate, null);
      } else {
        el = this.make(a);
        this.els[a.key] = el;
        this.el.appendChild(el);
        if (animate && a.enter !== 'none') {
          this.apply(el, a, animate, 'in');
          creates.push([el, a]);
        } else {
          this.apply(el, a, animate, null);
        }
      }
    }
    if (creates.length) {
      /* force layout so the entry styles are the transition start value */
      void this.el.offsetHeight;
      for (i = 0; i < creates.length; i++) this.apply(creates[i][0], creates[i][1], animate, null);
    }
  };

  Renderer.prototype.clear = function () {
    for (var k in this.exiting) clearTimeout(this.exiting[k].timer);
    this.exiting = {};
    this.els = {};
    this.el.innerHTML = '';
  };

  /* ======================================================================
     4. tooltips
     ====================================================================== */
  var tipBox = null;
  function initTips(root, glossary) {
    if (!tipBox) {
      tipBox = document.createElement('div');
      tipBox.className = 'lv-tipbox';
      document.body.appendChild(tipBox);
    }
    var active = null;
    function textFor(el) {
      var t = el.getAttribute('data-tip');
      if (t) return { title: el.getAttribute('data-tip-title') || '', body: t };
      var word = (el.textContent || '').trim();
      var g = glossary && (glossary[word] || glossary[word.toLowerCase()]);
      if (g) return { title: word, body: g };
      return null;
    }
    function show(el) {
      var info = textFor(el);
      if (!info) return;
      active = el;
      tipBox.innerHTML = (info.title ? '<b>' + esc(info.title) + '</b>' : '') + esc(info.body);
      tipBox.classList.add('show');
      var r = el.getBoundingClientRect();
      var tw = tipBox.offsetWidth, th = tipBox.offsetHeight;
      var left = clamp(r.left + r.width / 2 - tw / 2, 8, window.innerWidth - tw - 8);
      var top = r.top - th - 9;
      if (top < 8) top = r.bottom + 9;
      tipBox.style.left = left + 'px';
      tipBox.style.top = top + 'px';
    }
    function hide() { active = null; tipBox.classList.remove('show'); }
    function target(e) {
      var n = e.target;
      while (n && n !== root) {
        if (n.classList && (n.classList.contains('lv-tip') || n.classList.contains('term'))) return n;
        n = n.parentNode;
      }
      return null;
    }
    root.addEventListener('mouseover', function (e) { var t = target(e); if (t && t !== active) show(t); });
    root.addEventListener('mouseout', function (e) { if (target(e)) hide(); });
    root.addEventListener('click', function (e) {
      var t = target(e);
      if (!t) { hide(); return; }
      if (active === t) hide(); else show(t);
    });
    window.addEventListener('scroll', hide, true);
  }

  /* ======================================================================
     5. course lookup
     ====================================================================== */
  function findLesson() {
    var C = window.COURSE;
    var out = { title: null, section: null, lesson: null, prev: null, next: null, index: -1, total: 0, id: null };
    if (!C || !C.sections) return out;
    var parts = decodeURIComponent(location.pathname).split('/').filter(Boolean);
    /* lesson pages live at <section.dir>/<lesson.dir>/index.html */
    var flatList = [];
    C.sections.forEach(function (s) {
      s.lessons.forEach(function (l) { flatList.push({ section: s, lesson: l }); });
    });
    out.total = flatList.length;
    var sDir = null, lDir = null;
    if (parts.length >= 2) {
      var last = parts[parts.length - 1];
      if (/\.html?$/.test(last)) { lDir = parts[parts.length - 2]; sDir = parts[parts.length - 3]; }
      else { lDir = parts[parts.length - 1]; sDir = parts[parts.length - 2]; }
    }
    for (var j = 0; j < flatList.length; j++) {
      if (flatList[j].section.dir === sDir && flatList[j].lesson.dir === lDir) {
        out.section = flatList[j].section;
        out.lesson = flatList[j].lesson;
        out.title = flatList[j].lesson.title;
        out.index = j;
        out.prev = j > 0 ? flatList[j - 1] : null;
        out.next = j < flatList.length - 1 ? flatList[j + 1] : null;
        out.id = sDir + '/' + lDir;
        break;
      }
    }
    return out;
  }

  var ROOT = '../../';
  function lessonHref(entry) { return ROOT + entry.section.dir + '/' + entry.lesson.dir + '/index.html'; }

  /* ======================================================================
     6. theme
     ====================================================================== */
  function initTheme(btn) {
    var saved = store('lv:theme');
    if (saved === 'dark' || saved === 'light') document.documentElement.setAttribute('data-theme', saved);
    function cur() {
      var a = document.documentElement.getAttribute('data-theme');
      if (a) return a;
      return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }
    function paint() {
      if (!btn) return;
      var d = cur() === 'dark';
      btn.innerHTML = d
        ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M18.7 5.3l-1.4 1.4M6.7 17.3l-1.4 1.4"/></svg>'
        : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M20.5 14.3A8.5 8.5 0 1 1 9.7 3.5a6.8 6.8 0 0 0 10.8 10.8z"/></svg>';
      btn.setAttribute('aria-label', d ? 'Switch to light theme' : 'Switch to dark theme');
      btn.title = d ? 'Light theme' : 'Dark theme';
    }
    if (btn) btn.addEventListener('click', function () {
      var nx = cur() === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', nx);
      store('lv:theme', nx);
      paint();
    });
    paint();
  }
  /* exposed so the home page can reuse it */
  var LV = { S: S, esc: esc, initTheme: initTheme, stripHtml: stripHtml, fmt: fmt };

  /* ======================================================================
     7. icons
     ====================================================================== */
  var IC = {
    home: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 10.5 12 3l9 7.5"/><path d="M5.5 9.5V20h13V9.5"/></svg>',
    left: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 5l-7 7 7 7"/></svg>',
    right: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 5l7 7-7 7"/></svg>',
    play: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 4.5v15l12-7.5z"/></svg>',
    pause: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6.5" y="5" width="4" height="14" rx="1"/><rect x="13.5" y="5" width="4" height="14" rx="1"/></svg>',
    sound: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 9.5h3.2L12 5.5v13L7.2 14.5H4z"/><path d="M15.8 9a4.2 4.2 0 0 1 0 6"/><path d="M18.4 6.3a7.8 7.8 0 0 1 0 11.4"/></svg>',
    mute: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 9.5h3.2L12 5.5v13L7.2 14.5H4z"/><path d="M16.5 9.8l4 4.4M20.5 9.8l-4 4.4"/></svg>'
  };

  /* ======================================================================
     8. create() — build the lesson page and run it
     ====================================================================== */
  function create(cfg) {
    cfg = cfg || {};
    var info = findLesson();
    var lessonTitle = cfg.title || info.title || document.title || 'Lesson';
    var glossary = cfg.glossary || {};
    var steps = (cfg.steps || []).slice();
    var isValidate = /[?&]validate\b/.test(location.search);

    /* ---- synthetic recap step ---- */
    var summary = cfg.summary || [], quiz = cfg.quiz || [];
    if (summary.length || quiz.length) {
      steps.push(makeFinalStep(summary, quiz, info, lessonTitle));
    }
    var N = steps.length;

    /* ---- page chrome ---- */
    document.title = lessonTitle + ' — ' + ((window.COURSE && window.COURSE.title) || 'Visual course');
    var page = document.createElement('div');
    page.className = 'lv-page';
    page.innerHTML =
      '<header class="lv-top">' +
      '<a class="lv-home" href="' + ROOT + 'index.html">' + IC.home + '<span>All lessons</span></a>' +
      '<nav class="lv-crumb">' +
      (info.section ? '<span class="lv-section-name">' + esc(info.section.title) + '</span><span class="sep">›</span>' : '') +
      '<b>' + esc(lessonTitle) + '</b></nav>' +
      '<div class="lv-top-right">' +
      (info.prev ? '<a class="lv-navlink" href="' + lessonHref(info.prev) + '" title="' + esc(info.prev.lesson.title) + '">' + IC.left + '<span>' + esc(info.prev.lesson.title) + '</span></a>' : '') +
      (info.next ? '<a class="lv-navlink" href="' + lessonHref(info.next) + '" title="' + esc(info.next.lesson.title) + '"><span>' + esc(info.next.lesson.title) + '</span>' + IC.right + '</a>' : '') +
      '<button class="lv-iconbtn" id="lv-theme" type="button"></button>' +
      '</div></header>' +
      '<div class="lv-main">' +
      '<div class="lv-stage-col"><div class="lv-stage-wrap"><div class="lv-stage" id="lv-stage"></div></div></div>' +
      '<div class="lv-panel-col"><div class="lv-panel" id="lv-panel"></div></div>' +
      '</div>' +
      '<footer class="lv-controls">' +
      '<button class="lv-btn" id="lv-back" type="button">' + IC.left + 'Back</button>' +
      '<button class="lv-btn" id="lv-play" type="button" title="Play (space)">' + IC.play + '<span id="lv-play-t">Play</span></button>' +
      '<button class="lv-btn primary" id="lv-next" type="button">Next' + IC.right + '</button>' +
      '<div class="lv-track" id="lv-track"></div>' +
      '<span class="lv-count" id="lv-count"></span>' +
      '<button class="lv-iconbtn" id="lv-voice" type="button" title="Read the explanation aloud"></button>' +
      '<select class="lv-speed" id="lv-speed" title="Animation and autoplay speed">' +
      '<option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option>' +
      '</select>' +
      '</footer>';
    document.body.appendChild(page);

    var stageEl = page.querySelector('#lv-stage');
    var wrapEl = page.querySelector('.lv-stage-wrap');
    var panelEl = page.querySelector('#lv-panel');
    var backBtn = page.querySelector('#lv-back');
    var nextBtn = page.querySelector('#lv-next');
    var playBtn = page.querySelector('#lv-play');
    var playTxt = page.querySelector('#lv-play-t');
    var voiceBtn = page.querySelector('#lv-voice');
    var speedSel = page.querySelector('#lv-speed');
    var trackEl = page.querySelector('#lv-track');
    var countEl = page.querySelector('#lv-count');

    initTheme(page.querySelector('#lv-theme'));
    initTips(document.body, glossary);

    /* ---- stage scaling: the card hugs the stage, whatever the window shape ---- */
    var colEl = page.querySelector('.lv-stage-col');
    function fit() {
      var stacked = window.matchMedia && window.matchMedia('(max-width: 960px)').matches;
      if (stacked) {
        /* stacked layout: CSS gives the card a 5:3 box across the full width */
        wrapEl.style.width = '';
        wrapEl.style.height = '';
      } else {
        var cw = colEl.clientWidth - 32, ch = colEl.clientHeight - 32;
        if (cw > 0 && ch > 0) {
          var s0 = Math.min(cw / STAGE_W, ch / STAGE_H);
          wrapEl.style.width = Math.floor(STAGE_W * s0) + 'px';
          wrapEl.style.height = Math.floor(STAGE_H * s0) + 'px';
        }
      }
      var w = wrapEl.clientWidth, h = wrapEl.clientHeight;
      if (!w || !h) return;
      var s = Math.min(w / STAGE_W, h / STAGE_H);
      stageEl.style.transform = 'scale(' + s + ')';
      stageEl.style.left = Math.max(0, (w - STAGE_W * s) / 2) + 'px';
      stageEl.style.top = Math.max(0, (h - STAGE_H * s) / 2) + 'px';
    }
    /* observe the column, not the card — fit() resizes the card itself */
    if (window.ResizeObserver) new ResizeObserver(fit).observe(colEl);
    window.addEventListener('resize', fit);

    /* ---- error banner ---- */
    var errBox = null;
    function showError(msg) {
      if (isValidate) return;
      if (!errBox) {
        errBox = document.createElement('div');
        errBox.className = 'lv-error';
        document.body.appendChild(errBox);
      }
      errBox.textContent = 'Lesson error — please report this.\n' + msg;
    }
    window.addEventListener('error', function (e) { showError(e.message + '\n' + (e.filename || '') + ':' + (e.lineno || '')); });

    /* ---- progress track ---- */
    var segs = [];
    (function buildTrack() {
      var frag = document.createDocumentFragment();
      var group = null, lastChapter = '\x00';
      for (var i = 0; i < N; i++) {
        var ch = steps[i].chapter || '';
        if (ch !== lastChapter || !group) {
          group = document.createElement('div');
          group.className = 'lv-track-group';
          frag.appendChild(group);
          lastChapter = ch;
        }
        var b = document.createElement('button');
        b.type = 'button';
        b.className = 'lv-seg';
        b.title = (ch ? ch + ' — ' : '') + (steps[i].title || ('Step ' + (i + 1)));
        b.setAttribute('aria-label', 'Go to step ' + (i + 1));
        b.setAttribute('data-i', String(i));
        group.appendChild(b);
        segs.push(b);
      }
      trackEl.appendChild(frag);
      trackEl.addEventListener('click', function (e) {
        var t = e.target;
        if (t && t.classList.contains('lv-seg')) { pause(); go(parseInt(t.getAttribute('data-i'), 10), true); }
      });
    })();

    /* ---- state ---- */
    var renderer = new Renderer(stageEl);
    var cur = -1, maxSeen = 0, cleanup = null, speed = 1;
    var playing = false, playTimer = null;
    var voiceOn = store('lv:voice') === '1';
    var speakToken = 0;
    var state = {};

    var ctx = {
      stage: stageEl,
      panel: panelEl,
      state: state,
      el: function (key) { return renderer.els[key] || null; },
      geom: function (key) { return renderer.geom[key] || null; },
      refresh: function () { draw(cur, true, true); },
      go: function (i) { go(i, false); },
      get i() { return cur; },
      get step() { return steps[cur]; },
      total: N,
      speed: function () { return speed; }
    };

    /* ---- panel ---- */
    function renderPanel(st) {
      var h = '';
      if (st.chapter) h += '<div class="lv-chapter">' + esc(st.chapter) + '</div>';
      h += '<h1 class="lv-step-title">' + esc(st.title || '') + '</h1>';
      if (st.text) h += '<div class="lv-step-text">' + st.text + '</div>';
      if (st.code) {
        h += '<div class="lv-panel-code">' +
          (st.codeTitle ? '<div class="lv-panel-code-h">' + esc(st.codeTitle) + '</div>' : '') +
          '<pre><code>' + highlight(String(st.code).replace(/\t/g, '    '), st.codeLang || 'py') + '</code></pre></div>';
      }
      if (st.deeper) {
        h += '<details class="lv-deeper"><summary>Go deeper</summary><div class="lv-deeper-body">' + st.deeper + '</div></details>';
      }
      if (st.panelHtml) h += st.panelHtml;
      panelEl.innerHTML = h;
      panelEl.scrollTop = 0;
      /* mark glossary terms that have no explicit tip */
      var terms = panelEl.querySelectorAll('.term');
      for (var i = 0; i < terms.length; i++) {
        var w = (terms[i].textContent || '').trim();
        if (!terms[i].getAttribute('data-tip') && glossary[w]) terms[i].setAttribute('data-tip', glossary[w]);
      }
    }

    /* ---- draw one step ---- */
    function draw(i, animate, keepPanel) {
      var st = steps[i];
      if (!st) return;
      if (cleanup) { try { cleanup(); } catch (e) { /* ignore */ } cleanup = null; }
      stageEl.classList.toggle('lv-noanim', !animate);
      renderer.speed = speed;
      var items;
      try {
        items = flat(typeof st.scene === 'function' ? st.scene(S, ctx) : (st.scene || []));
      } catch (e) {
        showError('step ' + (i + 1) + ' scene: ' + (e && e.stack || e));
        items = [];
      }
      var built = build(items);
      if (built.errors.length) showError('step ' + (i + 1) + ': ' + built.errors.join('\n'));
      renderer.render(built, !!animate);
      if (!keepPanel) renderPanel(st);
      if (st.onEnter) {
        try { cleanup = st.onEnter(ctx) || null; }
        catch (e) { showError('step ' + (i + 1) + ' onEnter: ' + (e && e.stack || e)); }
      }
      if (!animate) {
        /* let the browser settle, then re-enable transitions */
        void stageEl.offsetHeight;
        setTimeout(function () { stageEl.classList.remove('lv-noanim'); }, 30);
      }
    }

    function paintControls() {
      backBtn.disabled = cur <= 0;
      nextBtn.disabled = cur >= N - 1;
      nextBtn.innerHTML = (cur >= N - 1 ? 'Done' : 'Next') + IC.right;
      countEl.textContent = 'Step ' + (cur + 1) + ' / ' + N;
      for (var i = 0; i < segs.length; i++) {
        segs[i].className = 'lv-seg' + (i === cur ? ' now' : (i <= maxSeen ? ' seen' : ''));
      }
      playTxt.textContent = playing ? 'Pause' : 'Play';
      playBtn.innerHTML = (playing ? IC.pause : IC.play) + '<span id="lv-play-t">' + (playing ? 'Pause' : 'Play') + '</span>';
      playTxt = playBtn.querySelector('#lv-play-t');
      voiceBtn.innerHTML = voiceOn ? IC.sound : IC.mute;
      voiceBtn.classList.toggle('on', voiceOn);
      voiceBtn.title = voiceOn ? 'Narration on — click to mute' : 'Narration off — click to read steps aloud';
    }

    function saveProgress() {
      if (!info.id) return;
      store('lv:p:' + info.id, JSON.stringify({ max: maxSeen + 1, total: N, done: maxSeen >= N - 1 ? 1 : 0 }));
    }

    function go(i, instant) {
      i = clamp(i, 0, N - 1);
      if (i === cur) return;
      var animate = !instant;
      cur = i;
      if (i > maxSeen) maxSeen = i;
      draw(i, animate);
      paintControls();
      saveProgress();
      try { history.replaceState(null, '', '#' + (i + 1)); } catch (e) { location.hash = '#' + (i + 1); }
      if (playing) queueNext();
      else if (voiceOn) say(steps[i]);
    }

    /* ---- narration ---- */
    function sentences(t) {
      var m = String(t || '').match(/[^.!?;:]+[.!?;:]*\s*/g) || [];
      var out = [], buf = '';
      for (var i = 0; i < m.length; i++) {
        buf += m[i];
        if (buf.length > 90 || i === m.length - 1) { out.push(buf.trim()); buf = ''; }
      }
      return out.filter(function (s) { return s.length > 1; });
    }
    function stopSpeech() { speakToken++; try { window.speechSynthesis && window.speechSynthesis.cancel(); } catch (e) { } }
    function say(st, onDone) {
      stopSpeech();
      if (!voiceOn || !window.speechSynthesis) { onDone && onDone(); return; }
      var text = st.say || ((st.title ? st.title + '. ' : '') + stripHtml(st.text));
      var list = sentences(text), token = ++speakToken, idx = 0;
      (function nextOne() {
        if (token !== speakToken) return;
        if (idx >= list.length) { onDone && onDone(); return; }
        var u = new window.SpeechSynthesisUtterance(list[idx++]);
        u.rate = clamp(1 * speed, 0.5, 2);
        u.onend = function () { if (token === speakToken) nextOne(); };
        u.onerror = function () { if (token === speakToken) nextOne(); };
        try { window.speechSynthesis.speak(u); } catch (e) { onDone && onDone(); }
      })();
    }

    /* ---- autoplay ---- */
    function readMs(st) {
      var words = stripHtml((st.title || '') + ' ' + (st.text || '')).split(/\s+/).length;
      return clamp(words / 190 * 60000, 3400, 17000);
    }
    function queueNext() {
      clearTimeout(playTimer);
      var st = steps[cur];
      if (cur >= N - 1) { pause(); return; }
      if (voiceOn && window.speechSynthesis) {
        say(st, function () {
          if (playing) playTimer = setTimeout(function () { if (playing) go(cur + 1); }, 700 / speed);
        });
      } else {
        playTimer = setTimeout(function () { if (playing) go(cur + 1); }, readMs(st) / speed + 600 / speed);
      }
    }
    function play() {
      if (cur >= N - 1) { go(0, true); }
      playing = true; paintControls(); queueNext();
    }
    function pause() {
      playing = false; clearTimeout(playTimer); stopSpeech(); paintControls();
    }

    /* ---- wiring ---- */
    nextBtn.addEventListener('click', function () { pause(); go(cur + 1); });
    backBtn.addEventListener('click', function () { pause(); go(cur - 1); });
    playBtn.addEventListener('click', function () { playing ? pause() : play(); });
    voiceBtn.addEventListener('click', function () {
      voiceOn = !voiceOn; store('lv:voice', voiceOn ? '1' : '0'); paintControls();
      if (!voiceOn) stopSpeech();
      else if (!playing) say(steps[cur]);
      if (playing) queueNext();
    });
    speedSel.addEventListener('change', function () {
      speed = parseFloat(speedSel.value) || 1;
      renderer.speed = speed;
      stageEl.style.setProperty('--lv-dur', (560 / speed) + 'ms');
      if (playing) queueNext();
    });
    document.addEventListener('keydown', function (e) {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      var t = e.target, tag = t && t.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (t && t.isContentEditable)) return;
      if (e.key === 'ArrowRight') { e.preventDefault(); pause(); go(cur + 1); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); pause(); go(cur - 1); }
      else if (e.key === ' ') { e.preventDefault(); playing ? pause() : play(); }
      else if (e.key === 'Home') { e.preventDefault(); pause(); go(0); }
      else if (e.key === 'End') { e.preventDefault(); pause(); go(N - 1); }
    });
    window.addEventListener('hashchange', function () {
      var n = parseInt(String(location.hash).replace('#', ''), 10);
      if (n >= 1 && n <= N && n - 1 !== cur) { pause(); go(n - 1, true); }
    });
    window.addEventListener('beforeunload', stopSpeech);

    /* ---- validate mode ---- */
    if (isValidate) {
      document.body.classList.add('lv-vmode');
      var runIt = function () {
        try { runValidate(steps, stageEl, ctx, renderer, info, lessonTitle); }
        catch (e) {
          var pre = document.createElement('pre');
          pre.id = 'lv-validate';
          pre.textContent = 'RESULT FAIL steps=' + N + ' errors=1 warnings=0\nERROR: validator crashed: ' + (e && e.stack || e);
          document.body.appendChild(pre);
          document.title = 'VALIDATE FAIL';
        }
      };
      if (document.fonts && document.fonts.ready && document.fonts.ready.then) {
        document.fonts.ready.then(runIt, runIt);
      } else { runIt(); }
      return;
    }

    /* ---- restore progress + deep link ---- */
    try {
      var saved = JSON.parse(store('lv:p:' + info.id) || 'null');
      if (saved && saved.max) maxSeen = clamp(saved.max - 1, 0, N - 1);
    } catch (e) { }
    var start = 0;
    var hashN = parseInt(String(location.hash).replace('#', ''), 10);
    if (hashN >= 1 && hashN <= N) start = hashN - 1;
    fit();
    cur = -1;
    go(start, true);
    paintControls();
    setTimeout(fit, 60);
  }

  /* ======================================================================
     9. the synthetic recap + quiz step
     ====================================================================== */
  function makeFinalStep(summary, quiz, info, lessonTitle) {
    var nextHref = info.next ? lessonHref(info.next) : (ROOT + 'index.html');
    var nextLabel = info.next ? info.next.lesson.title : 'Back to all lessons';
    return {
      chapter: 'Recap',
      title: 'What you now understand',
      isFinal: true,
      text: quiz.length
        ? '<p>' + (['', 'One quick question', 'Two quick questions', 'Three quick questions', 'Four quick questions', 'Five quick questions', 'Six quick questions'][quiz.length] || (quiz.length + ' quick questions')) + ' to check it really landed. Click an answer — you will get an explanation either way.</p>'
        : '<p>That is the whole lesson. The stage lists what you can now explain to someone else.</p>',
      say: 'Recap. ' + summary.map(function (s) { return stripHtml(s); }).join('. '),
      scene: function (S) {
        var out = [];
        out.push(S.text({
          key: 'rc.h', x: 500, y: 54, anchor: 'top', text: 'What you now understand',
          size: 27, bold: true, tone: 'accent', cls: 'center'
        }));
        out.push(S.text({
          key: 'rc.sub', x: 500, y: 92, anchor: 'top', text: lessonTitle,
          size: 14, tone: 'muted', cls: 'center'
        }));
        /* Fit the bullets between the subtitle and the button (y 136..490): measure each
           one, then spread the spare height as gaps, shrinking the type if it is tight. */
        var top = 136, bottom = 490, i, size = 14.5, lineH = 21, perLine = 92;
        function heights() {
          return summary.map(function (s) {
            return Math.max(30, Math.ceil(stripHtml(s).length / perLine) * lineH);
          });
        }
        var hs = heights(), total = hs.reduce(function (a, b) { return a + b; }, 0);
        if (total + (summary.length - 1) * 8 > bottom - top) {
          size = 13; lineH = 18.5; perLine = 104; hs = heights();
          total = hs.reduce(function (a, b) { return a + b; }, 0);
        }
        var gap = summary.length > 1 ? (bottom - top - total) / (summary.length - 1) : 0;
        gap = Math.max(4, Math.min(24, gap));
        var y = top + Math.max(0, (bottom - top - total - gap * (summary.length - 1)) / 2);
        for (i = 0; i < summary.length; i++) {
          var mid = y + hs[i] / 2;
          out.push(S.box({
            key: 'rc.b' + i, x: 116, y: mid - 15, w: 30, h: 30, anchor: 'tl',
            text: String(i + 1), tone: 'green', bold: true, size: 13.5,
            delay: i * 90, allowOverlap: true
          }));
          out.push(S.text({
            key: 'rc.t' + i, x: 160, y: mid, anchor: 'left', w: 712,
            html: summary[i], size: size, tone: 'neutral', cls: 'wrap neutraltext',
            delay: i * 90, allowOverlap: true
          }));
          y += hs[i] + gap;
        }
        out.push(S.html({
          key: 'rc.next', x: 500, y: 552, anchor: 'bottom', w: 420, h: 42,
          html: '<a class="hm-btn" style="width:100%;justify-content:center;height:40px" href="' + nextHref + '">' +
            (info.next ? 'Next lesson: ' + esc(nextLabel) : esc(nextLabel)) + ' →</a>',
          delay: summary.length * 90 + 150
        }));
        return out;
      },
      onEnter: function (ctx) {
        if (!quiz.length) return;
        var h = '<div class="lv-quiz"><h3>Check your understanding</h3>' +
          '<p class="lv-quiz-sub">' + quiz.length + ' question' + (quiz.length === 1 ? '' : 's') + ' — no score, just feedback.</p>';
        for (var i = 0; i < quiz.length; i++) {
          var q = quiz[i];
          h += '<div class="lv-q" data-q="' + i + '"><p class="lv-q-text"><span class="n">' + (i + 1) + '.</span>' + q.q + '</p>';
          for (var j = 0; j < q.options.length; j++) {
            h += '<button class="lv-opt" type="button" data-q="' + i + '" data-o="' + j + '">' + q.options[j] + '</button>';
          }
          h += '<div class="lv-why" hidden></div></div>';
        }
        h += '</div>';
        var box = document.createElement('div');
        box.innerHTML = h;
        ctx.panel.appendChild(box);
        box.addEventListener('click', function (e) {
          var b = e.target;
          while (b && b !== box && !b.classList.contains('lv-opt')) b = b.parentNode;
          if (!b || b === box) return;
          var qi = +b.getAttribute('data-q'), oi = +b.getAttribute('data-o');
          var q = quiz[qi];
          var wrap = box.querySelector('.lv-q[data-q="' + qi + '"]');
          var opts = wrap.querySelectorAll('.lv-opt');
          for (var k = 0; k < opts.length; k++) {
            opts[k].disabled = true;
            if (k === q.answer) { opts[k].className = 'lv-opt right'; opts[k].innerHTML += '<span class="mk">✓</span>'; }
            else if (k === oi) { opts[k].className = 'lv-opt wrong'; opts[k].innerHTML += '<span class="mk">✕</span>'; }
          }
          var why = wrap.querySelector('.lv-why');
          why.hidden = false;
          why.className = 'lv-why' + (oi === q.answer ? ' ok' : '');
          why.innerHTML = (oi === q.answer ? '<b>Correct. </b>' : '<b>Not quite. </b>') + (q.why || '');
        });
      }
    };
  }

  /* ======================================================================
     10. validate mode
     ====================================================================== */
  function runValidate(steps, stageEl, ctx, renderer, info, lessonTitle) {
    var errors = [], warns = [];
    var pre = document.createElement('pre');
    pre.id = 'lv-validate';
    document.body.appendChild(pre);
    stageEl.classList.add('lv-noanim');
    stageEl.style.transform = 'scale(1)';
    stageEl.style.left = '0px';
    stageEl.style.top = '0px';

    function label(i) { return 'step ' + (i + 1) + ' "' + (steps[i] && steps[i].title || '(untitled)') + '"'; }

    for (var i = 0; i < steps.length; i++) {
      var st = steps[i];
      if (!st.title) errors.push(label(i) + ': missing title');
      if (!st.text && !st.isFinal) errors.push(label(i) + ': missing text');
      if (!st.chapter && !st.isFinal) warns.push(label(i) + ': no chapter set');

      var items = null;
      try { items = flat(typeof st.scene === 'function' ? st.scene(S, ctx) : (st.scene || [])); }
      catch (e) { errors.push(label(i) + ': scene threw: ' + (e && e.message || e)); continue; }
      if (!items.length) warns.push(label(i) + ': scene is empty');

      var built = build(items);
      for (var j = 0; j < built.errors.length; j++) errors.push(label(i) + ': ' + built.errors[j]);

      try { renderer.render(built, false); }
      catch (e2) { errors.push(label(i) + ': render failed: ' + (e2 && e2.message || e2)); continue; }

      if (st.onEnter) {
        try { var cl = st.onEnter(ctx); if (typeof cl === 'function') cl(); }
        catch (e3) { errors.push(label(i) + ': onEnter threw: ' + (e3 && e3.message || e3)); }
      }
      measure(stageEl, built, renderer, label(i), warns);
    }

    var head = 'RESULT ' + (errors.length ? 'FAIL' : 'OK') +
      ' steps=' + steps.length + ' errors=' + errors.length + ' warnings=' + warns.length;
    var body = [head];
    body.push('LESSON ' + (info.id || lessonTitle));
    for (var a = 0; a < errors.length; a++) body.push('ERROR: ' + errors[a]);
    for (var b = 0; b < warns.length; b++) body.push('WARN: ' + warns[b]);
    pre.textContent = body.join('\n');
    document.title = 'VALIDATE ' + (errors.length ? 'FAIL' : 'OK');
  }

  function measure(stageEl, built, renderer, label, warns) {
    var sr = stageEl.getBoundingClientRect();
    var i, j, key, el, r;
    var boxes = [];

    for (i = 0; i < built.atoms.length; i++) {
      var a = built.atoms[i];
      el = renderer.els[a.key];
      if (!el) continue;
      r = el.getBoundingClientRect();
      var box = { x: r.left - sr.left, y: r.top - sr.top, w: r.width, h: r.height };
      var isLine = a.kind === 'seg' || a.kind === 'head';

      /* out of bounds */
      if (!isLine) {
        var tol = 1;
        if (box.x < -tol || box.y < -tol || box.x + box.w > STAGE_W + tol || box.y + box.h > STAGE_H + tol) {
          warns.push(label + ': "' + a.key + '" sticks out of the stage (x=' + Math.round(box.x) +
            ' y=' + Math.round(box.y) + ' right=' + Math.round(box.x + box.w) + ' bottom=' + Math.round(box.y + box.h) + ')');
        }
      }
      /* text overflow inside a sized element */
      if (a.w != null && el.scrollWidth > el.clientWidth + 2 && el.clientWidth > 0) {
        warns.push(label + ': "' + a.key + '" text is wider than its box (' + el.scrollWidth + ' > ' + el.clientWidth + ')');
      }
      if (a.h != null && el.scrollHeight > el.clientHeight + 2 && el.clientHeight > 0) {
        warns.push(label + ': "' + a.key + '" text is taller than its box (' + el.scrollHeight + ' > ' + el.clientHeight + ')');
      }
      /* tiny text */
      if (a.size != null && a.size < 11) {
        warns.push(label + ': "' + a.key + '" font size ' + a.size + 'px is below the 11px minimum');
      }
      if (a.ov && !a.allowOverlap && !a.dim && (a.opacity == null || a.opacity > 0.2)) {
        boxes.push({ key: a.key, box: box });
      }
    }
    /* composite rectangles (matrix / bars / doc / code blocks) */
    for (i = 0; i < built.rects.length; i++) {
      var rc = built.rects[i];
      if (!rc.box || rc.allowOverlap) continue;
      var dup = false;
      for (j = 0; j < boxes.length; j++) if (boxes[j].key === rc.key) { dup = true; break; }
      if (!dup) boxes.push({ key: rc.key, box: rc.box });
    }

    /* partial overlaps */
    for (i = 0; i < boxes.length; i++) {
      for (j = i + 1; j < boxes.length; j++) {
        var A = boxes[i].box, B = boxes[j].box;
        var ix = Math.min(A.x + A.w, B.x + B.w) - Math.max(A.x, B.x);
        var iy = Math.min(A.y + A.h, B.y + B.h) - Math.max(A.y, B.y);
        if (ix <= 2 || iy <= 2) continue;
        var area = ix * iy;
        if (area < 24) continue;
        var aIn = A.x >= B.x - 2 && A.y >= B.y - 2 && A.x + A.w <= B.x + B.w + 2 && A.y + A.h <= B.y + B.h + 2;
        var bIn = B.x >= A.x - 2 && B.y >= A.y - 2 && B.x + B.w <= A.x + A.w + 2 && B.y + B.h <= A.y + A.h + 2;
        if (aIn || bIn) continue;
        warns.push(label + ': "' + boxes[i].key + '" and "' + boxes[j].key + '" overlap by ' +
          Math.round(ix) + '×' + Math.round(iy) + 'px');
      }
    }
  }

  /* ======================================================================
     11. export
     ====================================================================== */
  LV.create = create;
  LV.build = build;
  LV.highlight = highlight;
  window.LV = LV;

})();
