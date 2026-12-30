const $ = id => document.getElementById(id);
const D = JSON.parse($('data').textContent), LIVE = JSON.parse($('live-data').textContent);
const COLOR = { first: '#f0652f', revised: '#00a88f', cdc: '#a06bf0', mix: '#f6c776', pack: '#77818b', white: '#fff' };
const LABEL = { first: 'First model', revised: 'Revised model', cdc: 'CDC ensemble', flat: 'Nothing changes', recorded: 'Recorded' };
const DAY = 864e5, phone = () => innerWidth < 760;
const time = iso => Date.parse(iso + 'T00:00:00Z');
const iso = t => new Date(t).toISOString().slice(0, 10);
const say = (day, year = true) => new Date(time(day)).toLocaleDateString('en-US', { timeZone: 'UTC', month: 'long', day: 'numeric', ...(year && { year: 'numeric' }) });
const num = v => v == null ? 'n/a' : Math.round(v).toLocaleString('en-US');
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const sum = a => a.some(v => v == null) ? null : a.reduce((x, y) => x + y, 0);
const PLACES = D.places.length;

// small drawing helpers
function svg(tag, attrs = {}, ...kids) {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  e.append(...kids.filter(k => k != null));
  return e;
}
const label = (x, y, text, attrs = {}) => svg('text', { x, y, 'font-size': 15, ...attrs }, text);
const path = points => 'M' + points.map(p => p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('L');
function shape(kind, x, y, r) {
  if (kind === 'cdc') return svg('rect', { x: x - r, y: y - r, width: 2 * r, height: 2 * r, fill: COLOR.cdc, stroke: '#000', 'stroke-width': 1.5, transform: `rotate(45 ${x} ${y})` });
  return svg('circle', { cx: x, cy: y, r, fill: COLOR[kind], stroke: '#000', 'stroke-width': kind === 'pack' ? 1 : 2 });
}
const tip = $('tip');
function hover(node, text) {
  const place = e => {
    tip.textContent = text; tip.hidden = false;
    const box = tip.getBoundingClientRect();
    tip.style.left = Math.max(8, Math.min(innerWidth - box.width - 8, e.clientX + 14)) + 'px';
    tip.style.top = (e.clientY + 18 + box.height > innerHeight ? e.clientY - box.height - 12 : e.clientY + 18) + 'px';
  };
  node.addEventListener('pointermove', place);
  node.addEventListener('pointerleave', () => { tip.hidden = true; });
  return node;
}
function table(node, head, rows, left = []) {
  node.innerHTML = '<thead><tr>' + head.map((h, i) => `<th scope="col"${left.includes(i) ? ' class="text"' : ''}>${esc(h)}</th>`).join('') + '</tr></thead><tbody>' +
    rows.map(r => '<tr>' + r.map((v, i) => `<td${left.includes(i) ? ' class="text"' : ''}>${v && v.html ? v.html : esc(v)}</td>`).join('') + '</tr>').join('') + '</tbody>';
}
const dotted = (key, text) => ({ html: `<i class="dot" style="background:${COLOR[key] || 'transparent'}${key === 'flat' ? ';border:2px solid #77818b' : ''}"></i>${esc(text)}` });
function key(node, items) {
  node.replaceChildren(...items.map(([kind, text, style]) => {
    const s = svg('svg', { width: style === 'line' ? 26 : 16, height: 16, 'aria-hidden': 'true' });
    if (style === 'line') s.append(svg('path', { d: 'M1 8H25', stroke: COLOR[kind], 'stroke-width': kind === 'pack' ? 1.5 : 3.5 }));
    else if (style === 'ring') s.append(svg('circle', { cx: 8, cy: 8, r: 5.5, fill: '#000', stroke: COLOR[kind], 'stroke-width': 3 }));
    else s.append(shape(kind, 8, 8, kind === 'pack' ? 5 : kind === 'cdc' ? 5 : 7));
    const span = document.createElement('span'); span.append(s, text); return span;
  }));
}
function buttons(node, options, now, pick) {
  node.replaceChildren(...options.map(([id, text]) => {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = text; b.setAttribute('aria-pressed', id === now);
    b.onclick = () => { for (const other of node.children) other.setAttribute('aria-pressed', other === b); pick(id); };
    return b;
  }));
}
const options = (node, list, now) => { node.replaceChildren(...list.map(([v, t]) => new Option(t, v, v === now, v === now))); };

// overview: one lane per period, one dot per entry
const rank = (period, lead = 0) => D.rank.filter(r => r[0] === period && r[1] === lead)
  .map(r => ({ name: r[2], kind: r[3], ratio: r[4], ratioLog: r[5], miss: r[6], inside: r[7], ahead: r[8], aheadLog: r[9], of: r[10] }));
// head to head: only forecasts that both sides made
const duel = (period, model) => D.audit.counts.find(r => r.period === period && r.model === model && r.lead === 0 && r.scale === 'wis');
const LOW = 0.4, HIGH = 1.45;
function swarm(items, x, r) {
  const placed = [];
  for (const item of [...items].sort((a, b) => a.ratio - b.ratio)) {
    const cx = x(item.ratio);
    for (let k = 0; ; k++) {
      const dy = (k % 2 ? 1 : -1) * Math.ceil(k / 2) * (r * 0.9);
      if (placed.every(p => (p.cx - cx) ** 2 + (p.dy - dy) ** 2 >= (2 * r + 0.6) ** 2)) { placed.push({ ...item, cx, dy }); break; }
    }
  }
  return placed;
}
function drawLanes() {
  const small = phone(), host = $('lanes');
  host.replaceChildren();
  D.periods.forEach((p, i) => {
    const all = rank(p.id), first = all.find(r => r.name === 'first'), revised = all.find(r => r.name === 'revised'), cdc = all.find(r => r.name === 'FluSight-ensemble');
    const one = duel(p.id, D.audit.first[p.id]), two = duel(p.id, 'C3');
    const lane = document.createElement('div'); lane.className = 'lane';
    lane.innerHTML = `<div><h3>${p.title}</h3><p><span class="t-first">First model</span>: ahead of <b>${one.ahead} of ${one.entries}</b></p><p><span class="t-revised">Revised model</span>: ahead of <b>${two.ahead} of ${two.entries}</b></p></div>`;
    const box = document.createElement('div'); lane.append(box); host.append(lane);
    const W = Math.max(300, box.clientWidth), last = i === D.periods.length - 1, H = (small ? 118 : 128) + (last ? 30 : 0), mid = small ? 64 : 70, r = small ? 4 : 5.5;
    const x = v => 10 + (Math.min(HIGH, v) - LOW) / (HIGH - LOW) * (W - 24);
    const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, height: H, role: 'img', 'aria-label': `${p.title}. First model ahead of ${one.ahead} of ${one.entries} research entries. Revised model ahead of ${two.ahead} of ${two.entries}.` });
    s.append(svg('path', { d: `M${x(LOW)} ${mid}H${x(HIGH)}`, stroke: '#262b30' }), svg('path', { d: `M${x(1)} 22V${mid + 46}`, stroke: '#59626b', 'stroke-dasharray': '4 4' }));
    const entries = all.filter(e => e.kind === 'entry'), off = entries.filter(e => e.ratio > HIGH);
    for (const e of swarm(entries.filter(e => e.ratio <= HIGH), x, r)) s.append(hover(shape('pack', e.cx, mid + e.dy, r), `${e.name}: ${e.ratio.toFixed(2)} times the baseline's error`));
    if (off.length) s.append(label(W, mid + 40, `${off.length} further right`, { 'text-anchor': 'end', 'font-size': 14 }));
    s.append(hover(shape('cdc', x(cdc.ratio), mid, small ? 5 : 6.5), `CDC ensemble: ${cdc.ratio.toFixed(2)} times the baseline's error, ahead of ${cdc.ahead} of ${cdc.of}`));
    for (const [k, e] of [['first', first], ['revised', revised]]) {
      s.append(svg('path', { d: `M${x(e.ratio)} 26V${mid}`, stroke: COLOR[k], 'stroke-width': 3 }), hover(shape(k, x(e.ratio), mid, small ? 9 : 11), `${LABEL[k]}: ${e.ratio.toFixed(2)} times the baseline's error`));
      const near = Math.abs(x(first.ratio) - x(revised.ratio)) < (small ? 66 : 112), left = near && e.ratio === Math.min(first.ratio, revised.ratio);
      s.append(label(x(e.ratio) + (near ? (left ? 4 : -4) : 0), 18, small ? (k === 'first' ? 'First' : 'Revised') : LABEL[k], { 'text-anchor': near ? (left ? 'end' : 'start') : 'middle', style: 'fill:' + (k === 'first' ? '#ff8d61' : '#3fd6bf'), 'font-weight': 600, 'font-size': small ? 15 : 17 }));
    }
    if (last) {
      s.append(label(x(1), H - 6, small ? 'CDC baseline' : 'same error as the CDC baseline', { 'text-anchor': 'middle' }), label(x(LOW), H - 6, small ? 'better' : 'smaller error'), label(x(HIGH), H - 6, small ? 'worse' : 'larger error', { 'text-anchor': 'end' }));
    }
    box.append(s);
  });
}

// forecasts of all groups from one date
const WEEKS = D.recorded.weeks.map(time);
const recordedAt = place => WEEKS.map((_, i) => place < 0 ? sum(D.recorded.counts.map(c => c[i])) : D.recorded.counts[place][i]);
const three = (values, place, total) => place < 0 ? total : [0, 1, 2].map(h => values[h * PLACES + place]);      // totals were added up before rounding
function view(day, place) {
  const d = D.days[day], known = place < 0 ? sum(d.known) : d.known[place];
  return { day, last: time(d.last), known, targets: [1, 2, 3].map(h => time(day) + (3 + 7 * h) * DAY), y: three(d.y, place, d.total.y),
    entries: d.entries.map(([i, v, t]) => ({ name: D.names[i], q: three(v, place, t) })).filter(e => e.q.every(v => v != null)), cdc: d.cdc && three(d.cdc, place, d.total.cdc),
    first: three(d.first[2], place, d.total.first), revised: three(d.revised[2], place, d.total.revised), range: place < 0 ? null : [three(d.revised[0], place), three(d.revised[4], place)] };
}
function tops(period, place) {
  const from = time(period.dates[0]) - 45 * DAY, to = time(period.dates.at(-1)) + 26 * DAY;
  const seen = recordedAt(place).filter((v, i) => WEEKS[i] >= from && WEEKS[i] <= to && v != null);
  const mine = period.dates.flatMap(day => { const v = view(day, place); return [...v.first, ...v.revised, ...(v.cdc || [])]; });
  return { from, to, top: Math.max(5, ...seen, ...mine.filter(v => v != null)) * 1.06 };
}
function ticks(top) {
  const rough = top / 4, unit = 10 ** Math.floor(Math.log10(rough)), step = [1, 2, 5, 10].map(k => k * unit).find(s => s >= rough);
  return Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step).filter(v => Number.isInteger(v));
}
function frame(host, H, from, to, top) {
  const small = phone(), W = Math.max(320, host.clientWidth), L = small ? 46 : 62, R = small ? 12 : 178, T = 18, B = 34;
  const x = t => L + (t - from) / (to - from) * (W - L - R), y = v => T + (1 - v / top) * (H - T - B);
  const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, height: H, role: 'img' }), id = host.id + '-clip';
  s.append(svg('defs', {}, svg('clipPath', { id }, svg('rect', { x: L, y: T - 6, width: W - L - R, height: H - T - B + 8 }))));
  for (const v of ticks(top)) s.append(svg('path', { d: `M${L} ${y(v)}H${W - R}`, stroke: v ? '#1d2125' : '#59626b' }), label(L - 9, y(v) + 5, num(v), { 'text-anchor': 'end' }));
  const m = new Date(from); m.setUTCDate(1); m.setUTCMonth(m.getUTCMonth() + 1);
  for (; +m < to; m.setUTCMonth(m.getUTCMonth() + 1)) s.append(svg('path', { d: `M${x(+m)} ${H - B}v6`, stroke: '#59626b' }), label(x(+m) + 4, H - B + 22, m.toLocaleDateString('en-US', { timeZone: 'UTC', month: 'short', ...(m.getUTCMonth() === 0 && { year: 'numeric' }) })));
  return { s, x, y, W, H, L, R, T, B, small, clip: `url(#${id})` };
}
function spread(marks, gap, low, high) {
  marks.sort((a, b) => a.y - b.y);
  marks.forEach((m, i) => { m.at = Math.max(m.y, i ? marks[i - 1].at + gap : low); });
  let limit = high;
  for (const m of [...marks].reverse()) { m.at = Math.min(m.at, limit); limit = m.at - gap; }
  return marks;
}
function drawFan(host, day, place, scale, H) {
  const v = view(day, place);
  if (phone()) scale = { ...scale, from: Math.max(scale.from, time(day) - 60 * DAY), to: Math.min(scale.to, time(day) + 45 * DAY) };
  const f = frame(host, H, scale.from, scale.to, scale.top), { s, x, y } = f, g = svg('g', { 'clip-path': f.clip });
  const line = q => path([[x(v.last), y(v.known)], ...q.map((n, i) => [x(v.targets[i]), y(n)])]);
  const truth = recordedAt(place).map((n, i) => [WEEKS[i], n]).filter(p => p[0] >= scale.from - 7 * DAY && p[0] <= scale.to && p[1] != null);
  g.append(svg('rect', { x: x(time(day)), y: 0, width: Math.max(0, x(v.targets[2]) - x(time(day))), height: H - f.B, fill: '#101316' }));
  if (v.range) g.append(svg('path', { d: path([[x(v.last), y(v.known)], ...v.range[1].map((n, i) => [x(v.targets[i]), y(n)]), ...v.range[0].map((n, i) => [x(v.targets[i]), y(n)]).reverse()]) + 'Z', fill: COLOR.revised, 'fill-opacity': .2 }));
  let off = 0;
  for (const e of v.entries) {
    if (e.q.some(n => n > scale.top)) off++;
    const thin = svg('path', { d: line(e.q), fill: 'none', stroke: COLOR.pack, 'stroke-width': 1.4, 'stroke-opacity': .62, 'stroke-linejoin': 'round' });
    const wide = hover(svg('path', { d: line(e.q), fill: 'none', stroke: 'transparent', 'stroke-width': 9 }), `${e.name}: ${e.q.map(num).join(', ')}`);
    wide.addEventListener('pointerenter', () => { thin.setAttribute('stroke', '#fff'); thin.setAttribute('stroke-opacity', 1); thin.setAttribute('stroke-width', 2.4); });
    wide.addEventListener('pointerleave', () => { thin.setAttribute('stroke', COLOR.pack); thin.setAttribute('stroke-opacity', .62); thin.setAttribute('stroke-width', 1.4); });
    g.append(thin, wide);
  }
  const past = truth.filter(p => p[0] <= v.last), next = truth.filter(p => p[0] >= v.last), pts = a => a.map(p => [x(p[0]), y(p[1])]);
  if (past.length > 1) g.append(svg('path', { d: path(pts(past)), fill: 'none', stroke: '#fff', 'stroke-width': 3 }));
  if (next.length > 1) g.append(svg('path', { d: path(pts(next)), fill: 'none', stroke: '#fff', 'stroke-width': 3, 'stroke-dasharray': '2 5', 'stroke-linecap': 'round' }));
  for (const k of ['cdc', 'first', 'revised']) if (v[k] && v[k].every(n => n != null)) {
    g.append(svg('path', { d: line(v[k]), fill: 'none', stroke: '#000', 'stroke-width': 7 }), svg('path', { d: line(v[k]), fill: 'none', stroke: COLOR[k], 'stroke-width': 3.6, 'stroke-linejoin': 'round' }));
    v[k].forEach((n, i) => g.append(hover(shape(k, x(v.targets[i]), y(n), k === 'cdc' ? 4 : 5.5), `${LABEL[k]}, week ending ${say(iso(v.targets[i]), false)}: ${num(n)}`)));
  }
  v.y.forEach((n, i) => { if (n != null) g.append(hover(shape('white', x(v.targets[i]), y(n), 5.5), `Recorded, week ending ${say(iso(v.targets[i]), false)}: ${num(n)}`)); });
  s.append(g);
  s.append(svg('path', { d: `M${x(time(day))} ${f.T - 8}V${H - f.B}`, stroke: '#8b949d', 'stroke-dasharray': '3 4' }));
  const left = x(time(day)) > f.L + (f.small ? 155 : 190), side = { 'text-anchor': left ? 'end' : 'start' }, sx = x(time(day)) + (left ? -8 : 8);
  s.append(label(sx, f.T + 2, 'Forecast made ' + say(day, false), { ...side, style: 'fill:#fff' }));
  if (off) s.append(label(sx, f.T + 22, `${off} ${off === 1 ? 'entry goes' : 'entries go'} off the top`, { ...side, 'font-size': 14 }));
  if (!f.small) {
    const marks = [['recorded', v.y[2]], ['first', v.first[2]], ['revised', v.revised[2]], ['cdc', v.cdc && v.cdc[2]]].filter(m => m[1] != null)
      .map(([k, n]) => ({ k, n, y: Math.max(f.T, y(n)) }));
    const tx = x(v.targets[2]) + 14;
    for (const m of spread(marks, 20, f.T + 40, H - f.B - 4)) {
      s.append(svg('path', { d: `M${x(v.targets[2]) + 7} ${m.y}L${tx - 2} ${m.at}`, stroke: COLOR[m.k] || '#fff' }));
      s.append(label(tx + 2, m.at + 5, `${m.k === 'cdc' ? 'CDC ensemble' : LABEL[m.k]} ${num(m.n)}`, { 'font-weight': 600, 'font-size': 16, style: `fill:${{ first: '#ff8d61', revised: '#3fd6bf', cdc: '#c5a4ff' }[m.k] || '#fff'};paint-order:stroke;stroke:#000;stroke-width:5px` }));
    }
  }
  s.setAttribute('aria-label', `Forecasts made ${say(day)}. The table below lists the numbers.`);
  host.replaceChildren(s);
  return v;
}
function numbers(node, v) {
  const row = (k, q) => [dotted(k === 'recorded' ? 'white' : k, LABEL[k]), ...q.map(num)];
  const short = t => new Date(t).toLocaleDateString('en-US', { timeZone: 'UTC', month: 'short', day: 'numeric' });
  table(node, phone() ? ['Week ending', ...v.targets.map(short)] : ['', ...v.targets.map(t => 'Week ending ' + say(iso(t), false))], [row('recorded', v.y), row('revised', v.revised), row('first', v.first), ...(v.cdc && v.cdc.every(n => n != null) ? [row('cdc', v.cdc)] : []), row('flat', [v.known, v.known, v.known])]);
}
function closer(v, k, h) { const mine = Math.abs(v[k][h] - v.y[h]); return v.entries.filter(e => Math.abs(e.q[h] - v.y[h]) > mine).length; }
function sentence(v) {
  const h = v.y[1] != null ? 1 : 0, n = v.entries.length, week = say(iso(v.targets[h]), false);
  if (v.y[h] == null) return 'No settled count is available for this date yet.';
  if (!n) return `Hospitals recorded ${num(v.y[h])} for the week ending ${week}. The archive has no group forecasts for this date.`;
  const high = v.entries.filter(e => e.q[h] > v.y[h]).length;
  return `Hospitals recorded ${num(v.y[h])} for the week ending ${week}. ${high} of ${n} entries were too high. The first model was closer than ${closer(v, 'first', h)}, the revised model than ${closer(v, 'revised', h)}.`;
}
const fan = { period: D.periods[1], i: D.periods[1].dates.indexOf('2026-01-07'), timer: null };
function drawOverviewFan() {
  const day = fan.period.dates[fan.i];
  $('fan-slider').max = fan.period.dates.length - 1; $('fan-slider').value = fan.i;
  $('fan-date').textContent = say(day); $('fan-slider').setAttribute('aria-valuetext', say(day));
  const v = drawFan($('fan'), day, -1, tops(fan.period, -1), phone() ? 330 : 470);
  $('fan-say').textContent = sentence(v); numbers($('fan-table'), v);
}
function stop() { clearInterval(fan.timer); fan.timer = null; $('fan-play').textContent = 'Play'; }
buttons($('fan-period'), D.periods.map(p => [p.id, p.title]), fan.period.id, id => { stop(); fan.period = D.periods.find(p => p.id === id); fan.i = Math.floor(fan.period.dates.length / 2); drawOverviewFan(); });
$('fan-slider').oninput = e => { stop(); fan.i = +e.target.value; drawOverviewFan(); };
$('fan-play').onclick = () => {
  if (fan.timer) return stop();
  if (fan.i >= fan.period.dates.length - 1) fan.i = -1;
  const step = () => { if (fan.i >= fan.period.dates.length - 1) return stop(); fan.i++; drawOverviewFan(); };
  $('fan-play').textContent = 'Pause'; step(); fan.timer = setInterval(step, 1100);
};

// league table
const trial = { period: 'winter_2025', lead: 0, sample: 'hub' };
const trialLabels = {C3: 'Revised model', half_mix: '50/50 blend', 'FluSight-ensemble': 'CDC ensemble',
  forest: 'Trees', forest_history: 'Trees + older winter', persistence: 'No change'};
const shades = {C3: 'var(--revised)', half_mix: '#f6c776', 'FluSight-ensemble': 'var(--cdc)'};
function drawTrial() {
  const rows = D.audit.scores.filter(r => r.period === trial.period && r.lead === trial.lead && r.sample === trial.sample);
  const find = id => rows.find(r => r.model === id);
  const a = find('C3'), b = find('half_mix'), c = find('FluSight-ensemble');
  const listed = [a,b,c].filter(Boolean);
  const max = Math.max(...listed.map(r => r.wis));
  $('trial-bars').innerHTML = listed.map(r =>
    `<div class="barline"><span>${trialLabels[r.model]}</span><i style="background:${shades[r.model]};width:${100*r.wis/max}%"></i><b>${r.wis.toFixed(2)}</b></div>`).join('');
  const action = b.wis < a.wis ? 'lowered' : 'raised';
  const delta = (100*Math.abs(b.wis/a.wis-1)).toFixed(1);
  const difference = Math.abs(a.mae-b.mae).toFixed(1) + (b.mae < a.mae ? ' fewer' : ' more');
  $('trial-copy').textContent = `The blend ${action} the error score by ${delta}% compared with the revised model. Its middle estimate missed by ${b.mae.toFixed(1)} admissions on average, ${difference} per forecast.` +
    (c ? (b.wis>c.wis ? ' The CDC ensemble scored lower.' : ' The blend scored lower than the CDC ensemble.') : '');
  $('trial-size').textContent = `${num(b.rows)} matched forecasts per method from ${b.dates} Wednesdays. The blend scored lower than the revised model on ${b.wins_vs_C3} of them.`;
  const omitted = D.audit.omissions.filter(r=>r.period===trial.period && r.metric==='wis').at(-1);
  $('stability-note').hidden = trial.sample!=='hub' || trial.lead!==0;
  $('stability-note').textContent = omitted.dropped===4
    ? 'The blend improved the score in ' + omitted.places_better + ' of 52 places. I dropped four consecutive forecast dates at a time. The change ranged from ' + Math.abs(omitted.min_gain).toFixed(1) + ' points worse to ' + omitted.max_gain.toFixed(1) + ' better. The winter result depends on which weeks count.'
    : 'The blend improved the score in ' + omitted.places_better + ' of 52 places. Leaving out one date at a time, its advantage ranged from ' + omitted.min_gain.toFixed(1) + ' to ' + omitted.max_gain.toFixed(1) + ' points. Six dates tell us little about a winter peak.';
  table($('trial-table'), ['Model','Error score','Average miss','95% covered','Mean width'], rows.slice().sort((x,y)=>x.wis-y.wis).map(r=>
    [trialLabels[r.model], r.wis.toFixed(2), r.mae.toFixed(1), (100*r.coverage).toFixed(1)+'%', r.width.toFixed(1)]), [0]);
}
buttons($('trial-period'), D.periods.map(p => [p.id, p.title]), trial.period, id => { trial.period=id; drawTrial(); });
$('trial-lead').onchange=e=>{trial.lead=+e.target.value;drawTrial();};
$('trial-sample').onchange=e=>{trial.sample=e.target.value;drawTrial();};
const janRow = id => D.audit.turn.find(r=>r.model===id);
const turnWarning = `For the week ending January 24, 2026 the revised model projected ${num(janRow('C3').q500)} admissions and the blend projected ${num(janRow('half_mix').q500)}. Hospitals recorded ${num(janRow('half_mix').y)}.`;
$('turn-note').innerHTML=esc(turnWarning)+' <a href="#wrong">Examine the miss</a>';
$('wrong-mix').textContent='At the same 17-day lead, the first model was closer during the rise and the revised model was closer during the decline.';
table($('two-weeks'), ['Forecast made','Week ending','First model','Revised model','50/50 blend','Recorded'],
  [D.audit.rise,D.audit.turn].map(group => {
    const prediction = id => num(group.find(r => r.model === id).q500);
    return [say(group[0].origin), say(group[0].target_end), prediction('v1'), prediction('C3'),
            prediction('half_mix'), num(group[0].y)];
  }), [0,1]);
function direct() {
  const rows=D.audit.counts.filter(r=>r.period===league.period && r.lead===league.lead && r.scale===(league.log?'log_wis':'wis'));
  table($('direct'), ['Model','Lower error than','Drop one date','Complete entries'],rows.map(r=>
    [trialLabels[r.model] || 'First model', `${r.ahead} of ${r.entries}`, `${r.low} to ${r.high}`, `${r.ahead_full} of ${r.full}`]),[0]);
}

const league = { period: 'winter_2025', lead: 0, log: 0 };
function drawLeague() {
  direct();
  const k = league.log ? 'ratioLog' : 'ratio', all = rank(league.period, league.lead).filter(r => r.name !== 'flat').sort((a, b) => a[k] - b[k]);
  const lo = 0.3, hi = Math.min(2, Math.max(1.3, ...all.map(r => r[k]))), at = v => (Math.min(hi, v) - lo) / (hi - lo) * 100;
  const ahead = r => (league.log ? r.aheadLog : r.ahead), of = all.filter(e => e.kind === 'entry').length;
  const own = n => all.find(r => r.name === n), title = D.periods.find(p => p.id === league.period).title;
  $('league-say').innerHTML = `${title} by baseline ratio. The <span class="t-first">first model</span> ranks ahead of ${ahead(own('first'))} of ${of} entries and the <span class="t-revised">revised model</span> ranks ahead of ${ahead(own('revised'))}.`;
  let place = 0;
  const rows = all.map(r => {
    const mine = r.kind === 'own', cdc = r.kind === 'cdc', name = LABEL[r.name] || r.name;
    if (r.kind === 'entry') place++;
    const where = `--at:${at(r[k]).toFixed(1)}%;--one:${at(1).toFixed(1)}%`;
    return `<div class="row ${mine ? 'mine ' + r.name : cdc ? 'cdc' : ''}" title="${esc(name)}: average miss ${r.miss} admissions, ${Math.round(r.inside * 100)}% of outcomes inside the 95% range"><span>${mine || cdc ? '' : place}</span><span class="name">${esc(name)}</span><span class="bar" style="${where}"><span class="one"></span></span><span>${r[k].toFixed(2)}</span></div>`;
  });
  $('league').innerHTML = `<div class="row head"><span></span><span class="name">Entry</span><span class="bar"><span style="left:${at(1).toFixed(1)}%;transform:translateX(-50%)">CDC baseline</span></span><span>Error</span></div>` + rows.join('');
}
buttons($('league-period'), D.periods.map(p => [p.id, p.title]), league.period, id => { league.period = id; drawLeague(); });
$('league-lead').onchange = e => { league.lead = +e.target.value; drawLeague(); };
$('league-scale').onchange = e => { league.log = +e.target.value; drawLeague(); };

// maps
const map = { day: '2026-01-07', lead: 1, who: 'revised', place: D.places.findIndex(p => p[1] === 'TX') };
const mix = (a, b, t) => '#' + [1, 3, 5].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - t) + parseInt(b.slice(i, i + 2), 16) * t).toString(16).padStart(2, '0')).join('');
const shade = c => c == null ? '#000' : mix('#23272b', c > 0 ? '#e0559b' : '#3f8fe6', Math.min(1, Math.abs(c) / .7));
const inkOn = hex => { const [r, g, b] = [1, 3, 5].map(i => (parseInt(hex.slice(i, i + 2), 16) / 255) ** 2.2), l = .2126 * r + .7152 * g + .0722 * b; return (l + .05) / .05 > 1.05 / (l + .05) ? '#000' : '#fff'; };
const change = (v, known) => v == null || !known ? null : v / known - 1;
const signed = c => c == null ? 'n/a' : Math.round(c * 100) === 0 ? '0%' : (c > 0 ? '+' : '\u2212') + Math.abs(Math.round(c * 100)) + '%';
function tiles(host, values, known, what) {
  const S = 52, s = svg('svg', { viewBox: `0 0 ${11 * S} ${8 * S}`, role: 'group', 'aria-label': what });
  D.places.forEach(([, letters, row, col, name], i) => {
    const c = change(values[i], known[i]), ink = inkOn(shade(c));
    const g = svg('g', { class: 'tile', tabindex: 0, role: 'button', 'aria-pressed': i === map.place, 'aria-label': `${name}, ${signed(c)}` },
      svg('rect', { x: col * S + 1.5, y: row * S + 1.5, width: S - 3, height: S - 3, fill: shade(c), stroke: c == null ? '#4a525a' : 'none' }),
      label(col * S + S / 2, row * S + 24, letters, { 'font-size': 17, 'font-weight': 600, style: 'fill:' + ink }),
      label(col * S + S / 2, row * S + 41, signed(c), { 'font-size': 13, style: 'fill:' + ink }));
    const pick = () => { map.place = i; $('place').value = i; drawMap(); };
    g.onclick = pick; g.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); $(host.id).querySelectorAll('.tile')[i].focus(); } };
    s.append(hover(g, `${name}: ${num(known[i])} at the time, ${num(values[i])} ${what}`));
  });
  host.replaceChildren(s);
}
const periodOf = day => D.periods.find(p => p.dates.includes(day));
function drawMap() {
  const d = D.days[map.day], cut = v => v.slice(map.lead * PLACES, (map.lead + 1) * PLACES), name = LABEL[map.who];
  const guess = map.who === 'cdc' ? d.cdc && cut(d.cdc) : cut(d[map.who][2]), truth = cut(d.y), week = say(iso(time(map.day) + (10 + 7 * map.lead) * DAY));
  $('map-left').textContent = `What the ${map.who === 'cdc' ? 'CDC ensemble' : name.toLowerCase()} expected`;
  if (guess) tiles($('tiles-forecast'), guess, d.known, 'forecast'); else $('tiles-forecast').textContent = 'The archive has no CDC ensemble for this date.';
  if (truth.every(v => v == null)) $('tiles-recorded').textContent = 'No settled count for this week yet.'; else tiles($('tiles-recorded'), truth, d.known, 'recorded');
  const both = guess ? truth.map((v, i) => [change(guess[i], d.known[i]), change(v, d.known[i])]).filter(p => p[0] != null && p[1] != null) : [];
  $('map-say').textContent = both.length ? `Week ending ${week}: ${both.filter(p => p[0] > 0).length} places were expected to rise and ${both.filter(p => p[1] > 0).length} did. The direction was right in ${both.filter(p => Math.sign(p[0]) === Math.sign(p[1])).length} of ${both.length}.` : `Week ending ${week}`;
  $('place-title').textContent = `${D.places[map.place][4]}, forecast from ${say(map.day)}`;
  numbers($('place-table'), drawFan($('place-fan'), map.day, map.place, tops(periodOf(map.day), map.place), phone() ? 310 : 400));
}
$('map-date').replaceChildren(...D.periods.map(p => { const g = document.createElement('optgroup'); g.label = p.title; g.append(...p.dates.map(d => new Option(say(d), d))); return g; }));
$('map-date').value = map.day; $('map-lead').value = map.lead; $('map-who').value = map.who;
options($('place'), D.places.map((p, i) => [i, p[4]]), map.place);
$('map-date').onchange = e => { map.day = e.target.value; drawMap(); };
$('map-lead').onchange = e => { map.lead = +e.target.value; drawMap(); };
$('map-who').onchange = e => { map.who = e.target.value; drawMap(); };
$('place').onchange = e => { map.place = +e.target.value; drawMap(); };
$('map-scale').innerHTML = `Fell by 70% or more <i style="background:linear-gradient(90deg,#3f8fe6,#23272b,#e0559b)"></i> rose by 70% or more`;

// January 7
function drawJanuary() {
  const host = $('january'), v = view('2026-01-07', -1), small = phone(), W = Math.max(320, host.clientWidth), H = small ? 214 : 226, mid = small ? 116 : 122, r = small ? 5 : 8;
  const top = 80000, x = n => 12 + n / top * (W - 24), s = svg('svg', { viewBox: `0 0 ${W} ${H}`, height: H, role: 'img', 'aria-label': 'All 32 research entries expected more than the 16,633 admissions that were recorded. The first model expected 63,998, the revised model 43,451 and the blend 54,606.' });
  for (let n = 0; n <= top; n += small ? 20000 : 10000) s.append(svg('path', { d: `M${x(n)} 58V${H - 34}`, stroke: '#1d2125' }), label(x(n), H - 12, num(n), { 'text-anchor': n ? n === top ? 'end' : 'middle' : 'start' }));
  for (const e of swarm(v.entries.map(e => ({ name: e.name, ratio: e.q[1] })), x, r)) s.append(hover(shape('pack', e.cx, mid + e.dy, r), `${e.name}: ${num(e.ratio)}`));
  const marks = [['white', v.y[1], 'Recorded', '#fff', 'start'], ['cdc', v.cdc[1], 'CDC ensemble', '#c5a4ff', 'end'], ['revised', v.revised[1], 'Revised model', '#3fd6bf', 'start'], ['first', v.first[1], 'First model', '#ff8d61', 'middle']];
  for (const [k, n, text, ink, anchor] of marks) {
    const dx = anchor === 'end' ? 8 : anchor === 'start' ? -8 : 0, high = small && k === 'cdc', style = { 'text-anchor': anchor, 'font-weight': 600, 'font-size': 17, style: 'fill:' + ink };
    s.append(svg('path', { d: `M${x(n)} ${high ? 4 : 48}V${mid}`, stroke: COLOR[k], 'stroke-width': 3 }), hover(shape(k, x(n), mid, k === 'cdc' ? 7 : small ? 9 : 12), `${text}: ${num(n)}`));
    if (high) s.append(label(x(n), -3, 'CDC ' + num(n), { ...style, 'text-anchor': 'middle' }));
    else s.append(label(x(n) + dx, 18, small ? text.replace(' model', '') : text, style), label(x(n) + dx, 39, num(n), style));
  }
  const mixed = janRow('half_mix').q500;                     // the blend hangs below the line, where there is room
  s.append(svg('path', { d: `M${x(mixed)} ${mid}V${mid + 40}`, stroke: COLOR.mix, 'stroke-width': 3 }), hover(shape('mix', x(mixed), mid, small ? 9 : 12), `50/50 blend: ${num(mixed)}`),
    label(x(mixed), mid + 57, `Blend ${num(mixed)}`, { 'text-anchor': 'middle', 'font-weight': 600, 'font-size': 17, style: 'fill:' + COLOR.mix }));
  if (small) { s.setAttribute('viewBox', `0 -18 ${W} ${H + 18}`); s.setAttribute('height', H + 18); }
  host.replaceChildren(s);
}

// two suspects
const TESTS = [['C0', 'first', 'dot', 'First model'], ['C3', 'revised', 'dot', 'No seasonal inputs'], ['H0', 'first', 'ring', 'One more winter'], ['H3', 'revised', 'ring', 'Both changes']];
function drawTests() {
  const host = $('tests'), small = phone(), W = Math.max(320, host.clientWidth), L = small ? 8 : 230, R = 18, lane = small ? 78 : 62, H = 3 * lane + 52, tried = Object.fromEntries(D.tried.map(t => [t[0], t.slice(4)]));
  const lo = 40, hi = 145, x = p => L + (p - lo) / (hi - lo) * (W - L - R), s = svg('svg', { viewBox: `0 0 ${W} ${H}`, height: H, role: 'img', 'aria-label': 'Error of four versions as a share of the error made by assuming nothing changes. The numbers are in the table of every model below.' });
  for (let p = 40; p <= 140; p += 20) s.append(svg('path', { d: `M${x(p)} 0V${3 * lane}`, stroke: p === 100 ? '#8b949d' : '#1d2125', 'stroke-dasharray': p === 100 ? '4 4' : null }), label(x(p), 3 * lane + 20, p + '%', { 'text-anchor': 'middle' }));
  s.append(label(small ? W / 2 : x(100), H - 8, small ? '100% = error of assuming nothing changes' : 'the error of assuming that nothing changes', { 'text-anchor': 'middle' }));
  D.periods.forEach((p, i) => {
    const y = i * lane + (small ? 50 : lane / 2);
    s.append(svg('path', { d: `M${L} ${y}H${W - R}`, stroke: '#262b30' }), label(small ? L : 0, small ? i * lane + 22 : y + 6, p.title, { 'font-size': small ? 17 : 19, 'font-weight': 600, style: 'fill:#fff' }));
    const seen = [];
    for (const [id, color, kind, text] of TESTS) {
      const share = 100 * tried[id][i] / tried.persistence[i], up = seen.filter(v => Math.abs(x(v) - x(share)) < 17).length;
      seen.push(share);
      const cy = y - up * 15, c = kind === 'dot' ? svg('circle', { cx: x(share), cy, r: 10, fill: COLOR[color], stroke: '#000', 'stroke-width': 2 }) : svg('circle', { cx: x(share), cy, r: 8, fill: '#000', stroke: COLOR[color], 'stroke-width': 4.5 });
      s.append(hover(c, `${text}, ${p.title}: error score ${tried[id][i].toFixed(1)}, ${share.toFixed(0)}% of assuming nothing changes`));
    }
  });
  host.replaceChildren(s);
}
key($('tests-key'), TESTS.map(([, color, kind, text]) => [color, text, kind]));
table($('tried'), ['Model', 'What it is', 'Rule', ...D.periods.map(p => p.title)], [...D.tried].sort((a, b) => (a[3] ?? 1e9) - (b[3] ?? 1e9)).map(t => [t[0], t[1], ...t.slice(3).map(v => v == null ? 'n/a' : v.toFixed(1))]), [1]);

// live record
function drawLive() {
  if (!LIVE || !LIVE.newest) return;
  const N = LIVE.newest, order = D.places.map(p => p[0]), at = order.indexOf($('live-place').value || '48');
  const code = order[at], research = N.study && N.study[code], q = N.champion[code], counts = N.counts[code], weeks = N.weeks.map(time);
  $('live-empty').hidden = true; $('live-full').hidden = false;
  $('live-say').textContent = (LIVE.rehearsal ? 'Simulation, not a live record. ' : '') + `${LIVE.dates.length} forecast ${LIVE.dates.length === 1 ? 'date' : 'dates'} saved. The newest is ${say(N.origin)}.`;
  $('live-title').textContent = `${D.places[at][4]}, forecast from ${say(N.origin)}`;
  const missing = !q || q.length !== 3 || !counts || !counts.some(v=>v!=null);
  $('live-now').hidden = $('live-fan').hidden = missing;
  if (missing) {
    $('live-title').textContent += ' (no complete forecast available)';
    return;
  }
  const targets = q.map(r => time(r[0]));
  const known = counts.map((v, i) => [weeks[i], v]).filter(p => p[1] != null), top = Math.max(5, ...known.map(p => p[1]), ...q.map(r => r[1][4]), ...(research || []).map(r => r[1][4])) * 1.06;
  const f = frame($('live-fan'), phone() ? 310 : 400, weeks[0], targets[2] + 6 * DAY, top), end = known.at(-1), pts = a => a.map(p => [f.x(p[0]), f.y(p[1])]);
  const drawn = [['first', q], ['revised', research]].filter(d => d[1]);
  for (const [k, rows] of drawn) f.s.append(svg('path', { d: path(pts([end, ...rows.map(r => [time(r[0]), r[1][4]]), ...rows.map(r => [time(r[0]), r[1][0]]).reverse()])) + 'Z', fill: COLOR[k], 'fill-opacity': .18 }));
  for (const [k, rows] of drawn) {
    f.s.append(svg('path', { d: path(pts([end, ...rows.map(r => [time(r[0]), r[1][2]])])), fill: 'none', stroke: COLOR[k], 'stroke-width': 3.6 }));
    for (const r of rows) f.s.append(hover(shape(k, f.x(time(r[0])), f.y(r[1][2]), 5.5), `${LABEL[k]}, week ending ${say(r[0], false)}: ${num(r[1][2])}, 95% range ${num(r[1][0])} to ${num(r[1][4])}`));
  }
  f.s.append(svg('path', { d: path(pts(known)), fill: 'none', stroke: '#fff', 'stroke-width': 3 }));
  f.s.setAttribute('aria-label', 'Newest live forecast. The table below lists the numbers.'); $('live-fan').replaceChildren(f.s);
  const range = r => `${num(r[1][0])} to ${num(r[1][4])}`;
  table($('live-now'), ['Week ending', 'First model (official)', '95% range', ...(research ? ['Revised model', '95% range'] : [])], q.map((r, i) => [say(r[0]), num(r[1][2]), range(r), ...(research ? [num(research[i][1][2]), range(research[i])] : [])]));
  const names = { Approved: ['first', 'First model (official)'], 'Recent history': ['revised', 'Revised model'], 'No change': ['flat', 'Nothing changes'] };
  const pairs = LIVE.paired || [];
  $('live-wait').textContent = pairs.length ? 'Only forecasts with a settled outcome count, and every method is scored on the same ones. Lower is better.' : 'No outcome has settled yet. A count is final for this record 28 to 42 days after its week.';
  $('live-pairs').hidden = !pairs.length;
  if (pairs.length) table($('live-pairs'), ['Method', 'Error score', 'Average miss', 'Forecasts', 'Dates'], pairs.map(p => [dotted(...names[p[0]]), ...p.slice(1)]));
  table($('live-dates'), ['Forecast made', 'Scored', 'Waiting', 'First model', 'Nothing changes'], LIVE.dates.map(d => [say(d.origin), d.scored, d.pending, d.wis ?? 'n/a', d.base ?? 'n/a']));
  table($('live-receipts'), ['Forecast for', 'Saved at', 'CDC file', 'Model'], LIVE.receipts.map(r => [say(r.origin), r.issued_at, String(r.source_commit).slice(0, 10), r.model_version]));
  table($('live-log'), ['Entry'], LIVE.log.map(line => [Object.entries(line).map(([k, v]) => `${k}: ${typeof v === 'object' ? JSON.stringify(v) : v}`).join(', ')]), [0]);
}
options($('live-place'), D.places.map(p => [p[0], p[4]]), '48');
$('live-place').onchange = drawLive;

// pages
key($('lane-key'), [['pack', 'Entry from a research group'], ['cdc', 'CDC ensemble'], ['first', 'My first model'], ['revised', 'My revised model']]);
key($('place-key'), [['white', 'Recorded', 'line'], ['pack', 'Research groups', 'line'], ['cdc', 'CDC ensemble', 'line'], ['first', 'First model', 'line'], ['revised', 'Revised model with its 95% range', 'line']]);
key($('live-key'), [['white', 'Newest counts', 'line'], ['first', 'First model', 'line'], ['revised', 'Revised model', 'line']]);
const DRAW = { start: () => { drawTrial(); drawLanes(); drawOverviewFan(); }, teams: drawLeague, map: drawMap, wrong: () => { drawJanuary(); drawTests(); }, built: () => {}, live: drawLive };
const pages = [...document.querySelectorAll('main > section')], links = [...document.querySelectorAll('nav a')];
function show(id) {
  if (!DRAW[id]) id = 'start';
  stop(); tip.hidden = true;
  for (const p of pages) p.hidden = p.id !== 'page-' + id;
  for (const a of links) a.hash === '#' + id ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current');
  DRAW[id]();
}
const now = () => location.hash.slice(1) || 'start';
addEventListener('hashchange', () => { show(now()); scrollTo(0, 0); });
let width = innerWidth;
addEventListener('resize', () => { if (innerWidth !== width) { width = innerWidth; DRAW[pages.find(p => !p.hidden).id.slice(5)](); } });
show(now());
