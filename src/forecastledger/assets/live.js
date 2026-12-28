const N = D.newest, C = D.color[SEL];
const when = s => s.replace('T', ' ').slice(0, 16) + ' UTC';

redraw.week = () => {
  $('none').hidden = !!N; $('some').hidden = !N;
  if (!N) { $('none').innerHTML = '<h2>No forecast has been issued yet</h2><p>The weekly job writes one after the CDC archive is updated on a Wednesday, before 23:00 in New York. Until then, the <a href="replay.html">replay report</a> shows how the method did on past dates.</p>'; return; }
  const p = $('place').value, rows = N.champion[p], base = N.base[p], seen = N.counts[p], last = seen[seen.length - 1];
  if (!rows) { $('w-title').textContent = `${name[p]} had no current count, so it was left out`; ['w-big', 'w-range', 'w-chart', 'w-table'].forEach(i => $(i).innerHTML = ''); return; }
  const list = rows.map(([t, q]) => ({t, q}));
  $('w-title').textContent = `${name[p]}, week ending ${long(rows[0][0])}`;
  $('w-big').textContent = fmt(rows[0][1][2]) + ' admissions';
  $('w-range').textContent = `Middle half of the forecast: ${fmt(rows[0][1][1])} to ${fmt(rows[0][1][3])}. 95% range: ${fmt(rows[0][1][0])} to ${fmt(rows[0][1][4])}.`;
  $('w-held').textContent = D.held == null ? '' : `In the replay of past dates, 95% ranges like this one held ${pct(D.held)} of outcomes.` + (D.held < .9 ? ' Read it as too narrow.' : '');
  key($('w-key'), [[INK, 'Visible that day'], [C, D.label[SEL] + ' median'], [C, '50% and 95% range', 'area'], [D.color[BASE], D.label[BASE], 'dash']]);
  const end = ms(N.weeks[N.weeks.length - 1]), x = [ms(N.weeks[0]), ms(rows[2][0]) + 5 * DAY], top = Math.max(...seen, ...rows.map(r => r[1][4])) * 1.06;
  plot($('w-chart'), {height: 330, x, y: [0, top], xTicks: monthTicks(...x), label: `Visible counts and the issued forecast for ${name[p]}`,
    layers: [{line: N.weeks.map((w, i) => [ms(w), seen[i]]), color: INK}, ...fan(list, C), {line: [[end, last], [ms(rows[2][0]), base[2][1][2]]], color: D.color[BASE], dash: 1}, {dots: list.map(r => [ms(r.t), r.q[2]]), color: INK, r: 3.5}],
    hover: [...N.weeks.map((w, i) => ({x: ms(w), lines: ['Week ending ' + short(w), fmt(seen[i]) + ' visible']})), ...list.map(r => ({x: ms(r.t), lines: ['Week ending ' + short(r.t), 'Median ' + fmt(r.q[2]), '95% ' + fmt(r.q[0]) + ' to ' + fmt(r.q[4])]}))]});
  table($('w-table'), ['Week ending', 'Median', '50% range', '95% range', 'Last count, 95% range'], rows.map(([t, q], i) => [long(t), fmt(q[2]), `${fmt(q[1])} to ${fmt(q[3])}`, `${fmt(q[0])} to ${fmt(q[4])}`, `${fmt(base[i][1][0])} to ${fmt(base[i][1][4])}`]));
  const r = D.receipts[0];
  facts($('w-facts'), [['Issued', when(r.issued_at)], ['CDC release', long(r.origin)], ['Last count', `${fmt(last)}, week ending ${short(end)}`], ['Method', D.label[r.champion]], ['Model fitted on answers published before', long(r.fitted_before)], ['Source commit', r.source_commit.slice(0, 10)]]);
  const T = D.threads[p], pts = [...T.lines.flat(), ...T.outcomes], tx = [Math.min(...pts.map(q => ms(q[0]))) - 5 * DAY, Math.max(...pts.map(q => ms(q[0]))) + 5 * DAY];
  $('t-title').textContent = `Every issued forecast for ${name[p]}`;
  const weeks = [...new Set(pts.map(q => q[0]))].sort(), out = Object.fromEntries(T.outcomes);
  plot($('t-chart'), {height: 280, x: tx, y: [0, Math.max(...pts.map(q => q[1])) * 1.06], xTicks: monthTicks(...tx), label: `All issued forecasts for ${name[p]} and the outcomes so far`,
    layers: [...T.lines.flatMap(l => [{line: l.map(q => [ms(q[0]), q[1]]), color: C, width: 1.6, opacity: .85}, {dots: l.slice(-1).map(q => [ms(q[0]), q[1]]), color: C, r: 1.6}]), {dots: T.outcomes.map(q => [ms(q[0]), q[1]]), color: '#000', ring: INK, r: 4}],
    hover: weeks.map(w => ({x: ms(w), lines: ['Week ending ' + short(w), out[w] == null ? 'Outcome not published yet' : fmt(out[w]) + ' counted for scoring', ...T.lines.flatMap(l => l.filter(q => q[0] === w).map(q => fmt(q[1]) + ' forecast'))]}))});
};

redraw.track = () => {
  const done = D.dates.filter(d => d.scored), rows = done.reduce((a, d) => a + d.scored, 0), mean = k => done.reduce((a, d) => a + d[k] * d.scored, 0) / rows;
  $('r-title').textContent = !D.dates.length ? 'Nothing issued yet' : !done.length ? `${D.dates.length} forecast date${D.dates.length > 1 ? 's' : ''} waiting for answers` : `${done.length} of ${D.dates.length} forecast dates have answers`;
  $('r-text').textContent = !done.length ? 'An answer is the first count published 28 to 42 days after the target week, so the first scores arrive about six weeks after the first forecast.' :
    `So far the issued method, ${D.label[SEL]}, averages a WIS of ${num(mean('wis'))} against ${num(mean('base'))} for the last count. Lower is better. ${done.length < 8 ? 'Fewer than eight dates is too little to judge either one.' : ''}`;
  $('r-chart').innerHTML = ''; key($('r-key'), done.length > 1 ? [[C, D.label[SEL]], [D.color[BASE], D.label[BASE]]] : []);
  if (done.length > 1) { const x = [ms(done[0].origin) - 3 * DAY, ms(done[done.length - 1].origin) + 3 * DAY];
    plot($('r-chart'), {height: 280, x, y: [0, Math.max(...done.flatMap(d => [d.wis, d.base])) * 1.06], xTicks: monthTicks(...x), label: 'WIS by forecast date', layers: [[C, 'wis'], [D.color[BASE], 'base']].map(([color, k]) => ({line: done.map(d => [ms(d.origin), d[k]]), color})),
      hover: done.map(d => ({x: ms(d.origin), lines: ['Issued ' + short(d.origin), D.label[SEL] + ' ' + num(d.wis), D.label[BASE] + ' ' + num(d.base)]}))}); }
  table($('r-dates'), ['Forecast date', 'Scored', 'Pending', 'No usable answer', 'WIS', 'WIS, last count', 'Held by 95% range'], D.dates.slice().reverse().map(d => [long(d.origin), d.scored, d.pending, d.other, d.wis == null ? '' : num(d.wis), d.base == null ? '' : num(d.base), d.held == null ? '' : pct(d.held)]));
  table($('r-methods'), ['Method', 'WIS', 'Held by 95% range', 'Forecasts', 'Dates'], D.methods.map(([m, w, h, n, k]) => [D.label[m] + (m === SEL ? ', issued' : ''), num(w), pct(h), n.toLocaleString('en-US'), k]));
};

redraw.log = () => {
  const say = {issued: l => `Forecast written with model ${l.model}`, settled: l => `${l.outcomes} answers recorded`, missed: l => l.reasons.join('; '), rejected: l => l.reasons.join('; '), 'quality warning': l => `WIS ${l.champion_wis} against ${l.last_count_wis} for the last count. The last answer was published ${l.first_knowable}`};
  table($('l-table'), ['Recorded', 'Event', 'Release', 'Detail'], D.log.map(l => [when(l.at), l.event, l.key.slice(0, 10), say[l.event](l)]), [0, 1, 2, 3]);
  table($('l-receipts'), ['Forecast date', 'Issued', 'Model', 'Source commit'], D.receipts.map(r => [r.origin, when(r.issued_at), r.model_version, r.source_commit.slice(0, 10)]), [0, 1, 2, 3]);
};

$('flag').hidden = !D.rehearsal;
$('stamp').textContent = N ? `Newest forecast from the release of ${long(N.origin)}` : 'Waiting for the first release';
options($('place'), D.places, '48'); $('place').onchange = redraw.week;
