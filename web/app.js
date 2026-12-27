import {unzip, strFromU8} from 'https://cdn.jsdelivr.net/npm/fflate@0.8.2/esm/browser.js';
import {recap} from './recap.js';
const $ = id => document.getElementById(id), pad = n => String(n).padStart(2,'0');
const day = d => `${d.getFullYear()}-${pad(d.getMonth()+1)}-${pad(d.getDate())}`;
const esc = s => String(s).replace(/[&<>"]/g, c => `&#${c.charCodeAt(0)};`);
let plays = [], rows = [], tab = 'Favorites';
const defaults = {year:'All', entity:'Songs', metric:'Plays', period:'Month', limit:25, search:'', stacked:false};
let states = {}, state;   // each tab keeps its own filters
const fmt = v => `${Math.round(v).toLocaleString()} ${state.metric.toLowerCase()}`;

function prepare(raw) {
  const seen = new Set();
  return raw.flatMap(e => {
    const uri = e.spotify_track_uri || e.spotify_episode_uri, id = `${e.ts}|${uri}|${e.ms_played}`;
    if (!uri || seen.has(id)) return [];
    seen.add(id);
    const d = new Date(e.ts), mon = new Date(d);   // local time, not UTC
    mon.setDate(d.getDate() - (d.getDay()+6) % 7);
    const pod = !e.spotify_track_uri;
    return [{ms:e.ms_played, pod, uri, country:e.conn_country,
      artist: pod ? e.episode_show_name : e.master_metadata_album_artist_name,
      track: pod ? e.episode_name : e.master_metadata_track_name,
      album: e.master_metadata_album_album_name,
      Day:day(d), Week:day(mon), Month:day(d).slice(0,7), Year:String(d.getFullYear()), Hour:pad(d.getHours())+':00'}];
  });
}
async function read(file) {
  const buf = new Uint8Array(await file.arrayBuffer());
  if (!file.name.endsWith('.zip')) return JSON.parse(strFromU8(buf));
  const files = await new Promise((ok, no) => unzip(buf,
    {filter: f => /(Streaming_History|endsong).*\.json$/i.test(f.name)}, (err, out) => err ? no(err) : ok(out)));
  return Object.values(files).flatMap(b => JSON.parse(strFromU8(b)));
}
$('file').onchange = async ev => {
  $('status').textContent = 'Reading your history…';
  try {
    plays = prepare((await Promise.all([...ev.target.files].map(read))).flat());
    if (!plays.length) throw 0;
    $('status').textContent = `${plays.length.toLocaleString()} plays loaded.`;
    $('tabs').hidden = false; states = {}; show();
  } catch {
    plays = []; $('tabs').hidden = true; $('controls').innerHTML = $('out').innerHTML = '';
    $('status').textContent = 'No streaming history found. Choose the Extended streaming history ZIP.';
  }
};

const name = (p, ent) => ent==='Artists' ? p.artist : `${ent==='Albums' ? p.album : p.track} (${p.artist})`;
const value = p => state.metric==='Plays' ? +(p.ms >= 30000) : p.ms/60000;
function sum(list, key) {
  const m = new Map();
  for (const p of list) { const k = key(p); m.set(k, (m.get(k) || 0) + value(p)); }
  return [...m].filter(x => x[1] > 0);
}
const top = a => a.sort((x,y) => y[1]-x[1]);

function select(key, options) {
  return `<label>${key[0].toUpperCase()+key.slice(1)} <select data-k="${key}">${options.map(o =>
    `<option ${String(o)===String(state[key])?'selected':''}>${o}</option>`).join('')}</select></label>`;
}
const tabs = ['Favorites','Timeline','Per period','Addictions','Clock','Countries','Podcasts','Genres','Recap'];
function show() {
  state = states[tab] ||= {...defaults};
  $('tip').hidden = true;
  $('tabs').innerHTML = tabs.map(t => `<button aria-current="${t===tab}">${t}</button>`).join('');
  const years = ['All', ...[...new Set(plays.map(p => p.Year))].sort()];
  let c = select('year', years) + (tab==='Recap' ? '' : select('metric', ['Plays','Minutes']));
  if (['Favorites','Per period','Addictions'].includes(tab)) c += select('entity', ['Songs','Artists','Albums']);
  if (['Timeline','Per period','Addictions'].includes(tab)) c += select('period', ['Day','Week','Month','Year']);
  if (['Favorites','Addictions','Podcasts'].includes(tab)) c += select('limit', [10,25,50,100,500]);
  if (tab==='Favorites') c += `<label class="check"><input type="checkbox" data-k="stacked" ${state.stacked?'checked':''}> Split by year</label><input data-k="search" placeholder="Search" aria-label="Search" value="${esc(state.search)}">`;
  $('controls').innerHTML = c + (['Genres','Recap'].includes(tab) ? '' : '<button id="csv">Download CSV</button>');
  draw();
}
function draw() {
  const list = plays.filter(p => p.pod === (tab==='Podcasts') && (state.year==='All' || p.Year===state.year));
  const {entity:ent, period:per} = state;
  let split;
  if (tab==='Favorites') {
    rows = top(sum(list, p => name(p, ent)));
    rows.forEach((r,i) => r[2] = i+1);
    rows = rows.filter(r => r[0].toLowerCase().includes(state.search.toLowerCase())).slice(0, state.limit);
    if (state.stacked) split = new Map(sum(list, p => name(p,ent)+'\u0001'+p.Year));
  } else if (tab==='Timeline') return timeline(list, per);
  else if (tab==='Per period' || tab==='Addictions') {
    rows = top(sum(list, p => p[per]+'\u0001'+name(p,ent)));
    if (tab==='Per period') {
      const best = new Map();
      for (const r of rows) { const k = r[0].split('\u0001')[0]; if (!best.has(k)) best.set(k, r); }
      rows = [...best].sort((a,b) => a[0].localeCompare(b[0])).map(x => x[1]);
    } else rows = rows.slice(0, state.limit);
    rows = rows.map(([k,v]) => [k.replace('\u0001', ', '), v]);
  } else if (tab==='Clock') {
    const hours = new Map(sum(list, p => p.Hour));
    rows = Array.from({length:24}, (_,h) => [`${pad(h)}:00-${pad((h+1)%24)}:00`, hours.get(pad(h)+':00') || 0]);
    return columns(rows.map((r,i) => i % 3 ? null : [i, r[0].slice(0,5)]).filter(Boolean));
  } else if (tab==='Countries') {
    const names = new Intl.DisplayNames(['en'], {type:'region'});
    rows = top(sum(list, p => /^[A-Z]{2}$/.test(p.country) ? names.of(p.country) : 'Unknown'));
  } else if (tab==='Podcasts') rows = top(sum(list, p => p.artist)).slice(0, state.limit);
  else if (tab==='Recap') return recap(list, $('out'));
  else return genres(list);
  render(split);
}
// every period between the first and last play, including silent ones
function timeline(list, per) {
  const totals = new Map(sum(list, p => p[per])), keys = new Set();
  const days = list.map(p => p.Day).sort();
  if (days.length) for (const d = new Date(days[0]+'T12:00'); day(d) <= days.at(-1); d.setDate(d.getDate()+1)) {
    const mon = new Date(d);
    mon.setDate(d.getDate() - (d.getDay()+6) % 7);
    keys.add({Day:day(d), Week:day(mon), Month:day(d).slice(0,7), Year:day(d).slice(0,4)}[per]);
  }
  rows = [...keys].map(k => [k, totals.get(k) || 0]);
  const len = per==='Year' || days[0]?.slice(0,4) !== days.at(-1)?.slice(0,4) ? 4 : 7;
  let ticks = rows.map((r,i) => [i, r[0].slice(0,len)]).filter((t,i,a) => !i || t[1] !== a[i-1][1]);
  const step = Math.ceil(ticks.length / 6);
  columns(ticks.filter((t,i) => i % step === 0));
}
function columns(ticks) {
  const max = rows.reduce((m,r) => Math.max(m, r[1]), 0), n = rows.length;
  if (!max) { $('out').innerHTML = '<p>Nothing to show for these filters.</p>'; return; }
  $('out').innerHTML = `${tab==='Clock' ? `<p class="mut">Peak: ${fmt(max)}</p>` : ''}<svg id="chart" viewBox="0 0 ${n} 100" preserveAspectRatio="none">${rows.map(([,v],i) =>
    `<rect x="${i}" y="${100-v/max*100}" width=".85" height="${v/max*100}"/>`).join('')}</svg>
    <div class="axis">${ticks.map(([i,t]) => `<span style="left:${i/n*100}%">${t}</span>`).join('')}</div>`;
}
function tooltip(e) {
  let text = e.target.dataset.tip;
  const chart = e.target.closest('#chart');
  if (chart) {
    const box = chart.getBoundingClientRect();
    const row = rows[Math.min(rows.length-1, Math.max(0, Math.floor((e.clientX-box.left) / box.width * rows.length)))];
    text = `${row[0]}: ${fmt(row[1])}`;
  }
  const tip = $('tip');
  tip.hidden = !text; tip.textContent = text || '';
  tip.style.left = Math.min(e.clientX+12, innerWidth - tip.offsetWidth - 8) + 'px';
  tip.style.top = Math.max(8, e.clientY - tip.offsetHeight - 10) + 'px';
}
$('out').onpointermove = $('out').onpointerdown = tooltip;
$('out').onpointerleave = e => { if (e.pointerType === 'mouse') $('tip').hidden = true; };
function render(split) {
  const max = rows.reduce((m,r) => Math.max(m, r[1]), 0);
  const years = split ? [...new Set(plays.map(p => p.Year))].sort() : [];
  const palette = ['#4e9cff','#ff8c42','#3ecf8e','#ff5d73','#b58cff','#ffd93d','#2fd4e0','#ff79d1','#a3d94f','#b98b6c','#e8e8e8','#8a8fa3','#1f5fbf','#b3372f','#1f8a55','#6b3fa0'];
  const color = i => palette[i % palette.length];
  const legend = years.map((y,i) => `<span style="color:${color(i)}">■ ${y}</span> `).join('');
  $('out').innerHTML = legend + (rows.map(([label,v,rank,tip]) => {
    const bar = split
      ? years.map((y,i) => `<i data-tip="${y}: ${fmt(split.get(label+'\u0001'+y)||0)}" style="width:${(split.get(label+'\u0001'+y)||0)/max*100}%;background:${color(i)}"></i>`).join('')
      : `<i data-tip="${esc(tip || fmt(v))}" style="width:${v/max*100}%"></i>`;
    return `<div class="row"><div><span>${rank ? rank+'. ' : ''}${esc(label)}</span><b>${Math.round(v).toLocaleString()}</b></div><div class="track">${bar}</div></div>`;
  }).join('') || '<p>Nothing to show for these filters.</p>');
}
async function genres(list) {
  const first = new Map(list.map(p => [p.artist, p.uri.split(':')[2]]));
  const artists = top(sum(list, p => p.artist)).slice(0, 200);
  $('out').textContent = 'Fetching genres for your top 200 artists…';
  try {
    const found = {};
    for (let i = 0; i < artists.length; i += 50) {
      const res = await fetch('api/genres', {method:'POST', body:JSON.stringify(artists.slice(i,i+50).map(([a]) => ({name:a, track:first.get(a)})))});
      if (!res.ok) throw 0;
      Object.assign(found, await res.json());
    }
    if (tab!=='Genres') return;
    const totals = new Map();
    for (const [a,v] of artists) for (const g of found[a] || []) totals.set(g, (totals.get(g)||0)+v);
    const minutes = new Map();
    for (const p of list) minutes.set(p.artist, (minutes.get(p.artist)||0) + p.ms/60000);
    rows = top([...totals]).slice(0, 25).map(([g,v]) => {
      const best = artists.filter(([a]) => found[a]?.includes(g)).map(([a]) => [a, minutes.get(a)]);
      const lines = top(best).slice(0, 5).map(([a,m], i) => `${i+1}. ${a}: ${Math.round(m).toLocaleString()} minutes`);
      return [g, v, 0, [`${g}: ${fmt(v)}`, ...lines].join('\n')];
    });
    render();
  } catch { if (tab==='Genres') $('out').textContent = 'Genres are unavailable. Check the Spotify keys on the server.'; }
}
$('tabs').onclick = e => { if (e.target.matches('button')) { tab = e.target.textContent; show(); } };
$('controls').oninput = e => {
  const k = e.target.dataset.k;
  if (k) { state[k] = k==='stacked' ? e.target.checked : e.target.value; draw(); }
};
$('controls').onclick = e => {
  if (e.target.id !== 'csv') return;
  const cell = s => `"${String(s).replace(/^[=+\-@]/, "'$&").replaceAll('"','""')}"`;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([['name,'+state.metric, ...rows.map(r => cell(r[0])+','+Math.round(r[1]))].join('\n')], {type:'text/csv'}));
  a.download = 'spotify-recap.csv'; a.click();
};
