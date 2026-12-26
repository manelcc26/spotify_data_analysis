import {unzip, strFromU8} from 'https://cdn.jsdelivr.net/npm/fflate@0.8.2/esm/browser.js';
import {recap} from './recap.js';
const $ = id => document.getElementById(id), pad = n => String(n).padStart(2,'0');
const day = d => `${d.getFullYear()}-${pad(d.getMonth()+1)}-${pad(d.getDate())}`;
const esc = s => String(s).replace(/[&<>"]/g, c => `&#${c.charCodeAt(0)};`);
let plays = [], rows = [], tab = 'Favorites';
const state = {year:'All', entity:'Songs', metric:'Plays', period:'Month', limit:25, search:'', stacked:false};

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
    $('tabs').hidden = false; state.year = 'All'; show();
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
  $('tabs').innerHTML = tabs.map(t => `<button aria-current="${t===tab}">${t}</button>`).join('');
  const years = ['All', ...[...new Set(plays.map(p => p.Year))].sort()];
  let c = select('year', years) + (tab==='Recap' ? '' : select('metric', ['Plays','Minutes']));
  if (['Favorites','Per period','Addictions'].includes(tab)) c += select('entity', ['Songs','Artists','Albums']);
  if (['Timeline','Per period','Addictions'].includes(tab)) c += select('period', ['Day','Week','Month','Year']);
  if (['Favorites','Addictions','Podcasts'].includes(tab)) c += select('limit', [10,25,50,100,500]);
  if (tab==='Favorites') c += `<label><input type="checkbox" data-k="stacked" ${state.stacked?'checked':''}> Split by year</label><input data-k="search" placeholder="Search" aria-label="Search" value="${esc(state.search)}">`;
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
  } else if (tab==='Timeline') rows = sum(list, p => p[per]).sort((a,b) => a[0].localeCompare(b[0]));
  else if (tab==='Per period' || tab==='Addictions') {
    rows = top(sum(list, p => p[per]+'\u0001'+name(p,ent)));
    if (tab==='Per period') {
      const best = new Map();
      for (const r of rows) { const k = r[0].split('\u0001')[0]; if (!best.has(k)) best.set(k, r); }
      rows = [...best].sort((a,b) => a[0].localeCompare(b[0])).map(x => x[1]);
    } else rows = rows.slice(0, state.limit);
    rows = rows.map(([k,v]) => [k.replace('\u0001', ', '), v]);
  } else if (tab==='Clock') rows = sum(list, p => p.Hour).sort();
  else if (tab==='Countries') {
    const names = new Intl.DisplayNames(['en'], {type:'region'});
    rows = top(sum(list, p => /^[A-Z]{2}$/.test(p.country) ? names.of(p.country) : 'Unknown'));
  } else if (tab==='Podcasts') rows = top(sum(list, p => p.artist)).slice(0, state.limit);
  else if (tab==='Recap') return recap(list, $('out'));
  else return genres(list);
  render(split);
}
function render(split) {
  const max = rows.reduce((m,r) => Math.max(m, r[1]), 0);
  const years = split ? [...new Set(plays.map(p => p.Year))].sort() : [];
  const color = i => `hsl(${i*47} 65% 60%)`;
  const legend = years.map((y,i) => `<span style="color:${color(i)}">■ ${y}</span> `).join('');
  $('out').innerHTML = legend + (rows.map(([label,v,rank]) => {
    const bar = split
      ? years.map((y,i) => `<i title="${y}" style="width:${(split.get(label+'\u0001'+y)||0)/max*100}%;background:${color(i)}"></i>`).join('')
      : `<i style="width:${v/max*100}%"></i>`;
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
    rows = top([...totals]).slice(0, 25); render();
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
