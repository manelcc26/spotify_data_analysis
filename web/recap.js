const W = 720, H = 1280, SEC = 4;
function rank(list, key, n = 5, weight = p => p.ms/60000) {
  const m = new Map();
  for (const p of list) m.set(key(p), (m.get(key(p)) || 0) + weight(p));
  return [...m].filter(x => x[1] > 0).sort((a,b) => b[1]-a[1]).slice(0, n);
}
const num = v => Math.round(v).toLocaleString('en');
function scenes(list) {
  const years = [...new Set(list.map(p => p.Year))].sort();
  const one = years.length === 1, key = one ? 'Month' : 'Year';
  const chapters = [...new Set(list.map(p => p[key]))].sort().map(c => {
    const part = list.filter(p => p[key] === c);
    const [artist, mins] = rank(part, p => p.artist, 1)[0];
    const title = one ? new Date(c+'-15').toLocaleString('en', {month:'long'}) : c;
    return {title, big:artist, lines:[`${num(mins)} minutes together`, 'Top song: ' + rank(part, p => p.track, 1)[0][0]]};
  });
  const full = p => +(p.ms >= 30000), song = p => `${p.track}\u0001${p.artist}`;
  const artists = rank(list, p => p.artist).map(([n,v]) => [n, `${num(v)} minutes`]);
  const songs = rank(list, song, 5, full).map(([k,v]) => { const [t,a] = k.split('\u0001'); return [t, `${a}, ${num(v)} plays`]; });
  const albums = rank(list.filter(p => p.album), p => `${p.album}\u0001${p.artist}`).map(([k]) => k.split('\u0001'));
  const [day, dayMins] = rank(list, p => p.Day, 1)[0];
  const total = list.reduce((s,p) => s + p.ms, 0) / 60000;
  return [
    {title:'Your life in music', big:one ? years[0] : `${years[0]} to ${years.at(-1)}`, lines:[]},
    {title:'You listened for', big:num(total), lines:['minutes', `That is ${num(total/1440)} full days`]},
    ...chapters,
    {title:'Your top artists', tops:artists},
    {title:'Your top songs', tops:songs},
    {title:'Your top albums', tops:albums},
    {title:'Your biggest day', big:day, lines:[`${num(dayMins)} minutes. Was everything OK?`]},
    ...facts(list, full, song),
    {title:'That was your recap', tops:artists},
  ].filter(s => !s.tops || s.tops.length);
}
function facts(list, full, song) {
  const out = [];
  const add = (title, big, ...lines) => out.push({title, big, lines});
  const [loop] = rank(list, p => `${song(p)}\u0001${p.Day}`, 1, full);
  if (loop && loop[1] > 2) add('On repeat', `${loop[1]} times`, `"${loop[0].split('\u0001')[0]}" in a single day.`, 'The neighbours know the words now.');
  const [skip] = rank(list, song, 1, p => +(p.ms < 30000));
  if (skip && skip[1] > 2) add('It is complicated', skip[0].split('\u0001')[0], `You dropped it before 30 seconds ${num(skip[1])} times.`, 'And yet it keeps coming back.');
  const night = list.filter(p => full(p) && p.Hour < '05:00').length;
  if (night) add('Night owl report', num(night), 'songs played between midnight and 5 am.', 'Sleep is just a suggestion.');
  const days = [...new Set(list.map(p => p.Day))].sort().map(d => Date.parse(d) / 864e5);
  let best = 1, run = 1;
  for (let i = 1; i < days.length; i++) { run = days[i] - days[i-1] === 1 ? run + 1 : 1; best = Math.max(best, run); }
  add('Longest streak', `${best} days`, 'in a row with something playing.', 'Silence never stood a chance.');
  const once = rank(list, p => p.artist, Infinity, full).filter(x => x[1] === 1).length;
  if (once) add('Just one date', num(once), 'artists got exactly one play from you.', 'You never called them back.');
  return out;
}
function wrap(g, text, y, size, weight = 400) {
  g.font = `${weight} ${size}px system-ui, sans-serif`;
  let line = '';
  const put = () => { g.fillText(line, W/2, y, W-80); y += size*1.25; };
  for (const word of String(text).split(' ')) {
    const next = line ? line + ' ' + word : word;
    if (line && g.measureText(next).width > W-80) { put(); line = word; } else line = next;
  }
  put();
  return y;
}
function paint(g, s, i, t) {
  g.fillStyle = `hsl(${(255 + i*37) % 360} 45% 16%)`; g.fillRect(0,0,W,H);
  // record-like rings that pulse behind the text
  g.strokeStyle = 'rgba(255,255,255,.08)'; g.lineWidth = 2;
  for (let r = 100; r < 800; r += 45) { g.beginPath(); g.arc(W/2, H, r + 8*Math.sin(t*4 + r), 0, 7); g.stroke(); }
  g.textAlign = 'center';
  const ease = k => Math.max(0, Math.min(1, k*2));
  g.globalAlpha = ease(t) * ease(SEC - t);
  g.fillStyle = '#ffb347';
  let y = wrap(g, s.title, 300, 48, 700) + 70;
  g.fillStyle = '#f4f1fa';
  if (s.big) y = wrap(g, s.big, y, 80, 800) + 40;
  s.tops?.forEach(([name, sub], n) => {
    const top = 470 + n*140;
    g.textAlign = 'left';
    g.fillStyle = '#ffb347'; g.font = '800 72px system-ui, sans-serif'; g.fillText(n+1, 60, top+25);
    g.fillStyle = '#f4f1fa'; g.font = '700 36px system-ui, sans-serif'; g.fillText(name, 150, top, W-200);
    g.fillStyle = '#c9c3da'; g.font = '28px system-ui, sans-serif'; g.fillText(sub, 150, top+42, W-200);
    g.textAlign = 'center';
  });
  s.lines?.forEach((l, n) => { if (t > .25*n) y = wrap(g, l, y, 34) + 24; });
  g.globalAlpha = 1;
}
export function recap(list, out) {
  if (!list.length) { out.textContent = 'Nothing to recap for this year.'; return; }
  const all = scenes(list);
  out.innerHTML = `<p><label>Add your own music (optional) <input type="file" accept="audio/*"></label></p>
    <button>Play and record</button> <button id="card">Save top artists image</button> <span role="status">Takes ${all.length*SEC} seconds. Keep this tab visible.</span>
    <canvas width="${W}" height="${H}" style="display:block;width:100%;max-width:360px;margin:12px 0"></canvas><p></p>`;
  const canvas = out.querySelector('canvas'), button = out.querySelector('button');
  const music = out.querySelector('input'), status = out.querySelector('span'), link = out.querySelector('p:last-child');
  const g = canvas.getContext('2d');
  paint(g, all[0], 0, 1);
  out.querySelector('#card').onclick = () => {
    if (button.disabled) return;
    paint(g, all.at(-1), all.length-1, 1);
    const a = document.createElement('a');
    a.href = canvas.toDataURL(); a.download = 'my-top-artists.png'; a.click();
  };
  button.onclick = async () => {
    button.disabled = true; link.textContent = '';
    let audio, source, recorder;
    try {
      const stream = canvas.captureStream(30);
      if (music.files[0]) {
        audio = new AudioContext();
        const dest = audio.createMediaStreamDestination();
        source = audio.createBufferSource();
        source.buffer = await audio.decodeAudioData(await music.files[0].arrayBuffer());
        source.loop = true; source.connect(dest); source.connect(audio.destination);
        stream.addTrack(dest.stream.getAudioTracks()[0]);
      }
      const type = ['video/mp4', 'video/webm'].find(t => MediaRecorder.isTypeSupported(t));
      recorder = new MediaRecorder(stream, {mimeType:type});
      const chunks = [];
      recorder.ondataavailable = e => chunks.push(e.data);
      recorder.onstop = () => {
        audio?.close(); button.disabled = false;
        if (!canvas.isConnected) return;
        const ext = type.split('/')[1];
        link.innerHTML = `<a download="my-recap.${ext}" href="${URL.createObjectURL(new Blob(chunks, {type}))}">Download video (.${ext})</a>`;
      };
      recorder.start(); source?.start();
      const start = performance.now();
      const frame = now => {
        const t = Math.max(0, (now - start)/1000), i = Math.floor(t/SEC);
        if (!canvas.isConnected || i >= all.length) return recorder.stop();
        paint(g, all[i], i, t % SEC);
        requestAnimationFrame(frame);
      };
      requestAnimationFrame(frame);
    } catch {
      audio?.close(); button.disabled = false;
      status.textContent = 'Recording failed. Try another music file or a different browser.';
    }
  };
}
