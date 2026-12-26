// Cloudflare Pages Function: keeps the Spotify secret on the server.
export async function onRequestPost({request, env}) {
  const items = (await request.json()).slice(0, 50).filter(x => /^[A-Za-z0-9]{22}$/.test(x.track));
  if (!items.length) return Response.json({});
  const auth = await fetch('https://accounts.spotify.com/api/token', {method:'POST',
    headers:{Authorization:'Basic ' + btoa(`${env.SPOTIFY_CLIENT_ID}:${env.SPOTIFY_CLIENT_SECRET}`)},
    body:new URLSearchParams({grant_type:'client_credentials'})});
  if (!auth.ok) return new Response('auth failed', {status:502});
  const headers = {Authorization:'Bearer ' + (await auth.json()).access_token};
  const get = async path => { const r = await fetch('https://api.spotify.com/v1/' + path, {headers}); if (!r.ok) throw new Error(r.status); return r.json(); };
  const {tracks} = await get('tracks?ids=' + items.map(x => x.track));
  const ids = {};
  for (const x of items) {
    const t = tracks.find(t => t?.id === x.track || t?.linked_from?.id === x.track);
    const a = t?.artists.find(a => a.name === x.name);
    if (a) ids[x.name] = a.id;
  }
  const list = Object.values(ids);
  if (!list.length) return Response.json({});
  const {artists} = await get('artists?ids=' + list);
  return Response.json(Object.fromEntries(Object.entries(ids).map(([n,id]) => [n, artists.find(a => a?.id === id)?.genres ?? []])));
}
