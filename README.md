# Spotify recap (web version)
Run: `npx wrangler pages dev .` (or `python -m http.server` without genres).
Deploy on Cloudflare Pages: root directory `web`, no build command, output `.`.
For genres, set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET as secrets.
