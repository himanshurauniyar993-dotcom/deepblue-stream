// Deep Blue stream worker: turns schedule.json into a LIVE-style HLS playlist.
// Any HLS player (VLC, Kodi, TV/IPTV apps, Safari, hls.js) can open:
//   /stream.m3u8      -> about 720p
//   /stream_hd.m3u8   -> about 1080p (if the episode has it)
// The Worker only writes the playlist. Video segments are loaded straight from Hugging Face.

const SCHEDULE_URL = "https://jpingovernmen-watch-player.static.hf.space/schedule.json";
const BACK = 20;      // seconds of already-played video kept in the playlist (limits rewinding)
const AHEAD = 12;     // seconds of upcoming video listed
const MIN_TARGET = 6; // EXT-X-TARGETDURATION, must be >= longest segment

const CORS = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*" };
const mem = new Map();

async function getText(u, ttl) {
  const m = mem.get(u);
  if (m && Date.now() - m.t < ttl * 1000) return m.v;
  const r = await fetch(u, { cf: { cacheTtl: ttl, cacheEverything: true } });
  if (!r.ok) throw new Error(u + " -> HTTP " + r.status);
  const v = await r.text();
  mem.set(u, { t: Date.now(), v });
  return v;
}

// list of segments {u, d} of one episode, choosing the rung closest to the wanted height
async function episodeSegs(ep, target) {
  let url = ep.playlist;
  let txt = await getText(url, 3600);
  if (txt.includes("#EXT-X-STREAM-INF")) {
    const L = txt.split("\n").map(s => s.trim());
    let best = null;
    for (let i = 0; i < L.length; i++) {
      const m = L[i].match(/RESOLUTION=\d+x(\d+)/);
      if (m && L[i + 1]) {
        const h = +m[1];
        const score = h <= target ? 1000 + h : -h;   // highest rung not above target, else the smallest above
        if (!best || score > best.score) best = { score, uri: L[i + 1] };
      }
    }
    if (!best) throw new Error("no variants in " + url);
    url = new URL(best.uri, url).href;
    txt = await getText(url, 3600);
  }
  const segs = [];
  let d = 0;
  for (const raw of txt.split("\n")) {
    const l = raw.trim();
    if (l.startsWith("#EXTINF:")) d = parseFloat(l.slice(8));
    else if (l && l[0] !== "#") segs.push({ u: new URL(l, url).href, d });
  }
  return segs;
}

async function buildPlaylist(target) {
  const sched = JSON.parse(await getText(SCHEDULE_URL, 15));
  if (sched.loop) throw Object.assign(new Error("schedule is in test-loop mode, set loop to false"), { status: 503 });
  const eps = sched.episodes.filter(e => e.status === "ready");
  const t = Date.now();
  const idx = eps.findIndex(e => t >= e.start && t < e.start + e.duration * 1000);
  if (idx < 0) {
    const nx = eps.filter(e => e.start > t).sort((a, b) => a.start - b.start)[0];
    throw Object.assign(new Error(nx ? "no show right now, next starts in " + Math.round((nx.start - t) / 1000) + " s" : "no show scheduled"), { status: 404 });
  }
  // segment lists for every episode up to the one after the current (needed for stable sequence numbers)
  const upto = Math.min(eps.length - 1, idx + 1);
  const lists = await Promise.all(eps.slice(0, upto + 1).map(e => episodeSegs(e, target)));
  const base = [];
  let acc = 0;
  for (let k = 0; k < lists.length; k++) { base.push(acc); acc += lists[k].length; }

  // flat timeline of the neighbouring episodes
  const from = Math.max(0, idx - 1);
  const entries = [];
  for (let k = from; k <= upto; k++) {
    let at = eps[k].start;
    lists[k].forEach((s, i) => {
      entries.push({ k, i, g: base[k] + i, start: at, end: at + s.d * 1000, d: s.d, u: s.u });
      at += s.d * 1000;
    });
  }
  const win = entries.filter(e => e.end > t - BACK * 1000 && e.start < t + AHEAD * 1000);
  if (!win.length) throw Object.assign(new Error("empty window"), { status: 503 });

  const targetD = Math.max(MIN_TARGET, Math.ceil(Math.max(...win.map(e => e.d))));
  const out = ["#EXTM3U", "#EXT-X-VERSION:3", "#EXT-X-TARGETDURATION:" + targetD,
               "#EXT-X-MEDIA-SEQUENCE:" + win[0].g, "#EXT-X-DISCONTINUITY-SEQUENCE:" + win[0].k];
  win.forEach((e, n) => {
    if (e.i === 0 && n > 0) out.push("#EXT-X-DISCONTINUITY");
    out.push("#EXT-X-PROGRAM-DATE-TIME:" + new Date(Math.round(e.start)).toISOString());
    out.push("#EXTINF:" + e.d.toFixed(3) + ",");
    out.push(e.u);
  });
  return out.join("\n") + "\n";
}

export default {
  async fetch(req) {
    if (req.method === "OPTIONS") return new Response(null, { headers: CORS });
    const path = new URL(req.url).pathname;
    if (!path.endsWith(".m3u8")) {
      return new Response("Deep Blue stream. Open /stream.m3u8 (720p) or /stream_hd.m3u8 (1080p) in any HLS player.\n", { headers: CORS });
    }
    try {
      const body = await buildPlaylist(path.includes("hd") ? 1080 : 720);
      return new Response(body, { headers: { ...CORS, "Content-Type": "application/vnd.apple.mpegurl", "Cache-Control": "no-store" } });
    } catch (e) {
      return new Response(String(e.message) + "\n", { status: e.status || 502, headers: { ...CORS, "Cache-Control": "no-store" } });
    }
  }
};
