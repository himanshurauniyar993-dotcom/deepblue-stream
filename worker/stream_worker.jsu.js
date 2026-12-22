// Deep Blue Worker, one deployment, three jobs:
//   /schedule         -> the schedule (JSON) plus the server clock (serverNow) for the web player
//   /stream.m3u8 ...  -> a LIVE-style HLS playlist built from the schedule (any HLS player can open it)
//   everything else   -> the web pages in /player (index.html, admin.html), served by Workers static assets
// The schedule is read from the private GitHub repo file data/schedule.json.
// Secrets to add in Cloudflare (Worker -> Settings -> Variables and Secrets): GH_REPO ("username/repo") and GH_TOKEN (read-only, Contents).
//
// Stream part: turns the schedule into a LIVE-style HLS playlist.
// Any HLS player (VLC, Kodi, TV/IPTV apps, Safari, hls.js) can open:
//   /stream.m3u8      -> about 720p
//   /stream_hd.m3u8   -> about 1080p (if the episode has it)
// The Worker only writes the playlist. Video segments are loaded straight from Hugging Face.

const BACK = 20;      // seconds of already-played video kept in the playlist (limits rewinding)
const AHEAD = 12;     // seconds of upcoming video listed
const MIN_TARGET = 6; // EXT-X-TARGETDURATION, must be >= longest segment

const CORS = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*" };
const mem = new Map();
let net = { calls: 0, ms: 0 };   // outgoing requests of the current playlist request (shown in the Server-Timing header)

async function getText(u, ttl) {
  if (mem.size > 200) mem.clear();
  const m = mem.get(u);
  if (m && Date.now() - m.t < ttl * 1000) return m.v;
  const t0 = Date.now();
  const r = await fetch(u, { cf: { cacheTtl: ttl, cacheEverything: true } });
  if (!r.ok) throw new Error(u + " -> HTTP " + r.status);
  const v = await r.text();
  net.calls++; net.ms += Date.now() - t0;
  mem.set(u, { t: Date.now(), v });
  return v;
}

// the schedule, read from the private GitHub repo (cached for 5 s, so edits show up almost at once)
async function loadSchedule(env) {
  if (!env.GH_REPO || !env.GH_TOKEN) {
    throw Object.assign(new Error("Worker secrets GH_REPO and GH_TOKEN are not set"), { status: 500 });
  }
  const m = mem.get("schedule");
  if (m && Date.now() - m.t < 5000) return m.v;
  const t0 = Date.now();
  const r = await fetch("https://api.github.com/repos/" + env.GH_REPO + "/contents/data/schedule.json", {
    headers: { Authorization: "Bearer " + env.GH_TOKEN, Accept: "application/vnd.github.raw+json", "User-Agent": "deepblue-worker" }
  });
  net.calls++; net.ms += Date.now() - t0;
  if (r.status === 404) return { loop: false, episodes: [] };
  if (!r.ok) throw Object.assign(new Error("GitHub answered HTTP " + r.status + " (check GH_REPO and GH_TOKEN)"), { status: 502 });
  const v = await r.json();
  mem.set("schedule", { t: Date.now(), v });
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

async function buildPlaylist(target, sched) {
  if (sched.loop) throw Object.assign(new Error("schedule is in test-loop mode, set loop to false"), { status: 503 });
  const eps = sched.episodes.filter(e => e.status === "ready");
  const t = Date.now();
  const idx = eps.findIndex(e => t >= e.start && t < e.start + e.duration * 1000);
  if (idx < 0) {
    const nx = eps.filter(e => e.start > t).sort((a, b) => a.start - b.start)[0];
    let why;
    if (nx) why = "no show right now, next starts in " + Math.round((nx.start - t) / 1000) + " s";
    else if (!(sched.episodes || []).length) why = "no show scheduled: the schedule is EMPTY (data/schedule.json in GitHub has no episodes or does not exist). The Admin page must save to the same GitHub repo as this Worker's GH_REPO.";
    else if (!eps.length) why = "no show scheduled: the schedule has " + sched.episodes.length + " episode(s) but none has status ready";
    else {
      const endAt = Math.max(...eps.map(e => e.start + e.duration * 1000));
      why = "no show scheduled: all shows are over. The last one ended at " + new Date(endAt).toISOString() + " (UTC), now is " + new Date(t).toISOString() + " (UTC). Set a new start time in Admin.";
    }
    throw Object.assign(new Error(why), { status: 404 });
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

// ---- library: which episodes already exist in the Hugging Face dataset (read here, so the browser needs no cross-site call) ----
const DATASET = "jpingovernmen/watch-party-files";
const sumDur = txt => txt.split("\n").filter(l => l.startsWith("#EXTINF:")).reduce((a, l) => a + parseFloat(l.slice(8)), 0);

async function probeEpisode(id) {
  const url = "https://huggingface.co/datasets/" + DATASET + "/resolve/main/" + id + "/index.m3u8";
  const txt = await getText(url, 3600);
  if (!txt.includes("#EXT-X-STREAM-INF")) return { id, dur: sumDur(txt), qual: "single quality" };
  const L = txt.split("\n").map(x => x.trim());
  const heights = [];
  let best = null;
  for (let i = 0; i < L.length; i++) {
    const m = L[i].match(/BANDWIDTH=(\d+).*RESOLUTION=\d+x(\d+)/);
    if (m && L[i + 1]) { heights.push(+m[2]); if (!best || +m[1] > best.bw) best = { bw: +m[1], uri: L[i + 1] }; }
  }
  if (!best) throw new Error("no variants");
  const dur = sumDur(await getText(new URL(best.uri, url).href, 3600));
  return { id, dur, qual: heights.sort((a, b) => b - a).join("p + ") + "p" };
}

async function library() {
  const tree = JSON.parse(await getText("https://huggingface.co/api/datasets/" + DATASET + "/tree/main", 30));
  const dirs = tree.filter(x => x.type === "directory").map(x => x.path.split("/").pop())
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true })).slice(0, 20);   // free plan: at most 50 outgoing requests
  const res = await Promise.all(dirs.map(id => probeEpisode(id).catch(() => null)));
  return res.filter(Boolean);
}

export default {
  async fetch(req, env) {
    if (req.method === "OPTIONS") return new Response(null, { headers: CORS });
    const path = new URL(req.url).pathname;
    if (path === "/schedule" || path === "/schedule.json") {
      // for the web player: the schedule plus the server clock (serverNow), open to any website (CORS)
      try {
        const sched = await loadSchedule(env);
        return new Response(JSON.stringify({ ...sched, serverNow: Date.now() }),
          { headers: { ...CORS, "Content-Type": "application/json", "Cache-Control": "no-store" } });
      } catch (e) {
        return new Response(JSON.stringify({ error: String(e.message) }),
          { status: e.status || 502, headers: { ...CORS, "Content-Type": "application/json", "Cache-Control": "no-store" } });
      }
    }
    if (path === "/library") {
      try {
        const items = await library();
        return new Response(JSON.stringify({ items }), { headers: { ...CORS, "Content-Type": "application/json", "Cache-Control": "no-store" } });
      } catch (e) {
        return new Response(JSON.stringify({ error: "Could not read the video library: " + String(e.message) }),
          { status: 502, headers: { ...CORS, "Content-Type": "application/json", "Cache-Control": "no-store" } });
      }
    }
    if (!path.endsWith(".m3u8")) {
      return new Response("Not found. Pages: / and /admin.html. Streams: /stream.m3u8 (720p), /stream_hd.m3u8 (1080p). Data: /schedule, /library\n", { status: 404, headers: CORS });
    }
    try {
      const t0 = Date.now();
      net = { calls: 0, ms: 0 };
      const body = await buildPlaylist(path.includes("hd") ? 1080 : 720, await loadSchedule(env));
      const timing = "build;dur=" + (Date.now() - t0) + ", net;dur=" + net.ms + ';desc="' + net.calls + ' outgoing requests"';
      return new Response(body, { headers: { ...CORS, "Content-Type": "application/vnd.apple.mpegurl", "Cache-Control": "no-store", "Server-Timing": timing, "Access-Control-Expose-Headers": "Server-Timing" } });
    } catch (e) {
      return new Response(String(e.message) + "\n", { status: e.status || 502, headers: { ...CORS, "Cache-Control": "no-store" } });
    }
  }
};
