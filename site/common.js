const $ = (s, el = document) => el.querySelector(s);
const fmt = (v, d = 2) => (v == null || isNaN(v) ? "n/a" : "$" + Number(v).toFixed(d));
const pct = (v) => (v >= 0 ? "+" : "") + (v * 100).toFixed(0) + "%";
async function loadIndex() {
  const r = await fetch("data/index.json", { cache: "no-store" });
  return r.json();
}
function ago(ts) {
  const h = (Date.now() - Date.parse(ts)) / 3.6e6;
  return h < 1 ? Math.max(1, Math.round(h * 60)) + " min ago" : h < 48 ? Math.round(h) + " h ago" : Math.round(h / 24) + " days ago";
}
function header(active) {
  const links = [["index.html", "Index"], ["method.html", "Methodology"], ["data.html", "Open data"]];
  $("#hdr").innerHTML = `<header class="top"><div class="wrap">
    <a class="brand" href="index.html">Open GPU Index <span>OGI</span></a>
    <nav>${links.map(([h, t]) => `<a href="${h}" class="${active === h ? "on" : ""}">${t}</a>`).join("")}
    <a href="quote.html" class="cta">Check a quote</a></nav></div></header>`;
  $("#ftr").innerHTML = `<footer><div class="wrap">
    Open GPU Index is an independent, non-trading benchmark. We don't sell compute, run an exchange, or take positions against the index.
    Paper project, no money flows. Method, code and raw data are public: <a href="${OGI_CONFIG.repo}">GitHub</a>.
    Not investment advice.</div></footer>`;
}
