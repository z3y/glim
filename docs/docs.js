// Tiny markdown renderer for docs pages. No dependencies.
// Markdown goes inside <script type="text/markdown"> ... </script> in each page.
// Supported: headings, paragraphs, lists (nested), code fences, inline code,
// **bold**, *italic*, ~~strike~~, links, images, blockquotes, tables, ---, raw HTML lines.
// Load with <script src="docs.js" defer>, so the page is fully parsed when it runs.

// Top bar: site name and links on the right.
const SITE = "Glim";
const LINKS = [
  ["VPM Listing", "https://z3y.github.io/vpm-package-listing/"],
  ["Releases", "https://github.com/z3y/glim/releases"],
  ["Discord", "https://discord.gg/bw46tKgRFT"],
  ["Patreon", "https://patreon.com/z3y"],
  ["GitHub", "https://github.com/z3y/glim"],
];

// Sidebar pages: [file, title]. Add a line here when you add a page. "-" draws a separator line.
const PAGES = [
  ["index.html", "Home"],
  ["installing.html", "Installing"],
  ["baking.html", "Baking"],
  ["features.html", "Features"],
  "-",
  ["main-settings.html", "Main Settings"],
  ["lightmap-groups.html", "Lightmap Groups"],
  ["preview.html", "Preview"],
  ["debug-view.html", "Debug View"],
  ["technical-details.html", "Technical Details"],
  ["faq.html", "FAQ"],
  "-",
  ["renderer-settings.html", "Renderer Settings"],
  ["additional-renderer-settings.html", "Additional Renderer Settings"],
  "-",
  ["light-settings.html", "Light Settings"],
  ["additional-light-settings.html", "Additional Light Settings"],
];

const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const slug = s => s.toLowerCase().replace(/<[^>]+>/g, "").replace(/[^\w\- ]+/g, "").trim().replace(/\s+/g, "-");
const indentOf = l => l.match(/^\s*/)[0].length;
const cells = l => l.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());

const LIST = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
const HR = /^\s*([-*_])(\s*\1){2,}\s*$/;
const TABLE_SEP = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const isBlockStart = l => /^(```|#{1,6}\s|>|\s*<\w)/.test(l) || LIST.test(l) || HR.test(l);

function inline(s) {
  const codes = [];
  s = s.replace(/`([^`]+)`/g, (_, c) => "\0" + (codes.push(esc(c)) - 1) + "\0");
  s = s.replace(/<(\/?[a-zA-Z][^>]*)>/g, "\x01$1\x02"); // keep inline html tags
  return esc(s).replace(/\x01/g, "<").replace(/\x02/g, ">")
    .replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, '<img src="$2" alt="$1">')
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2">$1</a>')
    .replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g, '$1<a href="$2">$2</a>')
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^\w*])\*(?!\s)(.+?)\*(?!\w)/g, "$1<em>$2</em>")
    .replace(/(^|[^\w])_(?!\s)(.+?)_(?!\w)/g, "$1<em>$2</em>")
    .replace(/~~(.+?)~~/g, "<del>$1</del>")
    .replace(/\0(\d+)\0/g, (_, i) => "<code>" + codes[i] + "</code>");
}

function dedent(lines) {
  const ind = Math.min(...lines.filter(l => l.trim()).map(indentOf));
  return isFinite(ind) ? lines.map(l => l.slice(ind)) : lines;
}

function blocks(lines) {
  let out = "", i = 0, m;
  while (i < lines.length) {
    const line = lines[i];

    if (!line.trim()) {
      i++;
    } else if ((m = line.match(/^```\s*(\S*)/))) {
      const code = [];
      for (i++; i < lines.length && !/^```/.test(lines[i]); i++) code.push(lines[i]);
      i++;
      const cls = m[1] ? ` class="language-${m[1]}"` : "";
      out += `<div class="code"><pre><code${cls}>${esc(code.join("\n"))}</code></pre><button class="copy">Copy</button></div>\n`;
    } else if ((m = line.match(/^(#{1,6})\s+(.*?)\s*#*$/))) {
      const n = m[1].length, html = inline(m[2]);
      out += `<h${n} id="${slug(html)}">${html}</h${n}>\n`;
      i++;
    } else if (HR.test(line)) {
      out += "<hr>\n";
      i++;
    } else if (line.startsWith(">")) {
      const q = [];
      while (i < lines.length && lines[i].startsWith(">")) q.push(lines[i++].replace(/^>\s?/, ""));
      out += `<blockquote>${blocks(q)}</blockquote>\n`;
    } else if (line.includes("|") && TABLE_SEP.test(lines[i + 1] || "")) {
      const align = cells(lines[i + 1]).map(c =>
        /^:-+:$/.test(c) ? "center" : /-:$/.test(c) ? "right" : /^:/.test(c) ? "left" : "");
      const row = (l, tag) => "<tr>" + cells(l).map((c, k) =>
        `<${tag}${align[k] ? ` style="text-align:${align[k]}"` : ""}>${inline(c)}</${tag}>`).join("") + "</tr>";
      out += "<table><thead>" + row(line, "th") + "</thead><tbody>";
      for (i += 2; i < lines.length && lines[i].includes("|") && lines[i].trim(); i++) out += row(lines[i], "td");
      out += "</tbody></table>\n";
    } else if ((m = line.match(LIST))) {
      const indent = m[1].length, num = parseInt(m[2]), items = [];
      while (i < lines.length) {
        const l = lines[i], lm = l.match(LIST);
        if (lm && lm[1].length === indent) items.push([lm[3]]);                                // new item
        else if (!l.trim() && indentOf(lines[i + 1] || "") > indent && (lines[i + 1] || "").trim()) items.at(-1).push(""); // blank inside item
        else if (l.trim() && (indentOf(l) > indent || !isBlockStart(l))) items.at(-1).push(l.slice(Math.min(indent + 2, indentOf(l)))); // continuation
        else break;
        i++;
      }
      const tag = isNaN(num) ? "ul" : "ol";
      out += `<${tag}${num > 1 ? ` start="${num}"` : ""}>` + items.map(it => {
        const body = blocks(dedent(it));
        // tight item (no blank lines): drop the wrapping <p>
        return "<li>" + (it.includes("") ? body : body.replace(/^<p>([\s\S]*?)<\/p>\n?/, "$1")) + "</li>";
      }).join("") + `</${tag}>\n`;
    } else if (/^\s*<\w/.test(line)) {
      while (i < lines.length && lines[i].trim()) out += lines[i++] + "\n";
    } else {
      const p = [];
      while (i < lines.length && lines[i].trim() && !(p.length && isBlockStart(lines[i]))) p.push(lines[i++].trim());
      out += `<p>${inline(p.join("\n")).replace(/ {2,}\n|\\\n/g, "<br>\n")}</p>\n`;
    }
  }
  return out;
}

function render() {
  const here = location.pathname.split("/").pop() || "index.html";
  const main = document.createElement("main");
  document.querySelectorAll('script[type="text/markdown"]').forEach(s => {
    main.insertAdjacentHTML("beforeend", blocks(dedent(s.textContent.replace(/\t/g, "    ").split(/\r?\n/))));
    s.remove();
  });

  // de-duplicate heading ids, then add "#" links
  const seen = {};
  main.querySelectorAll("h1, h2, h3, h4").forEach(h => {
    const n = seen[h.id] = (seen[h.id] || 0) + 1;
    if (n > 1) h.id += "-" + (n - 1);
  });
  const toc = [...main.querySelectorAll("h2, h3")].map(h =>
    `<li class="${h.localName}"><a href="#${h.id}">${h.textContent}</a></li>`).join("");
  main.querySelectorAll("h1, h2, h3, h4").forEach(h => h.insertAdjacentHTML("beforeend", ` <a class="anchor" href="#${h.id}">#</a>`));

  const nav = document.createElement("nav");
  nav.innerHTML = '<ul class="pages">' + PAGES.map(p => p === "-" ? '<li class="sep"></li>' :
    `<li><a href="${p[0]}"${p[0] === here ? ' class="active"' : ""}>${p[1]}</a></li>`).join("") + "</ul>"
    + (toc ? `<ul class="toc">${toc}</ul>` : "");

  const GITHUB_ICON = '<svg viewBox="0 0 16 16" width="20" height="20" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>';
  const header = document.createElement("header");
  header.innerHTML = `<a class="brand" href="index.html">${SITE}</a><div class="links">` + LINKS.map(([t, u]) =>
    t === "GitHub" ? `<a class="icon" href="${u}" title="GitHub">${GITHUB_ICON}</a>` : `<a href="${u}">${t}</a>`).join("") + "</div>";

  // never show an image above its 1:1 pixel size, even on high-DPI screens
  main.querySelectorAll("img").forEach(img => {
    const cap = () => img.style.width = Math.min(img.naturalWidth / devicePixelRatio, img.naturalWidth) + "px";
    img.complete ? cap() : img.addEventListener("load", cap);
    if (img.alt) img.insertAdjacentHTML("beforebegin", `<span class="img-caption">${esc(img.alt)}</span>`);
  });

  main.addEventListener("click", e => {
    const img = e.target.closest("img");
    if (!img) return;
    const box = document.createElement("div");
    box.className = "lightbox";
    const big = new Image();
    big.src = img.src;
    big.alt = img.alt;
    // 1:1 in device pixels, so high-DPI screens don't upscale it
    big.onload = () => big.style.width = big.naturalWidth / devicePixelRatio + "px";
    const fig = document.createElement("figure");
    if (img.alt) {
      const cap = document.createElement("figcaption");
      cap.textContent = img.alt;
      fig.append(cap);
    }
    fig.append(big);
    box.append(fig);
    const close = () => { box.remove(); document.removeEventListener("keydown", onKey); };
    const onKey = k => k.key === "Escape" && close();
    box.addEventListener("click", close);
    document.addEventListener("keydown", onKey);
    document.body.append(box);
  });

  main.addEventListener("click", async e => {
    const btn = e.target.closest(".copy");
    if (!btn) return;
    await navigator.clipboard.writeText(btn.previousElementSibling.textContent);
    btn.textContent = "Copied!";
    btn.classList.add("done");
    setTimeout(() => { btn.textContent = "Copy"; btn.classList.remove("done"); }, 1500);
  });

  document.body.prepend(header, nav, main);
  if (location.hash) document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
}

render();
