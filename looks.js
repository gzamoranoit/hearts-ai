/* =====================================================================
   Trick-Taking Arena: choosing a theme
   Both pages share this. A theme is a scene class plus its stylesheet;
   the game underneath never notices the change. To add one, give it a line
   in THEMES.
   ===================================================================== */
(() => {
  "use strict";

  const THEMES = {
    classic: { name: "Royal Deck", scene: ClassicScene, bar: "#1d0d08" },
    hands: { name: "Hands on the Table", scene: HandsScene, bar: "#15111d" },
  };
  const KEY = "trick_arena_theme_v1";
  const read = () => { try { const v = localStorage.getItem(KEY); return v === "lamp" ? "hands" : v; } catch { return null; } };     // "lamp": what the second theme used to be
  const keep = (name) => { try { localStorage.setItem(KEY, name); } catch { /* private window: it lasts for this visit */ } };

  const asked = new URLSearchParams(location.search).get("look");
  if (THEMES[asked]) keep(asked);
  let now = THEMES[asked] ? asked : THEMES[read()] ? read() : "hands";      // for whoever has not chosen
  let owned = [];

  // Put up the scenery. Whatever the last theme added to the page comes down first.
  function build(parts, name = now) {
    for (const el of owned) el.remove();
    now = name;
    document.body.classList.remove(...Object.keys(THEMES));
    parts.main.classList.remove("no-north", "my-turn");
    parts.main.style.backgroundColor = "";
    for (const el of [...parts.seats, parts.hud, parts.trickArea, parts.plaque]) if (el) el.removeAttribute("style");
    const before = new Set([...parts.main.children, ...document.body.children]);
    const scene = new THEMES[name].scene(parts);
    owned = [...parts.main.children, ...document.body.children].filter((el) => !before.has(el));
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", THEMES[name].bar);
    return scene;
  }

  // One button in the header: each press brings the next theme, spreading out from the button.
  function offer(change) {
    const names = Object.keys(THEMES), next = () => names[(names.indexOf(now) + 1) % names.length];
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = "theme-btn";
    btn.className = "ctrl-btn";
    btn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.500" y="5.500" width="10" height="14.500" rx="1.800" transform="rotate(-9 8.500 12.700)" fill="none" stroke="currentColor" stroke-width="1.800"/><rect x="11" y="4.500" width="10" height="14.500" rx="1.800" transform="rotate(9 16 11.700)" fill="currentColor"/></svg>Theme';
    const label = () => { btn.title = `Switch to ${THEMES[next()].name}`; btn.setAttribute("aria-label", `Theme: ${THEMES[now].name}. ${btn.title}`); };
    label();
    document.getElementById("speed-toggle").after(btn);

    btn.addEventListener("click", () => {
      const to = next(), r = btn.getBoundingClientRect();
      const swap = () => {
        keep(to);
        const url = new URL(location.href);
        url.searchParams.delete("look");
        history.replaceState(history.state, "", url);
        change(to);
        label();
      };
      if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) return swap();
      const x = r.left + r.width / 2, y = r.top + r.height / 2, far = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
      const root = document.documentElement;
      root.classList.add("theme-swap");
      const vt = document.startViewTransition(swap);
      vt.ready.then(() => root.animate({ clipPath: [`circle(0 at ${x}px ${y}px)`, `circle(${far}px at ${x}px ${y}px)`] },
        { duration: 520, easing: "cubic-bezier(0.3, 0, 0.15, 1)", pseudoElement: "::view-transition-new(root)" })).catch(() => {});
      vt.finished.finally(() => root.classList.remove("theme-swap"));
    });
  }

  // Suits named in a line of text get their own class, so a theme can give each its colour. Takes HTML, or plain text.
  const SUITS = "♣♦♠♥";
  const tint = (html) => String(html).replace(/(?:10|[2-9JQKA])?([♣♦♠♥])\uFE0F?/g, (m, s) => `<span class="su s${SUITS.indexOf(s)}">${m}</span>`);
  const tintText = (text) => text && `<span${window.Lang && Lang.now !== "en" ? ' translate="no"' : ""}>${tint(String(window.Lang ? Lang.t(text) : text).replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`))}</span>`;      // one box, so a flex row keeps its spacing

  window.Looks = { tint, tintText, build, offer, current: () => THEMES[now].scene };
})();
