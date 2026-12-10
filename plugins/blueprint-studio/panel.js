// Blueprint Studio panel. The Studio is a full self-contained page
// (blueprint_studio.html) served from this plugin's static dir; the panel hosts it
// in an iframe so the rich UI stays a single artifact. The page derives its own
// core-API and plugin-API bases from its URL (see blueprint_studio.html), so no
// context threading is needed here.
//
// Presented as mode:"page" (plugin.json) — the Studio owns the main content area
// (like the core Search / Investigate pages) rather than a side dock. A dock panel's
// floating titlebar (close / popout) is pushed off-screen when the window is too
// narrow for every open panel; a page has no such titlebar, fills the bounded main
// region, and scrolls normally. An in-page "Open in new tab" button (in the Studio
// header) covers the pop-out case.
//
// #viv-content flows naturally (overflow-y:auto), so a percentage iframe height
// collapses to 0. The page posts its content height (bp-studio-height); we grow the
// iframe to fit and let #viv-content do the scrolling.
//
// The loader calls this with a panel context:
//   ctx.el    the page body element to render into
//   ctx.base  this plugin's static asset base ("/plugins/blueprint-studio/", base-path aware)
window.BlueprintStudioPanel = function (ctx) {
  var src = (ctx && ctx.base ? ctx.base : "/plugins/blueprint-studio/") + "blueprint_studio.html";
  var frame = document.createElement("iframe");
  frame.src = src;
  frame.title = "Blueprint Studio";
  frame.style.cssText = "border:0;width:100%;min-width:0;max-width:100%;height:700px;min-height:600px;display:block;";
  ctx.el.style.cssText = "padding:0;min-width:0;display:block;";
  ctx.el.innerHTML = "";
  ctx.el.appendChild(frame);

  // Size the iframe to the page's reported content height (page mode).
  window.addEventListener("message", function (e) {
    if (e.source === frame.contentWindow && e.data && e.data.type === "bp-studio-height") {
      frame.style.height = Math.max(600, e.data.height | 0) + "px";
    }
  });
};
