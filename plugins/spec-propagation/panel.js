// Spec Propagation Map panel. The map is a self-contained page
// (spec_propagation.html) served from this plugin's static dir; the panel hosts it
// in an iframe so the whole UI stays one artifact. The page fetches its own
// propagation.json (a sibling static file) relative to its URL, so no context
// threading is needed here.
//
// The loader calls this with a panel context:
//   ctx.el    the panel body element to render into
//   ctx.base  this plugin's static asset base ("/plugins/spec-propagation/", base-path aware)
window.SpecPropagationPanel = function (ctx) {
  var src = (ctx && ctx.base ? ctx.base : "/plugins/spec-propagation/") + "spec_propagation.html";
  var frame = document.createElement("iframe");
  frame.src = src;
  frame.title = "Spec Propagation Map";
  frame.style.cssText = "border:0;width:100%;height:100%;min-height:600px;display:block;";
  ctx.el.style.cssText = "padding:0;height:100%;display:flex;";
  ctx.el.innerHTML = "";
  ctx.el.appendChild(frame);
};
