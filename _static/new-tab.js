// Program links (Colab, Binder, notebooks, Python sources, downloads, GitHub sources)
// and links to other websites open in a new browser tab, so the reader can run the
// code and keep reading the documentation in the original tab.
(function () {
  "use strict";
  var PROGRAM = /colab\.research\.google\.com|mybinder\.org|jupyterlite|\.ipynb(?:$|[?#])|\.py(?:$|[?#])|\/_downloads\/|github\.com\/[^\/]+\/[^\/]+\/(?:blob|tree|raw)\//i;
  function update() {
    var links = document.querySelectorAll("a[href]");
    for (var i = 0; i < links.length; i++) {
      var a = links[i];
      var href = a.getAttribute("href");
      if (!href || href.charAt(0) === "#" || a.hasAttribute("target")) continue;
      var url;
      try { url = new URL(href, window.location.href); } catch (e) { continue; }
      if (url.protocol !== "http:" && url.protocol !== "https:") continue;
      if (PROGRAM.test(href) || url.host !== window.location.host) {
        a.setAttribute("target", "_blank");
        var rel = (a.getAttribute("rel") || "").split(/\s+/).filter(Boolean);
        if (rel.indexOf("noopener") < 0) rel.push("noopener");
        a.setAttribute("rel", rel.join(" "));
      }
    }
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", update);
  } else {
    update();
  }
})();
