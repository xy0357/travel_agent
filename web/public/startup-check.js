(function () {
  if (!Object.hasOwn) {
    Object.defineProperty(Object, 'hasOwn', {
      configurable: true,
      writable: true,
      value: function (object, property) {
        return Object.prototype.hasOwnProperty.call(object, property);
      }
    });
  }
  if (!Array.prototype.flatMap) {
    Object.defineProperty(Array.prototype, 'flatMap', {
      configurable: true,
      writable: true,
      value: function (callback, thisArg) {
        'use strict';
        if (this == null || typeof callback !== 'function') throw new TypeError('Invalid flatMap arguments');
        var source = Object(this);
        var length = Math.min(Math.max(Math.floor(Number(source.length) || 0), 0), 9007199254740991);
        var output = [];
        for (var index = 0; index < length; index++) {
          if (!(index in source)) continue;
          var mapped = callback.call(thisArg, source[index], index, source);
          if (Array.isArray(mapped)) {
            for (var child = 0; child < mapped.length; child++) {
              if (child in mapped) output.push(mapped[child]);
            }
          } else {
            output.push(mapped);
          }
        }
        return output;
      }
    });
  }
  function show(message) {
    var root = document.getElementById('root');
    if (!root) return;
    var section = document.getElementById('startup-message');
    if (!section && root.children.length) return;
    if (!section) {
      section = document.createElement('section');
      section.id = 'startup-message';
      section.setAttribute('role', 'alert');
      section.style.cssText = 'max-width:560px;margin:15vh auto;padding:24px;font:16px/1.8 sans-serif;color:#273b55';
      root.appendChild(section);
    }
    section.textContent = message;
  }
  window.addEventListener('error', function (event) {
    if (event && event.target && event.target !== window) {
      var tag = event.target.tagName ? String(event.target.tagName).toUpperCase() : '';
      if (tag !== 'SCRIPT') return;
    }
    var detail = (event && event.message) || '页面脚本未能加载';
    window.setTimeout(function () { show('旅程暂时未能打开。请刷新，或使用更新版浏览器。错误：' + String(detail).slice(0, 240)); }, 0);
  }, true);
  window.addEventListener('unhandledrejection', function (event) {
    window.setTimeout(function () { show('旅程启动失败。请刷新，或使用更新版浏览器。错误：' + String(event.reason && event.reason.message || event.reason).slice(0, 240)); }, 0);
  });
  window.setTimeout(function () {
    if (document.getElementById('startup-detail')) show('页面加载较慢。请检查网络连接，刷新页面，或使用更新版浏览器。');
  }, 15000);
})();
