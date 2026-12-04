// Parse-only syntax check for the browser JS, since Node is not installed here.
// JavaScriptCore ships with macOS. new Function() parses without running, so no
// DOM is needed; this catches typos, not logic. Use tools/uicheck.py for the rest.
//
//   jsc tools/jscheck.js -- app/static/app.js
var path = arguments[0];
try {
  new Function(readFile(path));
  print("SYNTAX OK: " + path);
} catch (e) {
  print("SYNTAX ERROR in " + path + ": " + e);
  throw e;
}
