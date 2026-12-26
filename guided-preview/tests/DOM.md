# Offline browser check

This optional test exercises the **PHerc. 139 guided demo** from this checkout. It needs a recent Node.js installation and an existing Chromium-family executable with headless local-file, virtual-time and DOM-dump support. It uses Node's standard library. The check was exercised with Node 26 and Microsoft Edge 159 on Windows.

From the kit root, give the generated page, the full path to the browser executable and a **new private output directory**. Its parent must already exist. Use a location outside the kit and the demo.

```sh
node tests/check_dom.js "../../demo/review/view/index.html" "/path/to/browser" "../../dom-run"
```

Replace the input path to match your `guided_demo.py` output. Use a trusted local page. The test checks the page against this checkout's viewer template and JavaScript, then injects a test script into a separate copy. The browser starts headlessly with a fresh local profile. Background networking, extensions and sync are disabled and name resolution is blocked where the browser supports these flags. This is a local test and does not require a web server, account, remote debugging, browser automation packages or download clicks.

A successful run prints `PASS` and writes `verified-dom.json`. The report includes the input digest, review ID, observed controls, coordinates, CT readings, warnings and simulated choice states. The original page is checked for byte equality after the run. Keep the entire output private. It includes the instrumented page with embedded crop data and a browser profile. An unsuccessful run can leave partial output. Use a fresh destination for each attempt.

The test dispatches 22 programmatic clicks and records 23 states. It checks the three mark jumps, linked slice positions, source coordinates, CT samples, nearest seam, navigation through nine cut islands in both directions, the 6,376-voxel bypass warning, clipped scope, and local accept, undo, reject and undo states. It never requests the decision download. These are software checks. They establish neither human acceptance nor anatomical correctness, and they do not test physical mouse gestures or browser download permissions.
