# docs/ をローカルで配信し、playwright で「おまかせ」を何回か押して結果とスクショを取る。
# usage: python browser_test.py docs shot.png [回数]
import sys, threading, http.server, functools
from playwright.sync_api import sync_playwright
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
root, shot = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
H.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8766), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1000, "height": 1300})
    pg.on("console", lambda m: print("console:", m.text))
    pg.on("pageerror", lambda e: print("pageerror:", e))
    pg.goto("http://127.0.0.1:8766/index.html")
    pg.wait_for_function("document.getElementById('status').textContent.startsWith('準備')", timeout=300000)
    for i in range(n):
        pg.click("#rand") if i % 2 == 0 else pg.locator("#examples button").first.click()
        pg.wait_for_function("!document.getElementById('go').disabled", timeout=60000)
        print(pg.text_content("#say"), "->", pg.text_content("#result"), "|", pg.text_content("#timing"))
    pg.screenshot(path=shot, full_page=True)
    b.close()
srv.shutdown()
