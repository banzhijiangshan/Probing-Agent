"""Real browser, HTTP over SSH-equivalent Unix transport."""
from pathlib import Path
import http.client,socket
from playwright.sync_api import sync_playwright
state=Path(__file__).resolve().parents[1]/"state"

def route(req):
    q=req.request
    c=http.client.HTTPConnection("127.0.0.1")
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(160)
        sock.connect(str(state/"api.sock"))
        c.sock=sock
        c.request(q.method,q.url.split("127.0.0.1")[1],q.post_data_buffer,{"Content-Type":"application/json"})
        r=c.getresponse()
        req.fulfill(status=r.status,body=r.read(),content_type=r.getheader("Content-Type"))

with sync_playwright() as pw:
    browser=pw.chromium.launch()
    p=browser.new_page(viewport=dict(width=1340,height=940))
    p.set_default_timeout(90000)
    errors=[]
    p.on("pageerror",lambda e:errors.append(str(e)))
    p.route("http://127.0.0.1/**",route)
    p.goto("http://127.0.0.1/")
    p.wait_for_function("document.querySelector('#health').textContent.includes('cpu')")
    p.select_option("#mode","rule")
    p.select_option("#profile","O04")
    p.click("#init")
    p.wait_for_selector("#actions button")
    p.locator("#actions button").filter(has_text="分项").click()
    p.wait_for_selector(".event")
    assert "timeout" in p.inner_text(".event")
    p.click("#resume")
    p.wait_for_selector(".verdict")
    assert "计算慢" in p.inner_text(".verdict")
    for kind in ("md","json"):
        with p.expect_download() as d:
            p.click("#"+kind)
        assert "compute" in Path(d.value.path()).read_text()
    p.screenshot(path=str(state/"workspace.png"),full_page=True)
    p.reload()
    p.wait_for_selector("#history option:nth-child(2)",state="attached")
    p.select_option("#history",index=1)
    p.wait_for_selector(".verdict")
    p.click("#compare")
    p.wait_for_selector("table")
    p.select_option('#bench','bench-1797217202335807046')
    p.wait_for_function("document.querySelector('#stats').innerText.includes('1120')")
    p.click("#invest")
    p.select_option("#mode","baseline")
    p.select_option("#source","live")
    p.click("#auto")
    p.wait_for_function("document.querySelector('#result').innerText.includes('CPU')")
    p.wait_for_selector(".verdict")
    assert "model" in p.inner_text("#result")
    p.set_viewport_size({"width":390,"height":844})
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not errors,errors
    print("PASS browser, timeout, manual, loop, export, history, benchmark, live Qwen, mobile")
    browser.close()
