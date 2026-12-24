"""Optional browser smoke test with a fresh, synthetic loopback server."""

from threading import Event, Thread
from time import sleep

from playwright.sync_api import expect, sync_playwright

from autonomous_inference_lab.demo import demo
from autonomous_inference_lab.lab import make_server


def check_slow_selection(server, page):
    newest, middle, oldest = [f'auto-2000010{i}-000000' for i in (3, 2, 1)]
    release = Event()
    calls = []

    def load(run):
        calls.append(run)
        if len(calls) == 2:
            release.wait(10)
        history = {key: demo()['panels'] for key in (newest, middle, oldest)}
        data = dict(demo(), demo=False, runs=list(history), selected=run or newest, history=history)
        if run == oldest:
            sleep(2.2)
            panels = data['panels']
            panels[-1].update(decode=67.1, follow=None)
            panels[0].update(name='001-diagnostic-32768', status='profiled')
            panels[1].update(status='invalid')
            panels.insert(
                2, dict(panels[-1], name='003-quality-32768', status='checked', checks={})
            )
        if run == middle:
            data.update(model='Other model', window=131072)
            data['panels'][-1]['target'] = 65536
        return data

    server.load_data = load
    with page.expect_request('**/data'):
        page.reload()
    try:
        page.locator('#pin').click()
        expect(page.locator('#runs .items button')).to_have_count(9)
        top = page.evaluate(
            "['rail','panel'].map(id=>document.getElementById(id).getBoundingClientRect().top)"
        )
        page.locator(f'[data-run="{middle}"] button').first.click()
        page.locator(f'[data-run="{oldest}"] button').last.click()
        # Hold the first poll across a second polling deadline.
        page.wait_for_timeout(2200)
        assert calls == [None, None]
        assert (
            page.evaluate(
                "['rail','panel'].map(id=>document.getElementById(id).getBoundingClientRect().top)"
            )
            == top
        )
        expect(page.locator('#warn')).to_be_empty()
    finally:
        release.set()
    pair = page.locator('#pair')
    expect(pair).to_contain_text(oldest)
    expect(page.locator(f'[data-run="{oldest}"] h3')).to_have_attribute('aria-current', 'true')
    expect(page.locator('#runs .items button')).to_have_count(10)
    expect(pair).to_contain_text(newest)
    expect(pair).to_contain_text('+10.0%')
    expect(pair.locator('i')).to_have_count(3)
    assert calls == [None, None, oldest]
    for i, reason in enumerate(('diagnostic', 'invalid', 'quality')):
        page.locator(f'[data-run="{oldest}"] button').nth(i).click()
        expect(page.locator('#compareNote')).to_contain_text('B: ' + reason)
        expect(pair.locator('i')).to_have_count(0)
    page.locator(f'[data-run="{middle}"] button').last.click()
    expect(page.locator('#compareNote')).to_contain_text(
        'Model differs · Window differs · Input length differs'
    )
    expect(pair.locator('i')).to_have_count(0)
    page.locator('#latest').click()
    expect(page.locator('#status')).to_contain_text('Following newest run')
    expect(page.locator(f'[data-run="{newest}"] h3')).to_have_attribute('aria-current', 'true')
    page.locator(f'[data-run="{middle}"] button').nth(1).click()
    expect(page.locator(f'[data-run="{middle}"] button').nth(1)).to_have_attribute(
        'aria-pressed', 'true'
    )
    expect(page.locator('#panel')).to_contain_text('Candidate')


with make_server(0, demo_only=True) as server, sync_playwright() as playwright:
    browser = playwright.chromium.launch()
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        page = browser.new_page(viewport={'width': 1280, 'height': 850})
        errors = []
        page.on('pageerror', lambda error: errors.append(error))
        page.goto(f'http://127.0.0.1:{server.server_port}/')
        expect(page).to_have_title('Autonomous Inference Lab')
        expect(page.locator('h1')).to_have_text('Autonomous Inference Lab')
        expect(page.locator('#demo')).to_be_visible()
        expect(page.locator('#rail #runs')).to_be_visible()
        rows = page.locator('#rail .items button')
        expect(rows).to_have_count(3)
        expect(rows.last).to_contain_text('00:02:00')
        expect(rows.last).to_be_in_viewport()
        assert rows.last.bounding_box()['height'] <= 44
        expect(page.locator('#bands')).to_contain_text('Decode')
        expect(page.locator('#gpu')).to_have_text('58%')
        page.locator('#mode').select_option(label='PCIe & VRAM')
        expect(page.locator('#gpu')).to_have_text('350 MiB/s')
        page.locator('#mode').select_option(label='Compute')
        page.locator('#theme').click()
        expect(page.locator('#theme')).to_have_attribute('aria-pressed', 'true')
        page.locator('#pin').click()
        page.locator('#prev').click()
        expect(page.locator('#pair')).to_contain_text('-9.8%')
        expect(page.locator('#pair').get_by_text('Threads', exact=True)).to_be_visible()
        unchanged = page.locator('#pair').get_by_text('K cache', exact=True)
        expect(unchanged).to_be_hidden()
        page.locator('#identical').check()
        expect(unchanged).to_be_visible()
        page.set_viewport_size({'width': 360, 'height': 800})
        expect(rows.first).to_be_hidden()
        page.locator('#theme').click()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.locator('#list summary').click()
        expect(page.locator('.items button[aria-pressed=true]')).to_be_in_viewport()
        page.keyboard.press('Escape')
        expect(rows.first).to_be_hidden()
        page.locator('#clear').click()
        expect(page.locator('#pair')).to_be_hidden()
        expect(page.locator('#config')).to_contain_text('6 threads')
        expect(page.locator('#tiles')).to_contain_text('55.0')
        page.locator('#play').click()
        expect(page.locator('#phase')).to_have_text('Load')
        expect(page.locator('#phase')).to_have_text('Prefill')
        page.set_viewport_size({'width': 1920, 'height': 1000})
        expect(rows.first).to_be_visible()
        assert page.locator('#rail').bounding_box()['x'] < 60
        assert page.locator('#timeline').bounding_box()['width'] > 1200
        check_slow_selection(server, page)
        if errors:
            raise RuntimeError(errors)
    finally:
        browser.close()
        server.shutdown()
        thread.join()
