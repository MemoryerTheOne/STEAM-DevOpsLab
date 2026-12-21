import os
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel=os.getenv('BROWSER_CHANNEL'))
    page = browser.new_page()
    page.goto(os.getenv('STUDIO_URL', 'http://localhost:8080'))
    expect(page.locator('tbody tr')).to_have_count(7, timeout=60000)
    page.locator('select').nth(1).select_option(label='2')
    with page.expect_response('**/api/run', timeout=60000) as response:
        page.get_by_role('button', name='Run correction').click()
    assert response.value.ok and response.value.json()['ckpt_loaded']
    expect(page.locator('.insight-box')).to_contain_text('target Item')
    browser.close()
