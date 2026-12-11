"""Capture dashboard screenshots as test evidence (run while the demo feed is streaming)."""
import sys, time
T0 = time.time()
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
errors = []

def shot(page, name, full=False):
    page.screenshot(path=str(OUT / f"{name}.png"), full_page=full)
    print("saved", name)

with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
    ctx = b.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(BASE); page.wait_for_timeout(800)
    shot(page, "01_login")
    page.fill("#u", "dr.khan"); page.fill("#p", "Demo-Passw0rd!"); page.click("button[type=submit]")
    page.wait_for_selector(".prow", timeout=10000); page.wait_for_timeout(2500)
    shot(page, "02_clinician_overview")
    # wait for the scripted critical on P-0003
    for _ in range(40):
        if page.locator(".alert.critical").count(): break
        page.wait_for_timeout(2000)
    page.click('.prow[data-pid="P-0003"]'); page.wait_for_timeout(3500)
    shot(page, "03_critical_alert_patient_detail")
    page.click("#tblBtn"); page.wait_for_timeout(1200); shot(page, "04_data_table_view"); page.click("#tblBtn")
    page.click("#thrBtn"); page.wait_for_timeout(800); shot(page, "05_threshold_editor"); page.click("#dlgClose")
    page.click("#modelBtn"); page.wait_for_timeout(800); shot(page, "06_model_card"); page.click("#dlgClose")
    # sensor fault / no-signal view
    page.wait_for_timeout(max(0, int((62 - (time.time() - T0)) * 1000)))   # let the scripted SpO2 dropout (P-0007) register
    page.click('.prow[data-pid="P-0007"]'); page.wait_for_timeout(3500); shot(page, "07_sensor_dropout_patient")
    page.click("#themeBtn"); page.wait_for_timeout(800); shot(page, "08_dark_mode")
    page.click("#themeBtn")
    page.click("#logoutBtn"); page.wait_for_timeout(500)
    # access control evidence: other clinician
    page.fill("#u", "dr.osei"); page.fill("#p", "Demo-Passw0rd!"); page.click("button[type=submit]")
    page.wait_for_selector(".prow"); page.wait_for_timeout(2500); shot(page, "09_second_clinician_sees_own_patients")
    page.click("#logoutBtn")
    page.fill("#u", "admin"); page.fill("#p", "Demo-Passw0rd!"); page.click("button[type=submit]")
    page.wait_for_selector(".tabs"); page.wait_for_timeout(800); shot(page, "10_admin_overview")
    page.click('[data-tab="au"]'); page.wait_for_timeout(1000); shot(page, "11_admin_audit_log")
    page.click("#logoutBtn")
    page.fill("#u", "patient.p-0001"); page.fill("#p", "Demo-Passw0rd!"); page.click("button[type=submit]")
    page.wait_for_selector("#pt-tiles .tile"); page.wait_for_timeout(1500); shot(page, "12_patient_portal")
    # mobile
    m = b.new_context(viewport={"width": 390, "height": 844}).new_page()
    m.goto(BASE); m.fill("#u", "dr.khan"); m.fill("#p", "Demo-Passw0rd!"); m.click("button[type=submit]")
    m.wait_for_selector(".prow"); m.wait_for_timeout(2500); shot(m, "13_mobile_view")
    b.close()
print("CONSOLE/PAGE ERRORS:", errors or "none")
