"""Capture screenshots of key sources with the relevant text highlighted, for the meeting deck.

Web pages: Playwright driving the installed Chrome (headless). PDF: PyMuPDF highlight annotation.
Output: figures/sources/*.png. Accessed dates go on the slides.
Usage: .venv/Scripts/python.exe reports/capture_sources.py
"""
import urllib.request
from pathlib import Path

import pymupdf
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "sources"
OUT.mkdir(parents=True, exist_ok=True)

HIGHLIGHT_JS = """
([needles, rowMode]) => {
  const css = 'background:#ffd54a;color:#000;outline:3px solid #e0a800;border-radius:2px';
  let first = null;
  if (rowMode) {   // highlight whole table rows that contain every needle
    for (const tr of document.querySelectorAll('tr')) {
      const t = tr.innerText;
      if (needles.every(n => t.includes(n))) {
        tr.querySelectorAll('td,th').forEach(td => td.setAttribute('style', css));
        first = first || tr;
      }
    }
  } else {         // wrap each text match in a <mark>
    for (const n of needles) {
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      const hits = [];
      while (walker.nextNode()) {
        const node = walker.currentNode;
        if (node.nodeValue.includes(n) && node.parentElement.offsetParent !== null) hits.push(node);
      }
      for (const node of hits) {
        const i = node.nodeValue.indexOf(n);
        const range = document.createRange();
        range.setStart(node, i); range.setEnd(node, i + n.length);
        const m = document.createElement('mark'); m.setAttribute('style', css);
        range.surroundContents(m);
        first = first || m;
      }
    }
  }
  if (first) first.scrollIntoView({block: 'center'});
  return !!first;
}
"""

PAGES = [
    ("autoware_launch_2d_detection.png",
     "https://github.com/autowarefoundation/autoware_launch/blob/main/autoware_universe_launch/"
     "autoware_perception_launch/launch/object_recognition/detection/detector/camera_lidar_detector.launch.xml#L95",
     None, False),
    ("autoware_docs_enable_2d_detection.png",
     "https://autowarefoundation.github.io/autoware-documentation/main/tutorials/integrating-autoware/"
     "tuning-parameters-and-performance/tuning-parameters/perception-tuning/",
     ["The camera-lidar fusion needs 2D detections (ROIs) from the cameras.", "By default, Autoware expects that YOLOX runs on another computer, and it reads the ROIs from", "rois_timestamp_offsets"], False),
    ("st_modelzoo_yolov8n_256.png",
     "https://github.com/STMicroelectronics/stm32ai-modelzoo/blob/main/object_detection/yolov8n/README.md",
     ["256x256x3", "STM32N6570-DK", "23.83"], True),
    ("st_forum_slower_than_reported.png",
     "https://community.st.com/edge-ai-134/model-inference-on-stm32n6570-dk-much-slower-than-reported-3-6-s-vs-20-ms-158586",
     ["3.6 s vs 20 ms"], False),
]


def capture_pages():
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        ctx = br.new_context(viewport={"width": 1400, "height": 820}, device_scale_factor=1.5, locale="en-US")
        for name, url, needles, row_mode in PAGES:
            page = ctx.new_page()
            try:
                page.goto(url, wait_until="networkidle", timeout=60000)
            except Exception as e:  # networkidle can time out on busy pages; the DOM is usually there
                print("  goto warning:", name, type(e).__name__)
            page.wait_for_timeout(2500)
            ok = True
            if needles:
                ok = page.evaluate(HIGHLIGHT_JS, [needles, row_mode])
                page.wait_for_timeout(600)
            page.screenshot(path=str(OUT / name))
            print(name, "highlighted" if ok else "NOT FOUND")
            page.close()
        br.close()


def capture_orin_pdf():
    url = ("https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/5380/"
           "Jetson_AGX_Orin_Series_Data_Sheet_DS-10662-001_v1.5.pdf")
    pdf = OUT / "_orin_datasheet.pdf"
    if not pdf.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        pdf.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    doc = pymupdf.open(pdf)
    for needle in ("1.85 GPix/s", "1.85 Gpix/s", "1.85 GP", "1.85"):
        for pno, page in enumerate(doc):
            hits = page.search_for(needle)
            if hits:
                for r in hits:
                    page.add_highlight_annot(r)
                y0 = max(0, hits[0].y0 - 160)
                clip = pymupdf.Rect(0, y0, page.rect.width, min(page.rect.height, hits[0].y1 + 160))
                page.get_pixmap(dpi=170, clip=clip).save(OUT / "orin_datasheet_isp.png")
                print("orin_datasheet_isp.png page", pno + 1, "needle", needle)
                return
    print("orin: needle NOT FOUND")


if __name__ == "__main__":
    capture_pages()
    capture_orin_pdf()
