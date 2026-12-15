// node html2pdf.js in.html out.pdf  (uses the pre-installed Playwright Chromium)
const { chromium } = require('playwright');
(async () => {
  const [inp, out] = process.argv.slice(2);
  const b = await chromium.launch();
  const pg = await b.newPage();
  await pg.goto('file://' + require('path').resolve(inp));
  await pg.pdf({ path: out, format: 'A4', printBackground: true,
    margin: { top: '16mm', bottom: '16mm', left: '14mm', right: '14mm' },
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="font-size:8px;width:100%;text-align:center;color:#777">Milestone 3 - Graph-RAG F1 assistant - page <span class="pageNumber"></span> / <span class="totalPages"></span></div>' });
  await b.close();
})();
