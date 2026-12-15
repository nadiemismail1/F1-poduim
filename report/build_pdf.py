"""Builds report/MS3_Report.pdf from report/MS3_Report.md (pandoc -> HTML -> Chromium PDF via node + Playwright).
{{INTENT_TABLE}} is replaced by report/intent_table.md (generated live by make_intent_table.py)."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
md = open(os.path.join(HERE, 'MS3_Report.md'), encoding='utf-8').read()
md = md.replace('{{INTENT_TABLE}}', open(os.path.join(HERE, 'intent_table.md'), encoding='utf-8').read())
left = [p for p in ('{{', '}}') if p in md]
if left:
    print('WARNING: unfilled placeholders remain', file=sys.stderr)
tmp_md = os.path.join(HERE, '_build.md')
open(tmp_md, 'w', encoding='utf-8').write(md)
css = os.path.join(HERE, 'report.css')
html = os.path.join(HERE, '_build.html')
subprocess.run(['pandoc', tmp_md, '-s', '-o', html, '--css', 'report.css', '--toc', '--toc-depth=1',
                '--metadata', 'lang=en', '--embed-resources', '--resource-path', HERE], check=True, cwd=HERE)
subprocess.run(['node', os.path.join(HERE, 'html2pdf.js'), html, os.path.join(HERE, 'MS3_Report.pdf')], check=True)
os.remove(tmp_md); os.remove(html)
print('saved', os.path.join(HERE, 'MS3_Report.pdf'))
