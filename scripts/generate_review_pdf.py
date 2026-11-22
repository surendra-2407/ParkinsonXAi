import os
import re
import subprocess
import markdown

review_md_path = r'E:\ParkinsonXAI-main\ParkinsonXAI-main\REVIEW.md'
html_path = r'E:\ParkinsonXAI-main\ParkinsonXAI-main\review_temp.html'
pdf_path = r'E:\ParkinsonXAI-main\ParkinsonXAI-main\ParkinsonXAI_Project_Review_Master_Guide.pdf'

with open(review_md_path, 'r', encoding='utf-8') as f:
    text = f.read()

# Replace block math
def clean_block_math(match):
    eq = match.group(1).strip()
    eq = eq.replace(r'\sum', 'Σ').replace(r'\hat{y}', 'ŷ').replace(r'\bar{y}', 'ȳ')
    eq = eq.replace(r'\min', 'min').replace(r'\text{clip}', 'clip').replace(r'\text', '')
    eq = eq.replace(r'\cdot', ' · ').replace(r'\Big[', '[').replace(r'\Big]', ']')
    eq = eq.replace(r'\tilde{J}', 'J̃').replace(r'\tilde{S}', 'S̃').replace(r'\tilde{H}', 'H̃').replace(r'\tilde{V}', 'Ṽ').replace(r'\tilde{R}', 'R̃')
    eq = eq.replace(r'\subseteq', ' ⊆ ').replace(r'\setminus', ' \\ ').replace(r'\phi_i', 'φ_i')
    eq = eq.replace('{', '').replace('}', '').replace(r'\frac', '')
    return f'<div class="math-block"><code>{eq}</code></div>'

text = re.sub(r'\$\$(.*?)\$\$', clean_block_math, text, flags=re.DOTALL)

# Replace inline math
replacements = [
    (r'\$R\^2 = 0\.999\$', '<em>R</em><sup>2</sup> = 0.999'),
    (r'\$R\^2 = 0\.997\$', '<em>R</em><sup>2</sup> = 0.997'),
    (r'\$R\^2 = 1\.000\$', '<em>R</em><sup>2</sup> = 1.000'),
    (r'\$R\^2 = -1\.81\$', '<em>R</em><sup>2</sup> = -1.81'),
    (r'\$R\^2 = -2\.05\$', '<em>R</em><sup>2</sup> = -2.05'),
    (r'\$R\^2 = -2\.33\$', '<em>R</em><sup>2</sup> = -2.33'),
    (r'\$R\^2 = -2\.51\$', '<em>R</em><sup>2</sup> = -2.51'),
    (r'\$R\^2 = -4\.56\$', '<em>R</em><sup>2</sup> = -4.56'),
    (r'\$R\^2 = -5\.80\$', '<em>R</em><sup>2</sup> = -5.80'),
    (r'\$R\^2 < 0\$', '<em>R</em><sup>2</sup> &lt; 0'),
    (r'\$R\^2\\approx 1\.0\$', '<em>R</em><sup>2</sup> ≈ 1.0'),
    (r'\$R\^2\$', '<em>R</em><sup>2</sup>'),
    (r'\$F_0\$', '<em>F</em><sub>0</sub>'),
    (r'\$F_1, F_2, F_3\$', '<em>F</em><sub>1</sub>, <em>F</em><sub>2</sub>, <em>F</em><sub>3</sub>'),
    (r'\$F_1 - F_4\$', '<em>F</em><sub>1</sub> - <em>F</em><sub>4</sub>'),
    (r'\$F_1\$', '<em>F</em><sub>1</sub>'),
    (r'\$F_2\$', '<em>F</em><sub>2</sub>'),
    (r'\$\\phi_i\$', '<em>&phi;<sub>i</sub></em>'),
    (r'\$\\phi = \+0\.21\$', '<em>&phi;</em> = +0.21'),
    (r'\$\\text\{mean \} \|\\phi\| = 10\.35\$', 'mean |&phi;| = 10.35'),
    (r'\$\\text\{mean \} \|\\phi\| = 1\.14\$', 'mean |&phi;| = 1.14'),
    (r'\$\\text\{mean \} \|\\phi\| = 1\.958\$', 'mean |&phi;| = 1.958'),
    (r'\$\\text\{mean \} \|\\phi\| = 1\.206\$', 'mean |&phi;| = 1.206'),
    (r'\$\\text\{mean \} \|\\phi\| = 0\.963\$', 'mean |&phi;| = 0.963'),
    (r'\$\\text\{mean \} \|\\phi\| = 0\.812\$', 'mean |&phi;| = 0.812'),
    (r'\$\\text\{mean \} \|\\phi\| = 0\.703\$', 'mean |&phi;| = 0.703'),
    (r'\$\\text\{mean \} \|\\phi\| = 0\.196\$', 'mean |&phi;| = 0.196'),
    (r'\$\\text\{dB\}\$', 'dB'),
    (r'\$\\text\{Jitter\}\$', 'Jitter'),
    (r'\$\\text\{Shimmer\}\$', 'Shimmer'),
    (r'\$\\text\{HNR\}\$', 'HNR'),
    (r'\$\\text\{VoicedFraction\}\$', 'VoicedFraction'),
    (r'\$\\text\{RMS\}\$', 'RMS'),
    (r'\$\\tilde\{J\}\$', '<em>J̃</em>'),
    (r'\$\\tilde\{S\}\$', '<em>S̃</em>'),
    (r'\$\\tilde\{H\}\$', '<em>H̃</em>'),
    (r'\$\\tilde\{V\}\$', '<em>Ṽ</em>'),
    (r'\$\\tilde\{R\}\$', '<em>R̃</em>'),
    (r'\$I\(X_j; Y\)\$', '<em>I</em>(<em>X<sub>j</sub></em>; <em>Y</em>)'),
    (r'\$k \\in \\\{20, 50, 100, 219\\\}\$', '<em>k</em> ∈ {20, 50, 100, 219}'),
    (r'\$k=50\$', '<em>k</em> = 50'),
    (r'\$k=20\$', '<em>k</em> = 20'),
    (r'\$k=100\$', '<em>k</em> = 100'),
    (r'\$k=219\$', '<em>k</em> = 219'),
    (r'\$10\^\{-6\}\$', '10<sup>-6</sup>'),
    (r'\$O\(T L D\^2\)\$', '<em>O</em>(<em>T·L·D</em><sup>2</sup>)'),
    (r'\$IQR = Q_3 - Q_1\$', 'IQR = <em>Q</em><sub>3</sub> - <em>Q</em><sub>1</sub>'),
    (r'\$x\' = \\frac\{x - \\text\{median\}\}\{IQR\}\$', '<em>x</em>\' = (<em>x</em> - median) / IQR'),
    (r'\$y_i\$', '<em>y<sub>i</sub></em>'),
    (r'\$\\hat\{y\}_i\$', '<em>ŷ<sub>i</sub></em>'),
    (r'\$\\bar\{y\}\$', '<em>ȳ</em>'),
    (r'\$100\%\$', '100%'),
    (r'\$0–100\$', '0–100'),
    (r'\$0 - 100\$', '0–100'),
    (r'\$0\.0\$', '0.0'),
    (r'\$1\.0\$', '1.0'),
    (r'\$> 1\.04\\%\$', '&gt; 1.04%'),
    (r'\$> 1\.2\\%\$', '&gt; 1.2%'),
    (r'\$> 3\.81\\%\$', '&gt; 3.81%'),
    (r'\$> 5\\%\$', '&gt; 5%'),
    (r'\$> 20\\text\{ dB\}\$', '&gt; 20 dB'),
    (r'\$< 15\\text\{ dB\}\$', '&lt; 15 dB'),
    (r'\$< 12\\text\{ dB\}\$', '&lt; 12 dB'),
    (r'\$< 20\\text\{ dB\}\$', '&lt; 20 dB'),
    (r'\$< 30\$', '&lt; 30'),
    (r'\$\\ge 60\$', '≥ 60'),
    (r'\$< 0\.05\$', '&lt; 0.05'),
    (r'\$N\$', '<em>N</em>'),
    (r'\$f\$', '<em>f</em>'),
    (r'\$S\$', '<em>S</em>'),
]

for pat, repl in replacements:
    text = re.sub(pat, repl, text)

# Convert remaining simple $...$
text = re.sub(r'\$([^$\n]+)\$', r'<em>\1</em>', text)

body_html = markdown.markdown(text, extensions=['tables', 'fenced_code', 'toc'])

css = '''
@page {
    size: A4;
    margin: 18mm 15mm 18mm 15mm;
}
body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    color: #1e293b;
    background: #ffffff;
    line-height: 1.55;
    font-size: 9pt;
}
h1, h2, h3, h4, h5, h6 {
    color: #0f172a;
    font-weight: 700;
    page-break-after: avoid;
}
h1 {
    font-size: 18pt;
    border-bottom: 2.5px solid #1d4ed8;
    padding-bottom: 6px;
    margin-top: 0;
    color: #1e40af;
}
h2 {
    font-size: 13pt;
    border-bottom: 1.5px solid #cbd5e1;
    padding-bottom: 4px;
    margin-top: 16pt;
    color: #0f172a;
    page-break-after: avoid;
}
h3 {
    font-size: 10.5pt;
    margin-top: 11pt;
    color: #1e3a8a;
    page-break-after: avoid;
}
h4 {
    font-size: 9.5pt;
    color: #334155;
    page-break-after: avoid;
}
p {
    margin: 5pt 0;
    text-align: justify;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 9pt 0;
    font-size: 8pt;
    page-break-inside: avoid;
}
th, td {
    border: 1px solid #cbd5e1;
    padding: 5pt 6.5pt;
    text-align: left;
}
th {
    background-color: #0f172a;
    color: #ffffff;
    font-weight: 600;
}
tr:nth-child(even) {
    background-color: #f8fafc;
}
blockquote {
    border-left: 4px solid #2563eb;
    background-color: #eff6ff;
    padding: 7pt 11pt;
    margin: 7pt 0;
    color: #1e3a8a;
    font-size: 8.5pt;
    border-radius: 0 4px 4px 0;
    page-break-inside: avoid;
}
code {
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 8pt;
    background-color: #f1f5f9;
    padding: 1pt 3pt;
    border-radius: 3px;
    color: #0f172a;
}
pre {
    background-color: #0f172a;
    color: #e2e8f0;
    padding: 7pt 9pt;
    border-radius: 4px;
    overflow-x: auto;
    font-size: 7.2pt;
    line-height: 1.35;
    page-break-inside: avoid;
}
pre code {
    background-color: transparent;
    color: inherit;
    padding: 0;
}
hr {
    border: 0;
    border-top: 1px solid #cbd5e1;
    margin: 12pt 0;
}
ul, ol {
    margin: 4pt 0 5pt 15pt;
    padding: 0;
}
li {
    margin-bottom: 2.5pt;
}
.math-block {
    background-color: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 3.5px solid #0284c7;
    padding: 5pt 8pt;
    margin: 6pt 0;
    font-family: 'Consolas', monospace;
    font-size: 8pt;
    page-break-inside: avoid;
}
strong {
    color: #0f172a;
}
a {
    color: #2563eb;
    text-decoration: none;
}
'''

full_html = f'''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>ParkinsonXAI — Project Review, Viva & Thesis Defense Master Guide</title>
<style>
{css}
</style>
</head>
<body>
{body_html}
</body>
</html>
'''

with open(html_path, 'w', encoding='utf-8') as f:
    f.write(full_html)

print('HTML written, size:', len(full_html))

cmd = [
    r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
    '--headless',
    '--disable-gpu',
    '--no-pdf-header-footer',
    f'--print-to-pdf={pdf_path}',
    f'file:///{html_path.replace(os.sep, "/")}'
]

res = subprocess.run(cmd, capture_output=True, text=True)
print('PDF generation returncode:', res.returncode)

if os.path.exists(html_path):
    os.remove(html_path)
