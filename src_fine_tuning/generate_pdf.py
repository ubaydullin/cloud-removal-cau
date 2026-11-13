import os
import re
import base64
import subprocess
from markdown_it import MarkdownIt

proj_dir = os.path.dirname(os.path.abspath(__file__))
md_path = os.path.join(proj_dir, 'MIDTERM_PROJECT_PROPOSAL_FULL.md')
html_path = os.path.join(proj_dir, 'proposal_rendered.html')
pdf_path = os.path.join(proj_dir, 'MIDTERM_PROJECT_PROPOSAL_FULL.pdf')
downloads_dir = os.path.expanduser('~/Downloads')
downloads_pdf_path = os.path.join(downloads_dir, 'MIDTERM_PROJECT_PROPOSAL_FULL.pdf')
downloads_pdf_latest = os.path.join(downloads_dir, 'MIDTERM_PROJECT_PROPOSAL_FULL_LATEST.pdf')
figures_dir = os.path.join(proj_dir, 'figures')

with open(md_path, 'r', encoding='utf-8') as f:
    text = f.read()

# Load figures as Base64
b64_figures = {}
fig_names = [
    'figure_5_1_software_methodology.png',
    'figure_5_1_system_architecture.png',
    'figure_5_2_data_preprocessing.png',
    'figure_5_3_attention_unet_architecture.png',
    'figure_5_4_inference_pipeline.png'
]
for fig in fig_names:
    fig_path = os.path.join(figures_dir, fig)
    if os.path.exists(fig_path):
        with open(fig_path, 'rb') as img_f:
            b64_figures[fig] = base64.b64encode(img_f.read()).decode('utf-8')

# Custom replacement for figures to ensure crisp rendering
def replace_fig(match):
    fig_name = match.group(1)
    if fig_name in b64_figures:
        return f'<div class="fig-box"><img src="data:image/png;base64,{b64_figures[fig_name]}" alt="{fig_name}" /></div>'
    return match.group(0)

text = re.sub(r'!\[.*?\]\(figures/(figure_5_[0-9]_[a-z_]+\.png)\)', replace_fig, text)

# Convert the ASCII MVP pipeline box into a sleek responsive HTML pipeline
mvp_pipeline_html = '''
<div class="mvp-pipeline">
  <div class="step-box">
    <div class="step-num">1. DATA INGESTION</div>
    <div class="step-title">Sentinel-1 (VV/VH)<br>Sentinel-2 (13 Bands)</div>
  </div>
  <div class="step-arrow">&#10132;</div>
  <div class="step-box">
    <div class="step-num">2. PREPROCESSING</div>
    <div class="step-title">Co-registration<br>Radiometric Scaling</div>
  </div>
  <div class="step-arrow">&#10132;</div>
  <div class="step-box">
    <div class="step-num">3. CORE AI MODEL</div>
    <div class="step-title">Attention U-Net<br>Resize-Conv Decoder</div>
  </div>
  <div class="step-arrow">&#10132;</div>
  <div class="step-box">
    <div class="step-num">4. EVALUATION</div>
    <div class="step-title">Live PSNR / SSIM<br>Reflectance Check</div>
  </div>
  <div class="step-arrow">&#10132;</div>
  <div class="step-box primary">
    <div class="step-num">5. REACT DASHBOARD</div>
    <div class="step-title">Interactive Wipe Slider<br>Live Metric Visualizer</div>
  </div>
</div>
'''

text = re.sub(r'```[\s\S]*?MVP CONCEPTUAL SYSTEM PIPELINE[\s\S]*?```', mvp_pipeline_html, text)

# Split out the Title Page, Executive Summary, Table of Contents, and Body
# to enforce exact page breaks as required by Part 4 of the guidelines

# Extract metadata
title_match = re.search(r'^#\s+(.+?)(?=\n\n|\n\*)', text, flags=re.MULTILINE)
project_title = title_match.group(1).strip() if title_match else "AUTOMATED MULTI-SPECTRAL SATELLITE IMAGE CLOUD REMOVAL"

# Build dedicated Cover Page HTML matching Page 4 of the Template exactly
cover_page_html = f'''
<div class="cover-page">
    <div class="cau-header">
        <div class="cau-logo-text">CAU <span class="cau-divider">|</span> <span class="cau-full">CENTRAL ASIAN UNIVERSITY</span></div>
        <div class="cau-school-bar">School of Engineering — BSc in Computer Science</div>
    </div>
    
    <div class="cover-title-container">
        <h1 class="cover-title">{project_title}</h1>
        <div class="cover-subtitle">A Midterm Research and Software Project Proposal</div>
    </div>

    <div class="cover-metadata-block">
        <div class="meta-row"><span class="meta-label">Course Code:</span> 4-SRC-10-804</div>
        <div class="meta-row"><span class="meta-label">Title:</span> Scientific Research and Communication</div>
        <div class="meta-row" style="margin-top: 14px;"><span class="meta-label">Team Name:</span> CloudVision Research Lab</div>
        
        <div class="meta-table-title">Team Members:</div>
        <table class="cover-team-table">
            <thead>
                <tr>
                    <th style="width: 20%;">ID</th>
                    <th style="width: 40%;">Full Name</th>
                    <th style="width: 40%;">Role</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>230646</strong></td>
                    <td><strong>Voris Ernazarov</strong></td>
                    <td>Team Lead &amp; Lead ML Systems Engineer</td>
                </tr>
                <tr>
                    <td><strong>230183</strong></td>
                    <td><strong>Ruslan Axmedov</strong></td>
                    <td>Backend &amp; ML Infrastructure Engineer</td>
                </tr>
                <tr>
                    <td><strong>230557</strong></td>
                    <td><strong>Saidakbar Ubaydulin</strong></td>
                    <td>Data Engineering &amp; Remote Sensing Specialist</td>
                </tr>
                <tr>
                    <td><strong>230426</strong></td>
                    <td><strong>Shoxjaxon Kurbanov</strong></td>
                    <td>Frontend &amp; Geospatial UX Researcher</td>
                </tr>
            </tbody>
        </table>

        <div class="meta-row" style="margin-top: 16px;"><span class="meta-label">Degree Program:</span> BS in Computer Science</div>
        <div class="meta-row"><span class="meta-label">Supervisor:</span> Dr. Eugene Castro</div>
        <div class="meta-row"><span class="meta-label">Date:</span> October 2026</div>
    </div>
</div>
'''

# Remove the old cover page text from markdown
text_no_cover = re.sub(r'^#\s+AUTOMATED[\s\S]*?(?=# Table of Contents|# TABLE OF CONTENTS)', '', text)

# Format references cleanly
def clean_refs(match):
    refs_text = match.group(0)
    lines = refs_text.split('\n')
    cleaned_lines = []
    curr = ''
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if re.match(r'^\[\d+\]', line):
            if curr:
                cleaned_lines.append(f'<p class="ref-item">{curr}</p>')
            curr = line
        elif curr:
            curr += ' ' + line
        else:
            cleaned_lines.append(line)
    if curr:
        cleaned_lines.append(f'<p class="ref-item">{curr}</p>')
    return '\n\n' + '\n'.join(cleaned_lines) + '\n\n'

text_no_cover = re.sub(r'# REFERENCES.*?(?=---\s*\n\s*### MANDATORY|\Z)', clean_refs, text_no_cover, flags=re.DOTALL)
text_no_cover = re.sub(r'---\s*\n\s*### MANDATORY INSTRUCTOR VERIFICATION STATEMENT', '### MANDATORY INSTRUCTOR VERIFICATION STATEMENT', text_no_cover)

# Render markdown body
md = MarkdownIt().disable('linkify').enable('table')
body_html = md.render(text_no_cover)

# Add page-break wrapper divs for Table of Contents and Executive Summary
# so they stand on their own dedicated pages just like the template
body_html = re.sub(r'<h1>Table of Contents</h1>', '<div class="page-break"></div><div class="toc-container"><h1>Table of Contents</h1>', body_html, count=1)
body_html = re.sub(r'<h1>EXECUTIVE SUMMARY</h1>', '</div><div class="page-break"></div><div class="exec-container"><h1>EXECUTIVE SUMMARY</h1>', body_html, count=1)
body_html = re.sub(r'<h1>INTRODUCTION AND BACKGROUND</h1>', '</div><div class="page-break"></div><div class="main-body"><h1>INTRODUCTION AND BACKGROUND</h1>', body_html, count=1)
body_html += '</div>'

css = '''
@page {
    size: A4;
    margin: 20mm 18mm 20mm 18mm;
    @bottom-right {
        content: counter(page);
        font-size: 8.5pt;
        color: #64748b;
    }
    @top-right {
        content: 'Central Asian University | SRC Proposal Template';
        font-size: 8pt;
        color: #94a3b8;
    }
}
@page :first {
    margin: 0;
    @bottom-right { content: ''; }
    @top-right { content: ''; }
}
body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    color: #1e293b;
    line-height: 1.55;
    font-size: 10pt;
    margin: 0;
    padding: 0;
}
.page-break {
    page-break-before: always;
}

/* COVER PAGE (Template Page 4 exact match) */
.cover-page {
    padding: 24mm 22mm;
    box-sizing: border-box;
    height: 100vh;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
}
.cau-header {
    border-bottom: 2px solid #002b49;
    padding-bottom: 12px;
    margin-bottom: 38px;
}
.cau-logo-text {
    font-size: 18pt;
    font-weight: 800;
    color: #002b49;
    letter-spacing: 0.5px;
}
.cau-divider {
    color: #0284c7;
    margin: 0 8px;
}
.cau-full {
    font-size: 14pt;
    font-weight: 600;
    color: #334155;
    letter-spacing: 1px;
}
.cau-school-bar {
    background-color: #002b49;
    color: #ffffff;
    padding: 5px 12px;
    font-size: 9pt;
    font-weight: 600;
    margin-top: 8px;
    display: inline-block;
    border-radius: 3px;
    letter-spacing: 0.5px;
}
.cover-title-container {
    text-align: center;
    margin-top: 36px;
    margin-bottom: 40px;
}
.cover-title {
    font-size: 16pt;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.35;
    text-transform: uppercase;
    margin-bottom: 12px;
}
.cover-subtitle {
    font-size: 12pt;
    font-weight: 600;
    color: #475569;
}
.cover-metadata-block {
    margin-top: 24px;
    font-size: 10pt;
    color: #1e293b;
}
.meta-row {
    margin-bottom: 6px;
    font-size: 10pt;
}
.meta-label {
    font-weight: 700;
    color: #0f172a;
    display: inline-block;
    width: 140px;
}
.meta-table-title {
    font-weight: 700;
    color: #0f172a;
    margin-top: 14px;
    margin-bottom: 6px;
}
.cover-team-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 4px;
    margin-bottom: 14px;
    font-size: 9.5pt;
}
.cover-team-table th, .cover-team-table td {
    border: 1px solid #cbd5e1;
    padding: 7px 10px;
    text-align: left;
}
.cover-team-table th {
    background-color: #f1f5f9;
    font-weight: 700;
    color: #0f172a;
}

/* HEADINGS & BODY */
h1 {
    font-size: 14pt;
    font-weight: 800;
    color: #0f172a;
    border-bottom: 2px solid #002b49;
    padding-bottom: 4px;
    margin-top: 20pt;
    margin-bottom: 10pt;
    text-transform: uppercase;
    page-break-after: avoid;
}
h2 {
    font-size: 12pt;
    font-weight: 700;
    color: #0369a1;
    margin-top: 14pt;
    margin-bottom: 6pt;
    page-break-after: avoid;
}
h3 {
    font-size: 10.5pt;
    font-weight: 700;
    color: #0f172a;
    margin-top: 12pt;
    margin-bottom: 4pt;
    page-break-after: avoid;
}
h4 {
    font-size: 9.5pt;
    font-weight: 600;
    color: #334155;
    margin-top: 8pt;
    margin-bottom: 3pt;
    page-break-after: avoid;
}
p {
    margin-bottom: 6pt;
    text-align: justify;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 10pt 0;
    font-size: 8.5pt;
    page-break-inside: avoid;
}
th, td {
    border: 1px solid #cbd5e1;
    padding: 5px 8px;
    vertical-align: top;
}
th {
    background-color: #f1f5f9;
    color: #0f172a;
    font-weight: 600;
}
tr:nth-child(even) {
    background-color: #f8fafc;
}
.fig-box {
    margin: 10pt auto 4pt auto;
    text-align: center;
    page-break-inside: avoid;
}
.fig-box img {
    max-width: 96%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
p > em {
    display: block;
    text-align: center;
    font-size: 8.5pt;
    color: #475569;
    margin-top: 3pt;
    margin-bottom: 10pt;
    page-break-after: avoid;
}
blockquote {
    border-left: 4px solid #002b49;
    background-color: #f0f9ff;
    padding: 8pt 12pt;
    margin: 12pt 0;
    border-radius: 0 6px 6px 0;
    color: #0369a1;
    font-size: 9pt;
    page-break-inside: avoid;
}
hr {
    border: 0;
    height: 1px;
    background: #e2e8f0;
    margin: 14pt 0;
}
code {
    font-family: 'SFMono-Regular', Menlo, Monaco, Consolas, monospace;
    font-size: 8.5pt;
    background-color: #f1f5f9;
    padding: 1px 3px;
    border-radius: 3px;
    color: #0f172a;
}
.mvp-pipeline {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background-color: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 12px 14px;
    margin: 12pt 0 4pt 0;
    page-break-inside: avoid;
}
.step-box {
    background: white;
    border: 1px solid #94a3b8;
    border-radius: 6px;
    padding: 8px 10px;
    text-align: center;
    flex: 1;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}
.step-box.primary {
    border-color: #0284c7;
    background-color: #f0f9ff;
}
.step-num {
    font-size: 7.5pt;
    font-weight: 700;
    color: #0284c7;
    text-transform: uppercase;
    margin-bottom: 3px;
}
.step-title {
    font-size: 8pt;
    color: #1e293b;
    line-height: 1.25;
}
.step-arrow {
    color: #64748b;
    font-size: 11pt;
    padding: 0 4px;
}
.ref-item {
    padding-left: 26px;
    text-indent: -26px;
    margin-bottom: 5pt;
    font-size: 8.5pt;
    line-height: 1.45;
    text-align: left;
}
ul, ol {
    margin-top: 3pt;
    margin-bottom: 6pt;
    padding-left: 18px;
}
li {
    margin-bottom: 2pt;
    text-align: justify;
}
'''

full_html = f'''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Scientific Research and Software Project Proposal - CAU</title>
<style>{css}</style>
<script>
window.MathJax = {{
  tex: {{
    inlineMath: [['$', '$']],
    displayMath: [['$$', '$$']]
  }},
  options: {{
    skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'table']
  }}
}};
</script>
<script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
{cover_page_html}
{body_html}
</body>
</html>'''

with open(html_path, 'w', encoding='utf-8') as f:
    f.write(full_html)

print('Template-compliant HTML generated. Now compiling PDF...')

chrome_path = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
cmd = [
    chrome_path,
    "--headless",
    "--disable-gpu",
    "--virtual-time-budget=9000",
    f"--print-to-pdf={pdf_path}",
    "--no-pdf-header-footer",
    html_path
]

subprocess.run(cmd, check=True)
print(f'Done! Successfully generated {pdf_path}')

# Also copy to Downloads folder for instant access
import shutil
shutil.copy(pdf_path, downloads_pdf_path)
shutil.copy(pdf_path, downloads_pdf_latest)
print(f'Also updated {downloads_pdf_path} and {downloads_pdf_latest}')
