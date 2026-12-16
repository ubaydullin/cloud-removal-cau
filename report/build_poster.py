"""Editable A1 portrait poster. python report/build_poster.py <metrics.json> <photos dir> <map.png> <restored.png> <flood.png> <cloud.png> <out.pptx>
Results are read from metrics.json."""
import json
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Mm, Pt

INK, BLUE, GREY, TEXT, LINE = '24364B', '2F76B5', '5F7083', '3A4A5C', 'C9DDF0'
rgb = RGBColor.from_string
metrics, photos, uzmap, restored, flood, cloud, out = sys.argv[1:8]
M = json.load(open(metrics))['uzbekistan']
EXT, CV = M['external'], M['cross_validation']
CAP = json.load(open(os.path.join(photos, 'captions.json')))
prs = Presentation()
prs.slide_width, prs.slide_height = Mm(594), Mm(841)
s = prs.slides.add_slide(prs.slide_layouts[6])


def box(x, y, w, h, fill='FFFFFF', line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    b = s.shapes.add_shape(shape, Mm(x), Mm(y), Mm(w), Mm(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        b.adjustments[0] = 5 / min(w, h)
    b.fill.solid()
    b.fill.fore_color.rgb = rgb(fill)
    b.shadow.inherit = False
    if line:
        b.line.color.rgb, b.line.width = rgb(line), Pt(1.5)
    else:
        b.line.fill.background()
    return b


def text(x, y, w, h, paras, size=26, color=TEXT, bold=False, align=None, gap=8):
    tf = s.shapes.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h)).text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate(paras if isinstance(paras, list) else [paras]):
        t, o = para if isinstance(para, tuple) else (para, {})
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        if align:
            p.alignment = align
        r = p.add_run()
        r.text, r.font.name = t, 'Calibri'
        r.font.size, r.font.bold = Pt(o.get('size', size)), o.get('bold', bold)
        r.font.color.rgb = rgb(o.get('color', color))


def section(x, y, w, h, title, fill='FFFFFF'):
    box(x, y, w, h, fill)
    text(x + 10, y + 7, w - 20, 16, title, 40, BLUE, True)


def photo_row(name, x, y, w, labels):
    files = ('1_cloudy_input', '2_radar_input', '3_last_clear_input', '4_old_model_v4', '5_our_model_v5', '6_truth')
    gap = 4
    size = (w - 5 * gap) / 6
    for i, (f, label) in enumerate(zip(files, labels)):
        s.shapes.add_picture(os.path.join(photos, f'{name}__{f}.png'), Mm(x + i * (size + gap)), Mm(y), Mm(size))
        text(x + i * (size + gap), y + size + 2, size, 10, label, 22, BLUE if i == 4 else INK, True, PP_ALIGN.CENTER)


bg = box(0, 0, 594, 841, line=None, shape=MSO_SHAPE.RECTANGLE)
bg.fill.gradient()
bg.fill.gradient_angle = 270
for stop, c in zip(bg.fill.gradient_stops, ('CFE3F6', 'F4F9FE')):
    stop.color.rgb = rgb(c)
for x, y, w in ((488, 14, 88), (440, 62, 46)):
    s.shapes.add_picture(cloud, Mm(x), Mm(y), Mm(w))

L, R, W, HALF = 20, 302, 554, 272
text(L, 18, 470, 70, [('AgroCloud: Seeing Fields Under Clouds', dict(size=80, bold=True, color=INK)),
                      ('Temporal cloud removal for crop monitoring in Uzbekistan', dict(size=46, color=BLUE))], gap=4)
text(L, 79, 540, 24, [('Ruslan Axmedov (230183)     Saidakbar Ubaydullin (230557)', dict(size=32, bold=True, color=INK)),
                      ('Central Asian University  ·  Computer Vision 4-COV-10-413  ·  Project P36 AgroCloud Temporal Lab  ·  Fall 2026', dict(size=25, color=GREY))], gap=4)

y = 112
section(L, y, HALF, 98, 'Research question')
text(L + 10, y + 27, HALF - 20, 64, [
    ('Does the last clear image of the same place improve cloud removal at unseen locations in Uzbekistan, compared with a '
     'single-date network and with simply reusing that image?', dict(size=28, color=INK, bold=True)),
    'Why: farmers follow crops by the vegetation index (NDVI), and clouds leave gaps in it.'], 26)
section(R, y, HALF, 98, 'Gap in prior work')
text(R + 10, y + 27, HALF - 20, 64, [
    'Single-date SAR-optical networks (DSen2-CR, 2020) see only radar under full cloud, so colour is guessed.',
    'Multi-date networks (UnCRtainTS, 2023) are trained on global benchmarks, not on Uzbek fields and their NDVI.',
    'The simplest rival is a copy of the last clear image. We make it our main baseline.'], 25, gap=6)

y = 217
section(L, y, W, 112, 'Method: start from the last clear image, predict only what changed', 'E6F0FA')
text(L, y + 28, W, 22, 'output  =  prior  +  gate × (cloudy − prior)  +  change', 58, INK, True, PP_ALIGN.CENTER)
for i, (h, b) in enumerate((('Input, 28 bands', 'Cloudy image (13), radar (2), last clear image (13).'),
                            ('prior', 'The last clear image, always older than the cloudy date.'),
                            ('gate', 'Can let today’s pixel in. It stayed near 0.05 in training.'),
                            ('change', 'What changed on the ground, from radar and the visible parts.'))):
    x = L + 10 + i * 135.5
    box(x, y + 57, 128, 47)
    text(x + 6, y + 61, 117, 42, [(h, dict(size=30, bold=True, color=BLUE)), (b, dict(size=24))], gap=3)

y = 336
section(L, y, HALF, 194, 'Fair test: split by location')
s.shapes.add_picture(uzmap, Mm(L + 32), Mm(y + 22), height=Mm(124))
text(L + 10, y + 150, HALF - 20, 42, [
    'Uzbekistan: 8 places, 41 scenes, 198 patches (256 × 256 px, 10 m).',
    'Namangan and Termez are in no training set. Training also uses four neighbouring countries (99 scenes, 473 patches).'], 25, gap=5)

section(R, y, HALF, 194, 'Results: Namangan and Termez')
cols = ((0, 118), (118, 46), (166, 40), (208, 46))
for (cx, cw), h in zip(cols, ('Method', 'PSNR, dB ↑', 'SSIM ↑', 'NDVI error ↓')):
    text(R + 10 + cx, y + 28, cw, 10, h, 23, GREY, True)
rows = (('Cloudy input', 'cloudy_input'), ('UnCRtainTS, public weights', 'uncrtaints'), ('Our single-date model v4', 'v4'),
        ('Copy of last clear image', 'last_clear_copy'), ('Our temporal model v5', 'temporal'))
for i, (label, key) in enumerate(rows):
    ry, a, ours = y + 41 + i * 16.5, EXT[key]['all'], key == 'temporal'
    if ours:
        box(R + 5, ry - 2.5, HALF - 10, 15.5, 'E6F0FA')
    for (cx, cw), v in zip(cols, (label, f"{a['psnr']:.2f}", f"{a['ssim']:.3f}", f"{a['ndvi_mae']:.3f}")):
        text(R + 10 + cx, ry, cw, 11, v, 28, BLUE if ours else INK, ours)
e5, e4, ec, c5, cc, cs = (EXT['temporal']['all'], EXT['v4']['all'], EXT['last_clear_copy']['all'], CV['temporal']['all'],
                          CV['last_clear_copy']['all'], CV['single_long']['all'])
text(R + 10, y + 127, HALF - 20, 58, [
    (f"{e5['psnr'] - e4['psnr']:+.1f} dB over our single-date model. Level with the copy in PSNR, lower NDVI error.", dict(bold=True, color=INK, size=28)),
    f"Cross-validation, 6 other places ({c5['n_patches']} patches): v5 {c5['psnr']:.1f} dB and NDVI error {c5['ndvi_mae']:.3f}; "
    f"copy {cc['psnr']:.1f} dB and {cc['ndvi_mae']:.3f}, level. Single-date network, 4× longer training: {cs['psnr']:.1f} dB and {cs['ndvi_mae']:.3f}.",
    (f"n = {e5['n_patches']} patches, 2 places, spring and autumn 2025. ↑ higher is better, ↓ lower is better.", dict(size=20, color=GREY))], 24, gap=4)

LABELS = ('Cloudy input', 'Radar', 'Last clear image', 'Single-date v4', 'Temporal v5 (ours)', 'Truth')
y = 537
section(L, y, W, 126, 'Example: v4 blurs under cloud, v5 keeps the field borders')
photo_row('example_typical', L + 10, y + 26, W - 20, LABELS)
c = CAP['example_typical']
text(L + 380, y + 11, W - 390, 9, f"Namangan, {c['dates']['cloudy']}, {c['cloud']:.0%} cloud", 22, GREY, align=PP_ALIGN.RIGHT)

y = 670
section(L, y, 262, 112, 'Failure case and limits')
photo_row('failure_case', L + 10, y + 26, 242, ('Cloudy', 'Radar', 'Last clear', 'v4', 'v5 (ours)', 'Truth'))
c = CAP['failure_case']
text(L + 10, y + 76, 242, 34, [
    f"Reservoir near Termez, {c['cloud']:.0%} cloud: v5 {c['psnr_v5']:.1f} dB, copy {c['psnr_copy']:.1f} dB. "
    'Removing radar did not change the score. The gate did not learn: v5 is the last clear image plus change. Only two test places.'], 22)
section(290, y, 284, 112, 'AgroCloud: plants and flooding', 'E6F0FA')
for x, pic, label in ((300, restored, 'Restored image'), (355, flood, 'New water in red')):
    s.shapes.add_picture(pic, Mm(x), Mm(y + 26), width=Mm(51))
    text(x, y + 78, 51, 9, label, 20, INK, True, PP_ALIGN.CENTER)
text(412, y + 26, 154, 60, [
    ('Sardoba dam flood, 9 May 2020, 100% cloud', dict(bold=True, color=INK)),
    'Plants: NDVI fell from 0.25 on 24 April to −0.36 on 4 May, when the field was under water.',
    'Water found by radar: 98–99% is confirmed by a clear image. Radar finds 35–77% of all water seen there (5 patches).'], 21, gap=4)
text(300, y + 90, 266, 20, f"Conclusion: v5 is level with the copy in PSNR and lowers the NDVI error from {ec['ndvi_mae']:.3f} to {e5['ndvi_mae']:.3f} "
     'on two test places. Next: all of Central Asia.', 23, BLUE, True)

text(L, 790, W, 45, [
    ('Code: github.com/ubaydullin/cloud-removal-cau     Live demo: web application on Sentinel data from Google Earth Engine', dict(bold=True, color=INK, size=25)),
    'Contains modified Copernicus Sentinel data 2024–2025. Base platform developed jointly with V. Ernazarov and Sh. Kurbanov.',
    'Backbone: Attention U-Net (Oktay et al., 2018). Baseline: UnCRtainTS (Ebel et al., 2023). DSen2-CR: Meraner et al., 2020. Border: Natural Earth.'], 21, GREY, gap=4)
p = prs.core_properties
p.title, p.author = 'AgroCloud: Seeing Fields Under Clouds', 'Ruslan Axmedov, Saidakbar Ubaydullin'
prs.save(out)
