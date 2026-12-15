"""Editable A1 portrait poster. python report/build_poster.py <metrics.json> <photos dir> <map.png> <ui.png> <cloud.png> <out.pptx>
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
metrics, photos, uzmap, ui, cloud, out = sys.argv[1:7]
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
text(L, 18, 470, 70, [('Seeing the Ground Under Clouds', dict(size=88, bold=True, color=INK)),
                      ('Temporal cloud removal for Sentinel-2 over Uzbekistan', dict(size=46, color=BLUE))], gap=4)
text(L, 79, 540, 24, [('Ruslan Axmedov (230183)     Saidakbar Ubaydullin (230557)', dict(size=32, bold=True, color=INK)),
                      ('Central Asian University  ·  Computer Vision 4-COV-10-413  ·  Project P36 AgroCloud Temporal Lab  ·  Fall 2026', dict(size=25, color=GREY))], gap=4)

y = 112
section(L, y, HALF, 92, 'Research question')
text(L + 10, y + 27, HALF - 20, 64, [
    ('Does the last clear image of the same place improve cloud removal at unseen locations in Uzbekistan, compared with a '
     'single-date network and with simply reusing that image?', dict(size=30, color=INK, bold=True)),
    'Clouds hide fields exactly when farmers need the vegetation index (NDVI).'], 26)
section(R, y, HALF, 92, 'Gap in prior work')
text(R + 10, y + 27, HALF - 20, 64, [
    'Single-date SAR-optical networks (DSen2-CR, 2020) see only radar under full cloud, so colour is guessed.',
    'Multi-date networks (UnCRtainTS, 2023) are rarely compared with the simplest rival: a copy of the last clear image.',
    'We make that copy our main baseline.'], 26)

y = 212
section(L, y, W, 112, 'Method: start from the last clear image, predict only what changed', 'E6F0FA')
text(L, y + 28, W, 22, 'output  =  prior  +  gate × (cloudy − prior)  +  change', 58, INK, True, PP_ALIGN.CENTER)
for i, (h, b) in enumerate((('Input, 28 bands', 'Cloudy Sentinel-2 (13), Sentinel-1 radar (2), last clear Sentinel-2 (13).'),
                            ('prior', 'The last clear image, always older than the cloudy date.'),
                            ('gate', '0 to 1 per pixel. Takes today’s pixel where the sky is clear.'),
                            ('change', 'What changed on the ground, from radar and the visible parts.'))):
    x = L + 10 + i * 135.5
    box(x, y + 57, 128, 47)
    text(x + 6, y + 61, 117, 42, [(h, dict(size=30, bold=True, color=BLUE)), (b, dict(size=24))], gap=3)

y = 332
section(L, y, HALF, 186, 'Fair test: split by location')
s.shapes.add_picture(uzmap, Mm(L + 8), Mm(y + 25), width=Mm(HALF - 16))
text(L + 10, y + 143, HALF - 20, 42, [
    'Uzbekistan: 8 places, 41 scenes, 198 patches (256 × 256 px, 10 m).',
    'Namangan and Termez are in no training set. Training also uses four neighbouring countries (99 scenes, 473 patches).'], 25, gap=5)

section(R, y, HALF, 186, 'Results: Namangan and Termez')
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
e5, e4, ec, c5, cc = EXT['temporal']['all'], EXT['v4']['all'], EXT['last_clear_copy']['all'], CV['temporal']['all'], CV['last_clear_copy']['all']
text(R + 10, y + 127, HALF - 20, 58, [
    (f"{e5['psnr'] - e4['psnr']:+.1f} dB over our single-date model. Level with the copy in PSNR, lower NDVI error.", dict(bold=True, color=INK, size=28)),
    f"Cross-validation, 6 other places ({c5['n_patches']} patches): v5 {c5['psnr']:.1f} dB and NDVI error {c5['ndvi_mae']:.3f}; "
    f"copy {cc['psnr']:.1f} dB and {cc['ndvi_mae']:.3f}. Here they are level.",
    (f"n = {e5['n_patches']} patches, 2 places, spring and autumn 2025. ↑ higher is better, ↓ lower is better.", dict(size=22, color=GREY))], 25, gap=5)

LABELS = ('Cloudy input', 'Radar', 'Last clear image', 'Single-date v4', 'Temporal v5 (ours)', 'Truth')
y = 526
section(L, y, W, 130, 'Example: v4 blurs under cloud, v5 keeps the field borders')
photo_row('example_typical', L + 10, y + 26, W - 20, LABELS)
c = CAP['example_typical']
text(L + 250, y + 119.5, W - 260, 9, f"Namangan, {c['dates']['cloudy']}, {c['cloud']:.0%} cloud. Never used in training.", 22, GREY, align=PP_ALIGN.RIGHT)

y = 664
section(L, y, 340, 112, 'Failure case and limits')
photo_row('failure_case', L + 10, y + 26, 320, ('Cloudy', 'Radar', 'Last clear', 'v4', 'v5 (ours)', 'Truth'))
c = CAP['failure_case']
text(L + 10, y + 88, 320, 24, [
    f"Reservoir near Termez, {c['cloud']:.0%} cloud: v5 {c['psnr_v5']:.1f} dB, copy {c['psnr_copy']:.1f} dB. Under full cloud only radar shows today. "
    'Only two test places, and the truth image is up to 20 days away.'], 23)
section(368, y, 206, 112, 'Conclusion', 'E6F0FA')
text(378, y + 26, 187, 86, [
    ('The last clear image matters most.', dict(bold=True, color=INK, size=28)),
    f"v5 matches its copy in PSNR and lowers NDVI error from {ec['ndvi_mae']:.3f} to {e5['ndvi_mae']:.3f} on two test places.",
    ('Next: all of Central Asia, more clear dates, a confidence map.', dict(color=BLUE, bold=True))], 25, gap=6)

text(L, 785, W, 45, [
    ('Code: github.com/ubaydullin/cloud-removal-cau     Live demo: web application on Sentinel data from Google Earth Engine', dict(bold=True, color=INK, size=25)),
    'Contains modified Copernicus Sentinel data 2024–2025. Base platform developed jointly with V. Ernazarov and Sh. Kurbanov.',
    'Backbone: Attention U-Net (Oktay et al., 2018). Baseline: UnCRtainTS (Ebel et al., 2023). DSen2-CR: Meraner et al., 2020. Border: Natural Earth.'], 21, GREY, gap=4)
p = prs.core_properties
p.title, p.author = 'Seeing the Ground Under Clouds', 'Ruslan Axmedov, Saidakbar Ubaydullin'
prs.save(out)
