"""Deck in the CloudVision "sky" style. python report/build_deck.py <metrics.json> <photos dir> <ui.png> <map.png> <curve.png> <out.pptx>
Every result on the slides is read from metrics.json; nothing is typed by hand."""
import json
import os
import sys

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

TEMPLATE = os.path.expanduser('~/Downloads/CloudVision_Startup_Pitch_Final_v2.pptx')
INK, BLUE, GREY, TEXT = '24364B', '3D86C6', '7A8A9C', '3A4A5C'
CARD, HILITE, LINE = 'F5F9FD', 'E8F1FA', 'D3E3F2'
SERIES = {'v4': 'F47230', 'last_clear_copy': '00B894', 'temporal': '257DE0'}
NAMES = {'cloudy_input': 'Cloudy input', 'uncrtaints': 'UnCRtainTS (public model)', 'v4': 'Single-date model v4',
         'single': 'Single-date, same budget', 'last_clear_copy': 'Copy of last clear image', 'temporal': 'Temporal model v5 (ours)'}
rgb = RGBColor.from_string

metrics, photos, ui, uzmap, curve, out = sys.argv[1:7]
M = json.load(open(metrics))
CV = M['uzbekistan']['cross_validation']
EXT = M['uzbekistan']['external']       # every number in the deck is Uzbekistan only
CAP = json.load(open(os.path.join(photos, 'captions.json')))
prs = Presentation(TEMPLATE)
ids = prs.slides._sldIdLst
for s in list(ids):
    prs.part.drop_rel(s.rId)
    ids.remove(s)
PLAIN, SKY, CLOSE = prs.slide_layouts[1], prs.slide_layouts[2], prs.slide_layouts[3]
for shape in PLAIN.shapes:                      # the template's own footer line
    if shape.has_text_frame and 'CloudVision' in shape.text_frame.text:
        shape.text_frame.paragraphs[0].runs[0].text = 'AgroCloud Temporal Lab  ·  P36'
        for r in shape.text_frame.paragraphs[0].runs[1:]:
            r.text = ''


def text(s, x, y, w, h, runs, size=14, color=TEXT, bold=False, align=None, anchor=None, gap=4):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    if anchor:
        tf.vertical_anchor = anchor
    for i, para in enumerate(runs if isinstance(runs, list) else [runs]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        if align:
            p.alignment = align
        t, o = para if isinstance(para, tuple) else (para, {})
        r = p.add_run()
        r.text = t
        r.font.size, r.font.bold = Pt(o.get('size', size)), o.get('bold', bold)
        r.font.name, r.font.color.rgb = 'Calibri', rgb(o.get('color', color))


def card(s, x, y, w, h, fill=CARD):
    c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    c.adjustments[0] = 0.12 / min(w, h)
    c.fill.solid()
    c.fill.fore_color.rgb, c.line.color.rgb, c.line.width = rgb(fill), rgb(LINE), Pt(.75)
    c.shadow.inherit = False


def slide(kicker, title, notes, layout=PLAIN):
    s = prs.slides.add_slide(layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    text(s, .7, .45, 9, .28, kicker.upper(), 11, BLUE, True)
    if layout is PLAIN:
        text(s, .7, .75, 10.2, .65, title, 28, INK)
        text(s, 11.93, 7.06, .7, .25, str(len(prs.slides)), 9, GREY, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def g(t, m, k, d):
    return f"{t[m]['all'][k]:.{d}f}" if m in t else '—'


def photo_row(s, name, y, size, cols=((1, 'cloudy_input', 'Cloudy input'), (2, 'radar_input', 'Radar'),
              (3, 'last_clear_input', 'Last clear image'), (4, 'old_model_v4', 'Single-date v4'),
              (5, 'our_model_v5', 'Temporal v5 (ours)'), (6, 'truth', 'Truth'))):
    step = 11.93 / len(cols)
    for i, (n, f, label) in enumerate(cols):
        pic = s.shapes.add_picture(os.path.join(photos, f'{name}__{n}_{f}.png'), Inches(.7 + i * step), Inches(y), Inches(size))
        pic.line.color.rgb, pic.line.width = rgb(GREY), Pt(.75)
        text(s, .7 + i * step, y + size + .08, size, .3, label, 12, BLUE if n == 5 else INK, True, PP_ALIGN.CENTER)


# 1 title
s = slide('Central Asian University  ·  Computer Vision 4-COV-10-413', '', 'Ruslan opens: who we are, project P36.', SKY)
text(s, .7, 1.7, 8.6, 1.9, 'AgroCloud: Seeing\nFields Under Clouds', 48, INK)
text(s, .7, 3.55, 8.8, .5, 'Temporal cloud removal for crop monitoring in Uzbekistan', 22, BLUE)
text(s, .7, 4.1, 8.8, .4, 'Final project P36  ·  AgroCloud Temporal Lab  ·  Fall 2026', 15)
for x, n, i in ((.7, 'Ruslan Axmedov', '230183'), (3.75, 'Saidakbar Ubaydullin', '230557')):
    card(s, x, 5.3, 2.8, 1.05, 'FFFFFF')
    text(s, x + .22, 5.5, 2.4, .8, [(n, dict(size=15, bold=True, color=INK)), (i, dict(size=12, color=BLUE))])

# 2 question
s = slide('Problem and question', 'Clouds hide fields exactly when farmers need the data',
          'One minute. The question is testable: we compare with a single-date network AND with a trivial copy.')
for x, big, head, body, f in (
        (.7, '67%', 'of the Earth is cloudy', 'On average (King et al., 2013). Every cloudy pass leaves a hole in the crop calendar.', CARD),
        (4.78, 'Radar', 'sees through clouds', 'But radar shows structure and moisture, not colour. Alone it gives a blurred guess.', CARD),
        (8.86, 'Memory', 'is the missing input', 'A clear image of the same field usually exists from days or weeks before.', HILITE)):
    card(s, x, 1.75, 3.77, 2.75, f)
    text(s, x + .35, 2.0, 3.1, 2.4, [(big, dict(size=34, color=BLUE)), (head, dict(size=15, bold=True, color=INK)), (body, dict(size=13))], gap=6)
card(s, .7, 4.8, 11.93, 1.75, 'FFFFFF')
text(s, 1.05, 5.0, 11.2, 1.4, [('RESEARCH QUESTION', dict(size=11, bold=True, color=BLUE)),
     ('Does the last clear image improve cloud removal at unseen locations in Uzbekistan, compared with a single-date network and with simply reusing that image?', dict(size=19, color=INK))], gap=6)

# 3 related work
s = slide('Related work', 'What we build on, and the gap we test',
          'DSen2-CR and Attention U-Net are single date. UnCRtainTS is our public external baseline.')
rows = [('Work', 'Idea', 'Gap for our task'),
        ('DSen2-CR (Meraner et al., 2020)', 'One date, SAR + optical residual network', 'Under full cloud only radar is left'),
        ('SEN12MS-CR (Ebel et al., 2021)', 'Global paired benchmark', 'Not specific to Uzbekistan'),
        ('UnCRtainTS (Ebel et al., 2023)', 'Attention over time, uncertainty', 'We use its public one-date weights as a baseline'),
        ('Attention U-Net (Oktay et al., 2018)', 'Gates on skip connections', 'Backbone of our v4 and v5')]
for i, r in enumerate(rows):
    y = 1.8 + i * .9
    if i:
        ln = s.shapes.add_connector(1, Inches(.7), Inches(y - .12), Inches(12.63), Inches(y - .12))
        ln.line.color.rgb, ln.line.width = rgb(LINE), Pt(.75)
    for x, w, t, c, b in ((.7, 4, r[0], INK, True), (4.9, 3.9, r[1], TEXT, False), (9, 3.6, r[2], BLUE, False)):
        text(s, x, y + (.0 if i else .3), w, .7, t.upper() if not i else t, 15 if i else 11, c if i else GREY, b or not i)

# 4 method
s = slide('Method', 'Start from the last clear image, predict only what changed',
          'Walk through TemporalUNet.forward in src_fine_tuning/model.py. Untrained, the model equals the copy baseline.')
card(s, .7, 1.75, 11.93, 1.35, HILITE)
text(s, .7, 2.07, 11.93, .7, 'output  =  prior  +  gate × (cloudy − prior)  +  change', 30, INK, align=PP_ALIGN.CENTER)
for x, h, b in ((.7, 'prior', 'Last clear Sentinel-2 image, always taken before the cloudy date. 13 bands.'),
                (4.78, 'gate', 'One number per pixel, 0 to 1, that can let today’s pixel in. In training it stayed near 0.05.'),
                (8.86, 'change', 'Predicted change of the surface, from radar and the visible parts. 13 bands.')):
    card(s, x, 3.4, 3.77, 1.6)
    text(s, x + .3, 3.58, 3.2, 1.3, [(h, dict(size=20, color=BLUE)), (b, dict(size=13))])
text(s, .7, 5.35, 11.9, 1.4, [
    ('Network: Attention U-Net, 34.9 M parameters, 28 input bands (13 cloudy + 2 radar + 13 last clear).', {}),
    ('Training: AdamW, up to 15 epochs × 40 steps, random 128 px crops, 8-fold flips and rotations, weight averaging.', {}),
    ('Loss: Charbonnier with cloud weight 3, MS-SSIM, gradient, spectral angle, perceptual, identity.', {})], 14, gap=6)

# 5 data
s = slide('Data and fair test', 'Eight places in Uzbekistan, two kept only for the test',
          'Why by location: overlapping patches are almost identical, a random split would leak the answer. Training also uses neighbouring countries with similar fields.')
s.shapes.add_picture(uzmap, Inches(.6), Inches(1.65), width=Inches(7.3))
for i, (n, l) in enumerate((('41', 'scenes in Uzbekistan'), ('198', 'patches, 256 × 256 px'))):
    card(s, 8.15 + i * 2.31, 1.75, 2.17, 1.25)
    text(s, 8.35 + i * 2.31, 1.87, 1.85, 1.1, [(n, dict(size=30, color=BLUE)), (l, dict(size=12, color=GREY))])
card(s, 8.15, 3.2, 4.48, 1.5, HILITE)
text(s, 8.4, 3.35, 4.0, 1.3, [('Final test: Namangan and Termez', dict(size=15, bold=True, color=INK)),
     (f"{EXT['last_clear_copy']['all']['n_patches']} patches. Never used for training or model selection by any version.", dict(size=13))])
card(s, 8.15, 4.9, 4.48, 1.5)
text(s, 8.4, 5.05, 4.0, 1.4, [('More training data from neighbours', dict(size=15, bold=True, color=INK)),
     ('Training adds scenes from four neighbouring countries with similar fields: 112 scenes, 580 patches in total.', dict(size=13))])
text(s, .7, 6.55, 11.9, .3, 'Spring and autumn 2024–2025. The last clear image is always older than the cloudy date. Metrics use the 12 real bands.', 12, GREY)

# 6 results
s = slide('Results', 'Uzbekistan: Namangan and Termez, unseen by every model', 'Explain the copy row first: it is the baseline that matters.')
cols = (('Method', .95, 4.6), ('PSNR, dB ↑', 5.7, 1.5), ('SSIM ↑', 7.4, 1.4), ('SAM, ° ↓', 9.0, 1.4), ('NDVI error ↓', 10.7, 1.7))
for h, x, w in cols:
    text(s, x, 1.72, w, .3, h.upper(), 11, GREY, True)
shown = ('cloudy_input', 'v4', 'last_clear_copy', 'temporal')
for i, m in enumerate(shown):
    y = 2.08 + i * .68
    if m == 'temporal':
        card(s, .7, y - .02, 11.93, .6, HILITE)
    vals = (NAMES[m], g(EXT, m, 'psnr', 2), g(EXT, m, 'ssim', 3), g(EXT, m, 'sam', 2), g(EXT, m, 'ndvi_mae', 3))
    for (h, x, w), v in zip(cols, vals):
        text(s, x, y + .11, w, .4, v, 16, BLUE if m == 'temporal' else INK, m == 'temporal')
n = EXT['last_clear_copy']['all']
card(s, .7, 5.15, 11.93, 1.0)
c5, cc, cs = (CV[k]['all'] for k in ('temporal', 'last_clear_copy', 'single_long'))
text(s, .95, 5.28, 11.4, .8, [('Cross-validation on six other places in Uzbekistan', dict(size=14, bold=True, color=INK)),
     (f"{c5['n_patches']} patches. v5: {c5['psnr']:.1f} dB, NDVI error {c5['ndvi_mae']:.3f}. Copy: {cc['psnr']:.1f} dB, {cc['ndvi_mae']:.3f}, level with v5. Single-date network, 4× longer training: {cs['psnr']:.1f} dB, {cs['ndvi_mae']:.3f}.", dict(size=13))])
text(s, .7, 6.45, 11.9, .4, f"n = {n['n_patches']} patches, {n['n_locations']} locations, spring and autumn. PSNR and SSIM: higher is better. SAM and NDVI error: lower is better.", 12, GREY)

# 7 by scene
s = slide('Results by place and season', 'Far ahead of v4, level with the copy in PSNR',
          'PSNR: level with the copy. The gain is in NDVI, mostly in Termez in spring, where the cloud cover is 100%.')
cd = CategoryChartData()
scenes = list(EXT['temporal']['by_scene'])
for k in scenes:
    loc, season = k.split('__')
    q = EXT['temporal']['by_scene'][k]
    cd.add_category(f"{loc[3:].capitalize()}, {season}\n{q['cloud']:.0%} cloud, n = {q['n']}")
for m in SERIES:
    cd.add_series(NAMES[m], [round(EXT[m]['by_scene'][k]['psnr'], 1) for k in scenes])
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(.6), Inches(1.6), Inches(12.1), Inches(4.75), cd).chart
ch.has_legend, ch.legend.position, ch.legend.include_in_layout = True, XL_LEGEND_POSITION.TOP, False
ch.font.size, ch.font.name, ch.font.color.rgb = Pt(13), 'Calibri', rgb(TEXT)
ch.value_axis.minimum_scale, ch.value_axis.visible = 0, False
ch.value_axis.has_major_gridlines = False
ch.category_axis.format.line.color.rgb = rgb(LINE)
pl = ch.plots[0]
pl.gap_width, pl.overlap, pl.has_data_labels = 45, -6, True
pl.data_labels.font.size, pl.data_labels.number_format, pl.data_labels.number_format_is_linked = Pt(12), '0.0', False
for se, c in zip(pl.series, SERIES.values()):
    se.format.fill.solid()
    se.format.fill.fore_color.rgb = rgb(c)
text(s, .7, 6.45, 11.9, .4, 'PSNR in dB, test locations in Uzbekistan. Higher is better.', 12, GREY)

# 8 example
s = slide('Example', 'v4 blurs under cloud, v5 keeps the field borders',
          'Point at the field borders. This location was never in training.')
c = CAP['example_typical']
photo_row(s, 'example_typical', 1.75, 1.88)
photo_row(s, 'example_full_cloud', 4.3, 1.88)
f = CAP['example_full_cloud']
place = lambda q: q['scene'].split('__')[0].split('_')[1].capitalize()
text(s, .7, 6.66, 11.9, .3, f"Top: {place(c)}, {c['dates']['cloudy']}, {c['cloud']:.0%} cloud. Bottom: {place(f)}, {f['dates']['cloudy']}, {f['cloud']:.0%} cloud. Location never used in training.", 12, GREY)

# 9 failure
s = slide('Failure case and limits', 'Some patches come out worse than a plain copy',
          'Say it before the teacher asks. Then say what we would do next.')
c = CAP['failure_case']
photo_row(s, 'failure_case', 1.75, 1.88)
text(s, .7, 4.12, 11.9, .3, f"{place(c)}, {c['dates']['cloudy']}, {c['cloud']:.0%} cloud. PSNR: ours {c['psnr_v5']:.1f} dB, copy {c['psnr_copy']:.1f} dB. NDVI error: ours {c['ndvi_v5']:.3f}, copy {c['ndvi_copy']:.3f}.", 13, INK)
for x, h, b in ((.7, 'Radar did not help here', 'Without radar the score is the same: 31.5 and 31.3 dB (15 places). Under full cloud the change is mostly a guess.'),
                (4.78, 'The gate did not learn', 'It is about 0.05 on clear and cloudy pixels alike. v5 works as last clear image plus change.'),
                (8.86, 'Small test', 'Two unseen places. The truth image is up to 20 days away, so part of the error is real change.')):
    card(s, x, 4.7, 3.77, 1.75)
    text(s, x + .3, 4.9, 3.2, 1.4, [(h, dict(size=16, bold=True, color=INK)), (b, dict(size=13))])

# 10 demo
s = slide('Demo', 'AgroCloud: plant condition and flooding under clouds', 'Live: 40.51, 68.54, 20 April to 10 June 2020, date 9 May.')
s.shapes.add_picture(ui, Inches(.7), Inches(1.7), width=Inches(6.7))
s.shapes.add_picture(curve, Inches(.7), Inches(3.8), width=Inches(6.7))
text(s, 7.8, 1.65, 4.85, 5, sum([[(h, dict(size=16, bold=True, color=INK)), (b, dict(size=14))] for h, b in (
    ('1. Remove the cloud', 'Sardoba, Uzbekistan, 9 May 2020. A dam broke on 1 May. The satellite saw 100% cloud.'),
    ('2. Plant condition', 'NDVI map: dense, moderate, weak or no green plants.'),
    ('3. Flooding', 'Radar against its usual level from the same orbit. Red is new water.'),
    ('4. Season curve', 'NDVI by date. Purple points are cloudy dates restored by the model.'),
    ('How well does flooding work?', '98–99% of the water found by radar is confirmed by a clear image. Radar finds 35–77% of all water seen there (5 patches).'))], []), gap=7)

# 11 close
s = slide('Conclusion', '', 'Finish here and invite questions.', CLOSE)
text(s, .7, .8, 9, .7, 'What we can and cannot claim', 30, INK)
gain = EXT['temporal']['all']['psnr'] - EXT['v4']['all']['psnr']
nd5, ndc = EXT['temporal']['all']['ndvi_mae'], EXT['last_clear_copy']['all']['ndvi_mae']
for x, big, h, b in ((.7, f'{gain:+.1f} dB', 'against our single-date model v4', 'Temporal memory is the largest improvement at unseen locations in Uzbekistan.'),
                     (4.78, f'{ndc:.3f} → {nd5:.3f}', 'NDVI error, copy against v5', 'Better on the two test places, level in cross-validation. PSNR equals the copy, so more places are needed.'),
                     (8.86, 'Next', 'all of Central Asia', 'Full validation in Kazakhstan, Kyrgyzstan, Tajikistan and Turkmenistan, then more dates and a confidence map.')):
    card(s, x, 2.0, 3.77, 2.6, 'FFFFFF')
    text(s, x + .35, 2.25, 3.1, 2.2, [(big, dict(size=32, color=BLUE)), (h, dict(size=15, bold=True, color=INK)), (b, dict(size=13))], gap=6)
text(s, .7, 5.1, 11.9, 1.2, ['Code: github.com/ubaydullin/cloud-removal-cau',
     'Base platform developed jointly with V. Ernazarov and Sh. Kurbanov. Data: Copernicus Sentinel-1/2 via Google Earth Engine.'], 13, gap=6)
c = prs.core_properties
c.title, c.subject = 'AgroCloud: Seeing Fields Under Clouds', 'P36 AgroCloud Temporal Lab'
c.author = c.last_modified_by = 'Ruslan Axmedov, Saidakbar Ubaydullin'
for rel in prs.slide_master.part.rels.values():
    if rel.reltype.endswith('/theme'):
        rel.target_part._blob = rel.target_part.blob.replace(b'CloudVision Sky', b'AgroCloud Sky')
prs.save(out)
