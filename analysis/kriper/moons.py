"""Сравнить пары серпов на исходных кадрах 640×360. Аргументы: «0 0», «666», ffmpeg."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

out = Path(__file__).resolve().parent
ff = sys.argv[3] if len(sys.argv) > 3 else 'ffmpeg'


def frames(source, start, count):
    arg = ['-ss', str(start)] if start else []
    raw = subprocess.check_output([ff, '-v', 'error', *arg, '-i', source,
                                   '-frames:v', str(count), '-an', '-fps_mode', 'passthrough',
                                   '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
    return np.frombuffer(raw, np.uint8).reshape(count, 360, 640, 3)


# Область поиска, порог цвета. В озере выделяется светлый силуэт.
windows = [(300,20,110,110,110), (360,0,240,172,40), (370,252,45,34,170),
           (215,20,135,125,40), (265,55,120,100,100)]


def mask(frame, i):
    x, y, w, h, threshold = windows[i]
    rgb = frame[y:y+h, x:x+w].astype(float)
    binary = rgb[:,:,0] - (rgb[:,:,1] if i != 2 else 0) > threshold
    row, col = np.where(binary)
    return binary[row.min():row.max()+1, col.min():col.max()+1]


def scaled(a, shape):
    return np.asarray(Image.fromarray(a.astype('uint8')*255).resize(
        shape[::-1], Image.Resampling.BILINEAR)) > 127


def score(a, b):
    p = scaled(a, b.shape)
    return [float((v & b).sum() / (v | b).sum())
            for v in [p, p[::-1], p[:, ::-1], p[::-1, ::-1]]]


forest = frames(sys.argv[1], 130, 360)
samples = [frames(sys.argv[1], t, 16)[15] for t in (22, 74, 94)]
samples += [forest[315], frames(sys.argv[2], 0, 46)[45]]
silhouettes = [mask(z, i) for i, z in enumerate(samples)]
base = silhouettes[0]
values = np.array([score(base, mask(z, 3)) for z in forest])
result = dict(order=['direct', 'flip_y', 'flip_x', 'rotate180'],
              sample_frames=[675, 2235, 2835, 4215, 45],
              sample_iou=[score(base, b) for b in silhouettes],
              forest_n=len(forest), medians=np.median(values, axis=0).tolist(),
              direct_best=int(np.sum(values[:,0] > values[:,1:].max(1))))
text = json.dumps(result, indent=2)
print(text)
(out / 'moons.json').write_text(text + '\n', encoding='utf-8')

page = Image.new('RGB', (1080, 1000), '#0c1625')
draw = ImageDraw.Draw(page)


def label(x, y, s, size, color='#f2f6ff'):
    for font in ['segoeuib.ttf', 'DejaVuSans-Bold.ttf']:
        try:
            face = ImageFont.truetype(font, size)
            break
        except OSError:
            continue
    else:
        raise OSError('Нужен Segoe UI или DejaVu Sans')
    draw.text((x, y), s, font=face, fill=color)


teal = '#74e7d0'
label(26, 12, 'Два серпа в «0 0» и «серии 666»', 32)
for x, name in [(26, 'Сцена'), (294, 'Кадр'), (621, 'Фрагмент'), (866, 'Контур')]:
    label(x, 69, name, 19, teal)
rows = [('Трава', '00:22,5'), ('Двоичный дом', '01:14,5'), ('Вода', '01:34,5'),
        ('Лес · «СЧИТАЙ»', '02:20,5'), ('«Серия 666»', '00:01,5')]
for i, (name, time) in enumerate(rows):
    y = 110 + 176*i
    label(26, y+41, name, 22)
    label(26, y+78, time, 19, teal)
    picture = Image.fromarray(samples[i])
    page.paste(picture.resize((288,162)), (294, y))
    x0, y0, w, h, _ = windows[i]
    zoom = picture.crop((x0, y0, x0+w, y0+h))
    zoom = zoom.resize((round(158*w/h),158))
    page.paste(zoom, (703-zoom.width//2, y+2))
    tile = Image.fromarray(silhouettes[i].astype('uint8')*255)
    page.paste(tile.resize((158,158), Image.Resampling.NEAREST), (865,y+2))
page.save(out / 'moons.jpg', quality=95)
