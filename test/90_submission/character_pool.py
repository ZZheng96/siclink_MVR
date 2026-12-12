"""Train-only glyph matching and article prefix comparison."""
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFont

ROOT = Path(__file__).resolve().parents[2]
PREFIX = '三工土士寸大上小口山巾千川夕广门弓子女马丰王开井天夫元云专木五不犬歹友尤车巨牙屯戈止少日目中贝内水见牛手气毛壬夭长斤反父今月氏勿六文方火斗户心尺丑巴予玉末未示正甘世古丙石戊龙平东业目且甲申电田由央兄皿'


def table():
    url = 'https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip'
    with urllib.request.urlopen(url, timeout=25) as f:
        z = zipfile.ZipFile(io.BytesIO(f.read()))
    text = z.read('Unihan_OtherMappings.txt').decode()
    rows = {int(i): chr(int(cp, 16)) for cp, i in re.findall(r'U\+([0-9A-F]+)\tkTGH\t2013:(\d+)', text)}
    return ''.join(rows[i] for i in range(1, 8106))


def crop(im):
    ink = im.crop(im.point(lambda v: 255 if v >= 128 else 0).getbbox())
    canvas = Image.new('L', (64, 64))
    canvas.paste(ink, ((64-ink.width)//2, (64-ink.height)//2))
    return np.asarray(ink.resize((48, 48))), np.asarray(canvas)


def features(images):
    tight, centered = zip(*images)
    return torch.cat((pooled(tight), 0.4 * pooled(centered)), 1) / (1.16 ** .5)


def pooled(images):
    x = torch.as_tensor(np.stack(images), device='cuda', dtype=torch.float32)[:, None]
    return F.normalize(F.avg_pool2d(x, 4, 2).flatten(1))


def match(chars):
    train = next(ROOT.glob('data/*/*/train/pictures.npz'))
    with np.load(train) as f:
        images = f['images']
    x = features([crop(Image.fromarray(im)) for im in images])
    font = ImageFont.truetype('C:/Windows/Fonts/NotoSansSC-VF.ttf', 52)
    font.set_variation_by_name('Regular')
    def draw(c):
        mask = font.getmask(c, 'L')
        return crop(Image.frombytes('L', mask.size, bytes(mask)))
    y = features([draw(c) for c in chars])
    sim = x @ y.T
    scores, ids = sim.topk(2)
    constrained = ''.join(chars[i] for i in sim[:, :3500].argmax(1).tolist())
    labels = ''.join(chars[i] for i in ids[:, 0].tolist())
    print('train', len(labels), 'unique', len(set(labels)), 'similarity', np.percentile(scores[:, 0].cpu(), [0, 5, 50]), 'margin', np.percentile((scores[:, 0]-scores[:, 1]).cpu(), [0, 5, 50]))
    print('ambiguous', [(labels[i], chars[ids[i, 1]], round(float(scores[i, 0]-scores[i, 1]), 4)) for i in (scores[:, 0]-scores[:, 1]).argsort()[:12].tolist()])
    print('changes under level 1 restriction', [(a, b) for a, b in zip(labels, constrained) if a != b])
    print('unique level 1', len(set(constrained)))
    return constrained


def compare(level, seen):
    pool = ''.join(c for c in level if c not in seen)
    print('outside', len(seen-set(level)), ''.join(sorted(seen-set(level)))[:80], 'pool', len(pool))
    print('prefix', len(PREFIX), len(set(PREFIX)), 'outside', set(PREFIX)-set(level), 'seen', set(PREFIX)&seen)
    end = level.index('皿')+1
    print('through 皿', end, 'unseen', sum(c not in seen for c in level[:end]), 'extra', ''.join(c for c in level[:end] if c not in seen and c not in PREFIX))
    print('mismatches', [(i, a, b) for i, (a, b) in enumerate(zip(PREFIX, pool), 1) if a != b][:10])
    print('last seen', [(i, c) for i, c in enumerate(level, 1) if c in seen][-15:])
    print('through 3088', len(set(level[:3088])-seen), 'gaps after 3000', ''.join(c for c in level[3000:3088] if c not in seen))
    print('340th', level.index(pool[339])+1, pool[330:345])
    print('per 500', [sum(c not in seen for c in level[i:i+500]) for i in range(0, 3500, 500)])


if __name__ == '__main__':
    tgh = table()
    gb = bytes(a for b in range(176, 248) for d in range(161, 255) for a in (b, d)).decode('gb2312', errors='ignore')
    chars = ''.join(dict.fromkeys(tgh+gb))
    print('candidates', len(chars))
    compare(tgh[:3500], set(match(chars)))
