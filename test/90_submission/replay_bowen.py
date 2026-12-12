"""按公开索引重建 bowen1314 的预测，仅用于对照，不运行神经解码。"""
import base64
import csv
import hashlib
import io
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data/siclink-mouse-visual-reconstruction-bci-challenge'
SOURCE = 'https://www.kaggle.com/datasets/bowen1314/siclink-full-solution-prediction-release'
EXPECTED = '6677a1a196ee817aa749ad5705705502f651f0c31c4dd8fa00b9c083188db07e'


def rebuild(release):
    template = DATA / 'kaggle_submission_adapter/kaggle_submission_adapter/sample_submission.csv'
    with template.open(encoding='utf-8-sig', newline='') as f:
        header, *samples = csv.reader(f)
    with np.load(DATA / 'siclink_chinese_character_decoding_dataset/train/pictures.npz', allow_pickle=False) as train:
        binary = (train['images'] >= 128).astype(np.uint8) * 255
    with ZipFile(release) as src:
        rows = list(csv.DictReader(io.StringIO(src.read('predictions_index.csv').decode('utf-8-sig'))))
        with np.load(io.BytesIO(src.read('own_pixels.npz')), allow_pickle=False) as data:
            own = dict(zip(data['sample_ids'].astype(str), data['images'], strict=True))
    ids = [row['sample_id'] for row in rows]
    if len(ids) != 30200 or ids != [s[0] for s in samples]:
        raise ValueError('预测索引与官方模板不符')
    content = io.StringIO(newline='')
    writer = csv.writer(content)
    writer.writerow(header)
    for row in rows:
        key = row['sample_id']
        if row['kind'] == 'index' and row['form'] == 'bin':
            pixels = binary[int(row['train_index'])]
        elif row['kind'] == 'pixels':
            pixels = own[key]
        else:
            raise ValueError(key)
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format='PNG')
        writer.writerow([key, base64.b64encode(buf.getvalue()).decode('ascii')])
    archive = io.BytesIO()
    with ZipFile(archive, 'w', ZIP_DEFLATED) as out:
        out.comment = (f'Predictions by bowen1314, {SOURCE}, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ '
                       'Repackaged; pixels unchanged. Competition data subject to competition rules.').encode()
        out.writestr('submission.csv', content.getvalue())
    digest = hashlib.sha256()
    with ZipFile(archive) as out:
        with out.open('submission.csv') as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding='utf8'))
            if next(reader) != ['sample_id', 'prediction']:
                raise ValueError(header)
            for expected, (key, png) in zip(ids, reader, strict=True):
                with Image.open(io.BytesIO(base64.b64decode(png, validate=True))) as img:
                    if key != expected or img.mode != 'L' or img.size != (64, 64):
                        raise ValueError(key)
                    digest.update(img.tobytes())
    if digest.hexdigest() != EXPECTED:
        raise ValueError(digest.hexdigest())
    path = HERE / 'artifacts/bowen1314_5931402/kaggle_submission.zip'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(archive.getvalue())
    print(path, len(ids), len(own), digest.hexdigest())


if __name__ == '__main__':
    rebuild(sys.argv[1])
