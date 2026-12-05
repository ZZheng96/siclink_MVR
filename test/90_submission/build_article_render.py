"""One fixed-identity Task1 rendering experiment; run from the project venv."""
import base64
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import sys
import zipfile

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import score_predictions
from src.retrieval import gb2312_characters
from verify import TASK_COUNTS, verify_archive

DATA = ROOT / 'data/siclink-mouse-visual-reconstruction-bci-challenge'
SAMPLE = DATA / 'kaggle_submission_adapter/kaggle_submission_adapter/sample_submission.csv'
TRAIN = DATA / 'siclink_chinese_character_decoding_dataset/train/pictures.npz'
EXP = ROOT / 'test/01_task1_reconstruction/15_font_calibration/artifacts'
CAL = EXP / 'stage_a_best_matches.npz'
EVAL = EXP / 'task1_font_selected.npz'
FONT = Path(r'C:\Windows\Fonts\NotoSansSC-VF.ttf')
RUN = 'mlp_encoding_task2_rerank_task3_soft_v5_task3seed3'
BASE = HERE / 'artifacts' / RUN / 'kaggle_submission.zip'
OUT = HERE / 'artifacts/article_task1_ink_threshold'
SHA = '829df7157c7ac2803e952c981e2722c87a494f0b778c7b640a14683f497c4126'
CONTENT = '9833d9fc3fa6ec19f66b5c450d4cfe9a5c5ef591364e9ebb3a46fc75268ea5be'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raster(font, char):
    im = Image.new('L', (156, 156))
    ImageDraw.Draw(im).text((52, 52), char, font=font, fill=255)
    return np.asarray(im.crop(im.getbbox()))


def center(gray, threshold):
    mask = gray >= threshold
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = crop.shape
    y, x = (64-h)//2, (64-w)//2
    out = np.zeros((64, 64), np.uint8)
    out[y:y+h, x:x+w] = crop * 255
    return out


def main():
    require(sha(BASE) == SHA and verify_archive(BASE)['sha256'] == CONTENT, 'Unexpected baseline')
    record, = [r for r in json.loads((HERE/'kaggle_scores.json').read_text()) if r['run_name'] == RUN]
    require(record['score'] == 22.03655 and record['archive_sha256'] == SHA, 'Score record mismatch')
    chars = gb2312_characters()
    font = ImageFont.truetype(str(FONT), 52)
    font.set_variation_by_name('Regular')
    with np.load(CAL) as a, np.load(TRAIN) as b:
        cal_ids = a['calibration_pictures']
        target_ink = int((b['images'][cal_ids] >= 128).sum())
        hist = np.zeros(256, dtype=np.int64)
        for cp in a['candidate_codepoints']:
            hist += np.bincount(raster(font, chr(cp)).ravel(), minlength=256)
    # Match aggregate public-train foreground area, not OCF or leaderboard feedback.
    # Ties go to the threshold closest to production's 128.
    ink = hist[::-1].cumsum()[::-1]
    threshold = min(range(1, 256), key=lambda t: (abs(int(ink[t])-target_ink), abs(t-128), t))
    lookup = {}
    for char in chars:
        gray = raster(font, char)
        old = center(gray, 128).tobytes()
        new = center(gray, threshold).tobytes()
        if old in lookup and lookup[old] != new:
            lookup[old] = None  # Fail closed for an ambiguous baseline bitmap.
        else:
            lookup[old] = new

    with np.load(EVAL) as a:
        pred, truth, groups = a['predictions'], a['targets'], a['group_ids']
        require(not np.intersect1d(cal_ids, a['picture_indices']).size, 'Calibration/eval glyph overlap')
        new = np.stack([np.frombuffer(lookup[p.tobytes()] or p.tobytes(), np.uint8).reshape(64,64) for p in pred])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    old_s, new_s = [np.asarray(score_predictions(p, truth, device=device)) for p in (pred, new)]
    paired = {}
    for label in ('all', 'mice1', 'mice2'):
        m = np.ones(len(pred), bool) if label == 'all' else np.char.startswith(groups, label+'/')
        paired[label] = dict(n=int(m.sum()), before=float(old_s[m].mean()), after=float(new_s[m].mean()), delta=float((new_s[m]-old_s[m]).mean()))

    with SAMPLE.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        ids = [row[0] for row in reader]
    require(header == ['sample_id','prediction'] and len(ids) == len(set(ids)) == sum(TASK_COUNTS.values()), 'Invalid official sample')
    with zipfile.ZipFile(BASE) as z, z.open('submission.csv') as raw:
        rows = dict(csv.reader(io.StringIO(raw.read().decode())))
    require(rows.pop('sample_id') == 'prediction' and rows.keys() == set(ids), 'Baseline IDs mismatch')
    csvbuf = io.StringIO(newline='')
    writer = csv.writer(csvbuf, lineterminator='\n')
    writer.writerow(header)
    changed = dict.fromkeys(TASK_COUNTS, 0)
    counts = Counter()
    expected = hashlib.sha256()
    ambiguous = 0
    for sid in ids:
        task = sid.split('_')[1]
        counts[task] += 1
        value = rows[sid]
        payload = base64.b64decode(value, validate=True)
        if task == 'task1':
            with Image.open(io.BytesIO(payload)) as im:
                before = im.tobytes()
            after = lookup[before]  # Exact bitmap match only; no sample-number inference.
            if after is None:
                ambiguous += 1
            elif after != before:
                out = io.BytesIO()
                Image.frombytes('L',(64,64),after).save(out, format='PNG')
                payload = out.getvalue()
                value = base64.b64encode(payload).decode('ascii')
                changed[task] += 1
        writer.writerow((sid,value))
        expected.update(sid.encode('ascii') + payload)
    require(counts == TASK_COUNTS and changed['task1'] > 0, 'Invalid counts or no pixel changes')
    archive = io.BytesIO()
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr(zipfile.ZipInfo('submission.csv'),csvbuf.getvalue().encode(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    result = verify_archive(archive)
    require(result['sha256'] == expected.hexdigest(), 'Content/order digest mismatch')
    manifest = dict(baseline=RUN, baseline_public_ocf=record['score'], baseline_zip_sha256=SHA, baseline_content_sha256=CONTENT,
                    source='ref/39.docx; renderer-only interpretation, not author settings', parameter='Noto Sans SC Regular 52 px coverage threshold', before=128, after=threshold,
                    calibration_count=len(cal_ids), calibration_target_ink=target_ink, calibration_old_ink=int(ink[128]), calibration_new_ink=int(ink[threshold]),
                    public_task1_paired_ocf=paired, public_protocol='Experiment 15 historical reused public evaluation, same predictions and targets; not Kaggle.',
                    counts=counts, changed_pixel_rows=changed, ambiguous_preserved=ambiguous, sample_order_checked=True, content_sha256=result['sha256'],
                    zip_sha256=hashlib.sha256(archive.getvalue()).hexdigest(), input_sha256={p.name:sha(p) for p in (FONT, SAMPLE, TRAIN, CAL, EVAL)}, pillow=PIL.__version__)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'kaggle_submission.zip').write_bytes(archive.getvalue())
    text=json.dumps(manifest,indent=2)
    (OUT/'build_manifest.json').write_text(text+'\n',encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
