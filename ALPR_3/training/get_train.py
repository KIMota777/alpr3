"""Reproduce the ALPR tuning subset. No models or evaluation outputs are needed.

python -B get_train.py [--check path/to/report/predictions.csv]
Requires Python 3.10+ and Pillow. No local images or labels are sent to the server.
"""
import argparse, csv, hashlib, io, re, struct, time, zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen
from zipfile import ZipFile
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'images'
REPO = 'https://huggingface.co/datasets/AY000554/Car_plate_OCR_dataset'
REV = '67466c9fc2e6571f190447d812dd3f1cda5589e2'
BASE = f'{REPO}/resolve/{REV}/'
ZIP = BASE + 'train.zip'
NAME_HASH = 'ceec3d5bc1f9a1a2cac7e73da5ab17d5ed308437a6cc7b52592b59073c55e22c'
INDEX_HASH = '3dad8314607d87951d2d8bc9607ca4c725360152ca2b8e67e323d281aad7e53f'
SEED = 'ALPR-42-20261217'
ALPHABET = 'ABEKMHOPCTYX'
LAT = str.maketrans('АВЕКМНОРСТУХ',ALPHABET)
PAT = re.compile(r'[ABEKMHOPCTYX][0-9]{3}[ABEKMHOPCTYX]{2}[0-9]{2,3}')
def digest(b):
    return hashlib.sha256(b).hexdigest()

def fetch(spec, size):
    for k in range(4):
        try:
            req = Request(ZIP, headers={'User-Agent':'ALPR-University-Project/1.0','Range':'bytes='+spec})
            with urlopen(req, timeout=100) as r:
                if r.status != 206 or not spec.startswith('-') and not r.headers.get('Content-Range','').startswith('bytes '+spec+'/'):
                    raise OSError('Expected a byte range, received '+str(r.status)+' '+str(r.headers.get('Content-Range')))
                buf=r.read(size+1)
            if len(buf)!=size:
                raise OSError(f'Incomplete range {spec}')
            return buf
        except OSError as err:
            print('Range',spec,err,flush=True)
            if k==3: raise
            time.sleep(2**k)

def members():
    eocd = fetch('-22',22)
    key,disk,first,part,total,size,offset,comment=struct.unpack('<4s4H2IH', eocd)
    if key!=b'PK\x05\x06' or disk or first or part!=total or comment or size>10000000:
        raise ValueError('Unexpected archive layout')
    central = fetch('-'+str(size+22),size+22)
    with ZipFile(io.BytesIO(central)) as z:
        fs = [SimpleNamespace(**{key:getattr(m,key) for key in ('filename','compress_type','file_size','compress_size','CRC','header_offset')}) for m in z.infolist() if not m.is_dir()]
    names = ''.join(x.filename+'\n' for x in fs)
    if digest(names.encode()) != NAME_HASH:
        raise ValueError('Archive differs from pinned revision')
    # ZipFile treats our isolated central directory as starting at offset 0.
    # Restore absolute positions in the remote archive before requesting a range.
    for entry in fs: entry.header_offset += offset
    if not (0<=fs[0].header_offset<fs[-1].header_offset<offset):
        raise ValueError('Unexpected offsets')
    for i,entry in enumerate(fs):
        name=Path(entry.filename)
        if not PAT.fullmatch(name.stem) or entry.filename!='train/img/'+name.stem+'.png' or entry.file_size>3000000:
            raise ValueError(f'Invalid image name or size {entry.filename}')
        entry.last=(fs[i+1].header_offset if i+1<len(fs) else offset)-1
    print('Archive bytes:',offset+size+22,'entries:',len(fs),'index:',size+22,flush=True)
    return fs

def choose(entries):
    # 24 contiguous windows of 500, each from its own stratum. Hash the seed
    # and stratum number so the order is independent of the Python PRNG.
    regions = [Path(m.filename).stem[6:] for m in entries]
    blocks=[]
    for i in range(24):
        lo=i*len(entries)//24
        hi=(i+1)*len(entries)//24
        start=lo+int(digest(f'{SEED}:{i}'.encode()),16)%(hi-lo-500+1)
        blocks.append(list(range(start,start+500)))
    selected=[j for b in blocks for j in b]
    missing=sorted(set(regions)-{regions[j] for j in selected})
    counts=Counter(regions[j] for j in selected)
    for region in missing:
        idx=next(j for j in reversed(blocks[23]) if counts[regions[j]]>=10)
        blocks[23].remove(idx)
        counts[regions[idx]]-=1
        blocks.append([regions.index(region)])
    print('Extra rare codes:',missing,flush=True)
    return blocks

def read_block(part):
    idxs, entries = part
    result=[]
    start,stop=entries[idxs[0]].header_offset,entries[idxs[-1]].last
    data=None
    for idx in idxs:
        m=entries[idx]
        out=DEST/Path(m.filename).name
        if out.exists():
            buf=out.read_bytes()
        else:
            if data is None: data=fetch(f'{start}-{stop}',stop-start+1)
            i=m.header_offset-start
            if data[i:i+4]!=b'PK\x03\x04': raise ValueError('ZIP signature')
            name,extra=struct.unpack_from('<HH',data,i+26)
            if data[i+30:i+30+name].decode()!=m.filename: raise ValueError('ZIP entry')
            i+=30+name+extra
            raw=data[i:i+m.compress_size]
            if m.compress_type not in (0,8): raise ValueError('ZIP compression')
            buf=zlib.decompress(raw,-15) if m.compress_type==8 else raw
        if len(buf)!=m.file_size or zlib.crc32(buf)!=m.CRC: raise ValueError('CRC error '+m.filename)
        with Image.open(io.BytesIO(buf),formats=('PNG',)) as im:
            if im.width*im.height>2000000: raise ValueError('Oversized image')
            im.load()
            w,h=im.size
            mode=im.mode
        if not out.exists():
            tmp=out.with_suffix('.tmp')
            tmp.write_bytes(buf)
            tmp.replace(out)
        result.append((idx,out.name,out.stem,w,h,mode,digest(buf)))
    print('OK',idxs[0],len(result),'files',stop-start+1,'bytes',flush=True)
    return result

def main(check):
    DEST.mkdir(exist_ok=True)
    entries=members()
    blocks=choose(entries)
    idxs=[j for b in blocks for j in b]
    nbytes=sum(entries[b[-1]].last-entries[b[0]].header_offset+1 for b in blocks)
    print('ZIP data to read:',nbytes,flush=True)
    if nbytes>390000000: raise ValueError('Range budget exceeded')
    labels={Path(entries[j].filename).stem for j in idxs}
    if len(labels)!=12000: raise ValueError('Expected 12000 distinct numbers')
    if check:
        with check.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        have=[r['target'].strip().upper().translate(LAT) for r in rows if r['target'].strip()]
        if any(not PAT.fullmatch(t) for t in have) or labels.intersection(have): raise ValueError('Check evaluation labels')
        print('Evaluation images:',len(rows),'non-empty labels:',len(have),'overlap: 0',flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        records=[item for part in pool.map(read_block,[(b,entries) for b in blocks]) for item in part]
    if len({r[-1] for r in records})!=len(records): raise ValueError('Duplicate images')
    f=io.StringIO(newline='')
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(['train_index_zero_based','file','target','width','height','mode','sha256'])
    writer.writerows(records)
    data=f.getvalue().encode('utf-8')
    if digest(data)!=INDEX_HASH: raise ValueError('Index SHA256 mismatch')
    (ROOT/'index.csv').write_bytes(data)
    print('Index SHA256:',digest(data))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',type=Path)
    main(parser.parse_args().check)
