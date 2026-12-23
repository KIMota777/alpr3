"""Раздельная проверка двух вариантов поиска и двух вариантов чтения номера.

Из папки с распакованным ALPR_3:
ALPR_3/runtime/python.exe compare_stages.py ALPR_3 results
"""
from pathlib import Path
import sys, csv, json, hashlib
if len(sys.argv)!=3:
    raise SystemExit('compare_stages.py <ALPR_3> <отдельная папка результатов>')
app=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(app))
from pipeline import Pipeline,decode
from measure import summarize
from benchmark import load
paths=[app/'report/baseline/predictions.csv',app/'report/predictions.csv']
old,new=[{r['file']:r for r in load(path) if r['group']=='newtest'} for path in paths]
samples=load(app/'data/newtest/labels.csv')
assert len(samples)==len(old)==len(new)==93
assert len(set(s['sha256'] for s in samples))==93
names=['Исходный поиск, исходное чтение','Новый поиск, исходное чтение',
       'Исходный поиск, новое чтение','Новый поиск, новое чтение']
data=[[] for n in names]
model=[Pipeline('baseline'), Pipeline('easyocr')]
cases=[]
def predict(im,pipe,readers):
    vehicles=pipe.detector.vehicles(im)
    plate=pipe.detector.plate(im,vehicles[0]['box']) if vehicles else None
    if plate is None:
        return [0,0,0,0],['','']
    box=plate['box']
    return box,[r.recognize(im,box)['text'] for r in readers]
for i,s in enumerate(samples,1):
    f=s['file']
    content=(app/'data/newtest'/f).read_bytes()
    sig=hashlib.sha256(content).hexdigest()
    assert sig==s['sha256']==old[f]['sha256']==new[f]['sha256']
    im=decode(content)
    both=[predict(im,pipe,[m.reader for m in model]) for pipe in model]
    # Эталон используется только после получения всех четырёх ответов.
    target=s['target']
    assert target==old[f]['target']==new[f]['target'] and target
    for j,saved in enumerate((old[f],new[f])):
        assert both[j][0]==[int(saved['pred_'+k]) for k in ('x1','y1','x2','y2')],f
        assert both[j][1][j]==saved['text'],f
    texts=[both[d][1][r] for r in (0,1) for d in (0,1)]
    for l,t in zip(data,texts):
        l.append({'file':f,'target':target,'text':t})
    cases.append([f,target,*texts,*[' '.join(map(str,box))for box,_ in both],sig])
    if i%20==0:print('Пройдено',i,flush=True)
stats=[summarize(rows) for rows in data]
assert [stats[0]['tp'],stats[-1]['tp']]==[23,68]
def csvout(path,headers,rows):
    with (out/path).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h,delimiter=';')
        w.writerow(headers)
        w.writerows(rows)
csvout('answers_93.csv',['Файл','Эталон',*names,'Исходная рамка x1 y1 x2 y2','Новая рамка x1 y1 x2 y2','SHA-256'],cases)
keys=['tp','substitutions','rejected_pos','precision','recall','f1','cer_all']
csvout('scores.csv',['Условия','Верно','Ошибка','Отказ','Precision','Recall','F1','CER'],
       [[n,*[str(round(t[k],6)).replace('.',',') for k in keys]] for n,t in zip(names,stats)])
(out/'scores.json').write_text(json.dumps(dict(zip(names,stats)),indent=2,ensure_ascii=False),encoding='utf-8')
for n,s in zip(names,stats):
    print(n,*[round(s[k],5) for k in keys])
print('Снимков с изменением рамки', sum(c[-3]!=c[-2] for c in cases))
print('Проверено полное совпадение с сохранёнными предсказаниями и рамками двух исходных конфигураций на 93 фото.')

