import json,sys,time,urllib.request
def req(p,b=None,t=900):
    r=urllib.request.Request('http://127.0.0.1:8911'+p,data=json.dumps(b).encode() if b else None,headers={'Content-Type':'application/json'}); return json.load(urllib.request.urlopen(r,timeout=t))
while True:
    try: req('/health'); break
    except OSError: time.sleep(.5)
tok=json.load(open('logs/deep.tokens.json')); req('/slots/0?action=restore',dict(filename='next-120k'))
code=open('bench/deep.py').read()[:6000]
e=req('/tokenize',dict(content="\n\nHere is a Python file:\n```python\n"+code+"\n```\nRepeat the whole file, but rename the class Clocks to GpuClocks everywhere. Output only the code.\n```python\n"))['tokens']
req('/completion',dict(prompt=tok[:120004],n_predict=96,temperature=0,ignore_eos=True,cache_prompt=True))   # warm up the expert cache
for name,p in (('edit',tok[:120000]+e),('text',tok[:122000]),('edit',tok[:120000]+e),('text',tok[:122000])):
    r=req('/completion',dict(prompt=p,n_predict=192,temperature=0,seed=1,ignore_eos=True,cache_prompt=True)); t=r['timings']
    print('%s at %d tokens: %.1f tok/s, drafts %d of %d accepted | %r'%(name,len(p),t['predicted_per_second'],t.get('draft_n_accepted',0),t.get('draft_n',0),r['content'][:50]))
