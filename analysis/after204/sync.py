"""Сравнение длительности и звука «0 0» и «конца». Требуются FFmpeg и NumPy."""
from pathlib import Path
import numpy as np
import json,sys,subprocess,hashlib
out=Path(__file__).resolve().parent
root=Path(sys.argv[1])
ff=sys.argv[2] if len(sys.argv)>2 else 'ffmpeg'
def decode(path,sr=48000):
    b=subprocess.check_output([ff,'-v','error','-i',str(path),'-vn','-ar',str(sr),'-ac','2','-f','f32le','-'])
    return np.frombuffer(b,dtype='<f4').reshape(-1,2).astype('float64')

sr=8000
sound={'first':root/'LXYMa45krME.sync.webm','end':root/'mPEs-TdmdQk.webm'}
aud={k:decode(v,sr).mean(1) for k,v in sound.items()}
def corr(u,v):
    return float(np.corrcoef(u,v)[0,1])
def minmax(a,b):
    # Positive lag: a starts later in b
    n=2**int(np.ceil(np.log2(len(a)+len(b))))
    z=np.fft.irfft(np.fft.rfft(a[::-1],n)*np.fft.rfft(b,n),n)[:len(a)+len(b)-1]
    t=np.arange(len(z))+1-len(a)
    start=np.maximum(t,0)
    end=np.minimum(t+len(a),len(b))
    e1=np.r_[0,np.cumsum(a*a)]
    e2=np.r_[0,np.cumsum(b*b)]
    v=z/np.sqrt((e1[end-t]-e1[start-t])*(e2[end]-e2[start])+1e-14)
    v[end-start<sr*10]=0
    i=int(np.argmax(np.abs(v)))
    return round(float(v[i]),6),float(t[i]/sr)
def energy(a):
    end=len(a)//800*800
    return 10*np.log10(1e-9+(a[:end].reshape(-1,800)**2).mean(1))
def pairs(a,b):
    length=min(len(a),len(b))
    x,y=energy(a),energy(b)
    r=min(len(x),len(y))
    return dict(corr0=corr(a[:length],b[:length]),peak=minmax(a,b),
                peak_reverse=minmax(a,b[::-1]),env_corr0=corr(x[:r],y[:r]))

def matches(a,b):
    # Moving centered, normalized correlation of a contained in b.
    m=len(a)
    a=a-a.mean()
    n=2**int(np.ceil(np.log2(m+len(b))))
    p=np.fft.irfft(np.fft.rfft(a[::-1],n)*np.fft.rfft(b,n),n)[m-1:len(b)]
    S=np.r_[0,np.cumsum(b)];Q=np.r_[0,np.cumsum(b*b)]
    q=(Q[m:]-Q[:-m])-(S[m:]-S[:-m])**2/m
    return p/np.sqrt((a@a)*np.maximum(q,m*1e-8))

def clipn(f):
    rb=subprocess.check_output([ff,'-v','error','-i',str(f),'-map','0:v:0','-c','copy','-f','framecrc','-']).decode()
    base=next(q for q in rb.splitlines() if q.startswith('#tb')).split()[-1]
    nu,de=map(int,base.split('/'))
    pts=[list(map(int,q.split(',')[2:4])) for q in rb.splitlines() if q and not q.startswith('#')]
    duration=(max(t+n for t,n in pts)-min(t for t,n in pts))*nu/de
    return dict(packets=len(pts),time_base=base,seconds=duration,fps=len(pts)/duration)

def print_match(a,t):
    y=a[round(t*sr):round((t+1.94)*sr)]
    record={}
    for name in ['first','end']:
        z=matches(y,aud[name])
        best=int(abs(z).argmax())
        high=np.flatnonzero(z>.9)
        groups=[g for g in np.split(high,np.flatnonzero(np.diff(high)>1)+1) if len(g)]
        peaks=[int(g[z[g].argmax()]) for g in groups]
        record[name]=dict(maximum_abs_corr=float(abs(z[best])),peak_seconds=float(best/sr),
                          hits=[dict(second=float(k/sr),correlation=float(z[k])) for k in peaks])
    return record
def shrink(path):
    raw=subprocess.check_output([ff,'-v','error','-i',str(path),'-vf','scale=80:45:flags=area','-fps_mode','passthrough',
                                 '-pix_fmt','gray','-f','rawvideo','-'])
    return np.frombuffer(raw,'uint8').reshape(-1,45,80)
def cuts(x):
    delta=np.abs(np.diff(x.astype('int16'),axis=0)).mean(axis=(1,2))
    loc=np.flatnonzero((delta>=12)&(delta>=np.r_[0,delta[:-1]])&(delta>=np.r_[delta[1:],0]))+1
    return loc

video={'first':root/'LXYMa45krME.tgcheck.mp4','end':root/'mPEs-TdmdQk.mp4'}

def main():
    data=dict(videos={},sound={},comparisons={},templates={})
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for k,path in video.items():
        v=data['videos'][k]=clipn(path)
        v.update(file=path.name,sha256=digest(path))
        v['changes_seconds']=(cuts(shrink(path))/v['fps']).round(5).tolist()
        data['sound'][k]=dict(file=sound[k].name,sha256=digest(sound[k]),seconds=len(aud[k])/sr)
    data['comparisons']['first_end']=pairs(aud['first'],aud['end'])
    for key,offset in [('no',15.2),('yes',44.82)]:
        data['templates'][key]=print_match(aud['first'],offset)
    events=sorted((r['second'],key) for key in data['templates'] for r in data['templates'][key]['first']['hits'])
    data['template_seconds']=1.94
    data['voice_order']=events
    data['yes_positions']=[i+1 for i,(_,k) in enumerate(events) if k=='yes']
    print(data['yes_positions'],data['comparisons'])
    (out/'sync.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
