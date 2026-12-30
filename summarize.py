"""Build the per-rank summary CSV and the vector figure for the research note."""
from pathlib import Path
import csv
import numpy as np
from scipy.special import gammaln
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
root=Path(__file__).resolve().parent
def summarize():
    rows=[]
    for n in (64,256,512):
        for beta in (1,2):
            a=np.load(root/f'draws_{n}_{beta}.npz')
            for k,p in zip(a['ks'],a['draws'].transpose(1,0,2)):
                l=len(p)
                row={'ensemble':('GOE','GUE')[beta-1],'n':n,'k':k,'samples':l,'sqrt_k_n':np.sqrt(k/n)}
                for j,field in enumerate(a['fields']):
                    if j==4:continue
                    for frac,est in zip([10,50,90],np.quantile(p[:,j],[.1,.5,.9])):
                        row[f'{field}_p{frac}']=est
                for j,col in ((0,'ratio'),(4,'vector_over_sqrt_n'),(6,'inverse_stable_rank')):
                    x=p[:,j]
                    row[col+'_mean']=x.mean()
                    row[col+'_se']=x.std(ddof=1)/np.sqrt(l) if np.isfinite(x).all() else ''
                row['ratio_rms']=np.sqrt((p[:,0]**2).mean())
                row['ratio_mean_scaled']=p[:,0].mean()*np.sqrt(n/k)
                row['naive_vector_over_sqrt_n_mean']=np.inf if beta*k==1 else (a['draws'][:,-1,4].mean()*np.exp(
                    gammaln((beta*k-1)/2)+gammaln(beta*n/2)-gammaln(beta*k/2)-gammaln((beta*n-1)/2)))
                rows.append(row)
    with open(root/'summary.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return rows

def figure(rows):
    c=canvas.Canvas(str(root/'concentration.pdf'),pagesize=(486,208))
    c.setTitle('Concentration of the projected inverse norm')
    ink='#172D43'; muted='#485F70'; gray='#D7E2E8'
    colors=['#006D70','#B84820']
    def txt(x,y,s,sz=9,col=ink,bold=False,align='left'):
        c.setFillColor(HexColor(col)); c.setFont('Helvetica-Bold' if bold else 'Helvetica',sz)
        getattr(c,{'left':'drawString','center':'drawCentredString','right':'drawRightString'}[align])(x,y,s)
    def seg(x,y,xx,yy,color,width):
        c.setLineWidth(width); c.setStrokeColor(HexColor(color)); c.line(x,y,xx,yy)
    def Y(q):return 34+q*67
    for j,name in enumerate(['GOE','GUE']):
        left=30+249*j
        right=left+202
        data=[r for r in rows if r['n']==256 and r['ensemble']==name and r['k']<256]
        txt(left,191,name,11,colors[j],True)
        txt(right,191,'real' if j==0 else 'complex',9,muted,False,'right')
        for level in (0,.5,1,1.5,2):
            txt(left-6,Y(level)-3,f'{level:.1f}',8.8,muted,False,'right')
            seg(left,Y(level),right,Y(level),gray if level!=1 else '#7F939F',.6 if level!=1 else 1.1)
        for i,r in enumerate(data):
            x=left+10+i*(right-left-20)/6
            yl,ym,yh=[Y(r['ratio_p'+q]/r['sqrt_k_n']) for q in ('10','50','90')]
            seg(x,yl,x,yh,colors[j],1.55)
            for yy in (yl,yh):seg(x-3,yy,x+3,yy,colors[j],1.25)
            c.setFillColor(HexColor(colors[j])); c.circle(x,ym,3.2,fill=1,stroke=0)
            txt(x,19,str(r['k']),9,ink,False,'center')
        txt((left+right)/2,3,'Projection rank',9,muted,False,'center')
    c.showPage();c.save()
if __name__=='__main__':
    figure(summarize())
