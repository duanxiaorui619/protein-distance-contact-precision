"""Draw the figures from the supplied display tables. No external fonts or images are required."""
from pathlib import Path
import csv, io
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon,Rectangle
from matplotlib.text import Text
from PIL import Image

INK='#182D40'
STEEL='#516778'
MID='#8A9DA8'
PALE='#DEE6EA'
LIGHT='#F3F6F8'
TRUE='#006D67'
CONST='#A44A22'
OLD='#374D70'
SHADE='#E4F3F0'
sizes=('archive','n1024','n4096')
archs=('pairtrack','base','cnn')
alabel=('Pair-track','Base','CNN')
color=dict(archive=OLD,n1024=CONST,n4096=TRUE,fullAA=TRUE,constant=CONST)
marker=dict(archive='D',n1024='s',n4096='o',fullAA='o',constant='s')
lname=dict(archive='Archived 1,024',n1024='New 1,024',n4096='New 4,096',fullAA='Sequence',constant='Constant')
style={'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9.3,'axes.labelsize':8.5,
       'xtick.labelsize':7.8,'ytick.labelsize':7.8,'text.color':INK,'axes.labelcolor':INK,
       'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':MID,'axes.linewidth':.6,
       'axes.spines.right':False,'axes.spines.top':False,'axes.unicode_minus':True,'lines.solid_capstyle':'round',
       'legend.frameon':False,'legend.fontsize':8.3,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.width':.55,'ytick.major.width':.55}

def data(home,name):
    with (home/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def layer(table,**keys):
    return [row for row in table if all(row[k]==str(v) for k,v in keys.items())]

def one(table,**keys):
    row,=layer(table,**keys)
    return row

def axis(a,grid='x'):
    a.set_axisbelow(True)
    a.grid(axis=grid,color=PALE,linewidth=.55)
    a.tick_params(pad=2.6)

def title(fig,x,y,text,fs=9.2,anch='left',weight='bold',c=INK):
    return fig.text(x,y,text,size=fs,ha=anch,va='center',weight=weight,color=c)

def simple(a,xs,ys,c,m,ls='-',z=4,ms=3.1):
    a.plot(xs,ys,linestyle=ls,color=c,lw=1.15,marker=m,markersize=ms,zorder=z)

def interval(a,mean,left,right,y,c,mark,open=False):
    a.hlines(y,left,right,color=c,lw=1.15,zorder=4)
    a.vlines([left,right],y-.095,y+.095,color=c,lw=.85,zorder=4)
    a.plot(mean,y,marker=mark,color=c,lw=0,ms=4.6,markerfacecolor='white' if open else c,markeredgewidth=.95,zorder=5)

def key(fig,labels,y=.965,center=.50):
    runs=[Line2D([0],[0],color=color[t],lw=1.25,marker=marker[t],markersize=4,
                 ls='--' if t in ('n1024','constant') else '-') for t in labels]
    fig.legend(runs,[lname[t] for t in labels],loc='center',bbox_to_anchor=(center,y),ncol=len(labels),
               borderaxespad=0,handlelength=2.,handletextpad=.55,columnspacing=1.65)

def signed(v,n=2):
    if abs(v)<.5*10**(-n):return '0'
    return ('%+.*f'%(n,v)).replace('-','−')

def ticks(a,axisname='x',n=5):
    obj=a.xaxis if axisname=='x' else a.yaxis
    obj.set_major_locator(ticker.MaxNLocator(nbins=n,min_n_ticks=3))

def save(fig,out,dpi):
    if out.exists():raise FileExistsError(out)
    fig.set_dpi(dpi)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    width,height=fig.canvas.get_width_height()
    outside=set()
    for a in fig.axes:
        for s in (a.xaxis,a.yaxis):
            u,v=sorted(s.get_view_interval())
            for t in s.get_major_ticks():
                if t.get_loc()<u-1.e-10 or t.get_loc()>v+1.e-10:
                    outside.update([t.label1,t.label2])
    for item in fig.findobj(Text):
        if item in outside:continue
        if not item.get_visible() or not item.get_text():continue
        if item.axes and not item.axes.get_visible():continue
        x,y,w,h=item.get_window_extent(renderer).bounds
        if min(x,y,width-x-w,height-y-h)<-.02*dpi:
            raise ValueError((out.name,item.get_text(),x,y,w,h,width,height))
    image=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3])
    image.save(out,format='PNG',dpi=(dpi,dpi),compress_level=7)
    plt.close(fig)
    print(out.name,width,height,flush=True)

def fig1(home):
    data0=data(home,'epoch40')
    fig=plt.figure(figsize=(6.54,3.98))
    lower,high=.166,.861
    def loc(y):
        return high-(y+.55)*(high-lower)/10.1
    for j,(a,desc) in enumerate(zip(archs,alabel)):
        title(fig,.012,loc(j*3.5+1),desc,8.55)
        for k,cat in enumerate(sizes):
            y=loc(j*3.5+k)
            title(fig,.301,y,lname[cat],7.75,'right','normal',color[cat])
    for m,x,symbol,headline,units in [('A',.331,'A','Distance loss','Constant − sequence (nats)'),
                                ('B',.684,'B','Precision at L/5','Sequence − constant (pp)')]:
        a=fig.add_axes([x,lower,.295,high-lower])
        a.set_ylim(9.55,-.55)
        a.set_yticks([])
        a.spines['left'].set_visible(False)
        axis(a)
        title(fig,x-.005,.954,symbol,11)
        title(fig,x+.149,.954,headline,9.15,'center')
        a.axvline(0,color=INK,lw=.8,zorder=3)
        ext=[0.]
        for j,arch in enumerate(archs):
            if j==1:a.axhspan(2.83,6.12,color=LIGHT,lw=0,zorder=0)
            for k,cat in enumerate(sizes):
                t=one(data0,architecture=arch,origin=cat)
                center,lo,hi=(float(t[m+n]) for n in ('','_low','_high'))
                interval(a,center,lo,hi,j*3.5+k,color[cat],marker[cat])
                ext.extend([lo,hi])
        span=max(ext)-min(ext)
        a.set_xlim(min(ext)-.085*span,max(ext)+.085*span)
        ticks(a,n=4)
        a.set_xlabel(units,labelpad=4)
        title(fig,x,.901,'Favors constant',6.75,'left','normal',STEEL)
        title(fig,x+.295,.901,'Favors sequence',6.75,'right','normal',STEEL)
    return fig

def fig2(home):
    vals=data(home,'curves')
    f=plt.figure(figsize=(6.54,4.36))
    key(f,('n1024','n4096'),.963)
    for i,(m,label) in enumerate([('A','A (nats)'),('B','B (pp)')]):
        y=.53 if i==0 else .122
        r=[t for t in vals if t['origin']!='archive' and t['visit']!='selected']
        ext=np.array([0.]+[float(t[m+s]) for t in r for s in ('_lo','_hi')])
        gap=np.ptp(ext)*.09
        for j,(ar,name) in enumerate(zip(archs,alabel)):
            x=.106+.303*j
            a=f.add_axes((x,y,.266,.303))
            axis(a,'y')
            a.set_ylim(min(ext)-gap,max(ext)+gap)
            a.axhline(0,lw=.65,color=INK)
            a.set_xlim(2.5,42.5)
            a.set_xticks([5,10,20,30,40])
            ticks(a,'y',4)
            if not j:a.set_ylabel(label,labelpad=1.)
            else:a.tick_params(labelleft=False)
            if i==0:
                title(f,x+.133,.882,name,9.2,'center')
            for cat in ('n1024','n4096'):
                panel=sorted(layer(r,architecture=ar,origin=cat),key=lambda q:int(q['visit']))
                time=[int(q['visit']) for q in panel]
                mid,lo,hi=[[float(q[m+k]) for q in panel] for k in ('','_lo','_hi')]
                a.fill_between(time,lo,hi,color=color[cat],alpha=.14,linewidth=0,zorder=2)
                simple(a,time,mid,color[cat],marker[cat],ls='--' if cat=='n1024' else '-')
                for idx,t in enumerate(time):
                    if int(panel[idx]['updates'])==10240:
                        a.scatter(t,mid[idx],facecolor='none',edgecolor=INK,linewidth=.9,s=62,zorder=6)
    title(f,.539,.021,'Training epoch',8.5,'center','normal')
    return f

def fig3(home):
    means=data(home,'chains')
    comp=layer(data(home,'losses'),origin='archive',architecture='pairtrack',visit='40')
    f=plt.figure(figsize=(6.54,3.32))
    title(f,.016,.952,'A',11)
    title(f,.098,.952,'Differences by chain',9.25)
    title(f,.517,.952,'B',11)
    title(f,.581,.952,'Contributions to A',9.25)
    a=f.add_axes((.098,.176,.351,.678))
    x,y=[np.array([float(q[name]) for q in means]) for name in ('A','B')]
    assert len(x)==299
    others=(x<0)&(y>0)
    allcolors=np.where(others,TRUE,np.where((x>0)&(y<0),CONST,STEEL))
    axis(a,'both')
    a.axvline(0,color=INK,lw=.7)
    a.axhline(0,color=INK,lw=.7)
    a.scatter(x,y,c=allcolors,s=10,alpha=.72,edgecolors='none',zorder=3)
    a.margins(.115,.15)
    u=a.get_xlim();v=a.get_ylim()
    for t,h,vert in zip(means,x,y):
        if not t['mark']:continue
        letter='1' if 'typical' in t['mark'] else ('2' if 'opposite' in t['mark'] else '3')
        a.scatter(h,vert,s=43,facecolors='none',edgecolors=INK,lw=.85,zorder=4)
        dx=-10 if (u[1]-h)<.18*(u[1]-u[0]) else 10
        dy=-8 if (v[1]-vert)<.20*(v[1]-v[0]) else 8
        a.annotate(letter,(h,vert),xytext=(dx,dy),textcoords='offset points',fontsize=7.6,weight='bold',
                   ha='center',va='center',bbox=dict(boxstyle='circle,pad=.12',fc='white',ec='none'),zorder=5)
    ticks(a,n=4);ticks(a,'y',5)
    a.set_xlabel('A (nats)',labelpad=3)
    a.set_ylabel('B (pp)',labelpad=1)
    b=f.add_axes((.726,.176,.243,.678))
    rows=[('delta_binary','Binary loss'),('delta_within','Within group'),
          ('delta_contact_distance_part','Contacts'),('delta_other_distance_part','Noncontacts'),
          ('union_distance_part','List union'),('rest_distance_part','Other pairs')]
    b.spines['left'].set_visible(False)
    b.set_yticks([]);axis(b)
    b.set_ylim(6.8,-.8)
    b.axvline(0,color=INK,lw=.7,zorder=3)
    span=[0.]
    for i,(name,label) in enumerate(rows):
        r=one(comp,part=name)
        y=i+i//2*.52
        if i in (2,4):b.axhline(y-.76,lw=.5,color=PALE)
        v,l,h=(float(r[k]) for k in ('estimate','low','high'))
        span.extend([l,h])
        interval(b,v,l,h,y,OLD,'s' if i%2 else 'o')
        title(f,.708,.854-.678*(y+.8)/7.6,label,7.7,'right','normal')
    b.set_xlim(min(span)-np.ptp(span)*.125,max(span)+np.ptp(span)*.125)
    ticks(b,n=3)
    b.set_xlabel('Contribution (nats)',labelpad=3.)
    return f

def fig4(home):
    info=data(home,'examples')
    facts=data(home,'illustrated_contacts')
    ranks=data(home,'illustrated_rankings')
    f=plt.figure(figsize=(6.54,3.89))
    area=6.54*.267/3.89
    symbols=[Line2D([0],[0],marker='o',color=MID,lw=0,ms=3.3),
             Line2D([0],[0],marker='o',color=TRUE,lw=0,ms=4.2),
             Line2D([0],[0],marker='x',color=CONST,lw=0,ms=4.2)]
    f.legend(symbols,['Reference contact','List hit','List miss'],loc='center',bbox_to_anchor=(.5,.956),
             ncol=3,columnspacing=1.45,handlelength=1,handletextpad=.45)
    title(f,.5,.885,'Upper left   sequence        ·        Lower right   constant',8.2,'center','normal',STEEL)
    for number,v in enumerate(info,1):
        sid=v['sample_id']
        role=v['role']
        lbl={'typical':'Typical','opposite':'Opposite','same':'Same direction'}.get(role,'Near zero')
        L=int(v['length'])
        x=.052+(number-1)*.331
        cx=x+.1335
        title(f,cx,.807,'%d   %s'%(number,lbl),9.,'center')
        title(f,cx,.748,'%s  ·  chain %s'%(v['pdb'],v['chain']),8.6,'center','normal',STEEL)
        ax=f.add_axes([x,.218,.267,area])
        pad=L*.021
        ax.set_ylim(1-pad,L+pad)
        ax.set_xlim(1-pad,L+pad)
        ax.set_aspect('equal')
        ax.spines[:].set_visible(True)
        for side in ax.spines.values():side.set_color('#B3C1C9')
        for side in ('x','y'):
            getattr(ax,'set_'+side+'ticks')([1,L//2,L])
        ax.tick_params(labelsize=7.1,pad=1.9,length=2)
        ax.fill_between([1-pad,L+pad],[1-pad-24,L+pad-24],[25-pad,L+pad+24],color=LIGHT,linewidth=0)
        ax.plot([1,L],[1,L],lw=.5,color=MID)
        g=layer(facts,sample_id=sid)
        yy=layer(ranks,sample_id=sid)
        i=[int(r['i']) for r in g]
        j=[int(r['j']) for r in g]
        ax.scatter(i+j,j+i,s=4.8,color='#A7BAC5',edgecolors='none')
        for m,coord in [('share_full',('i','j')),('share_constant',('j','i'))]:
            for yes in ('0','1'):
                use=[r for r in yy if float(r[m])>0 and r['contact']==yes]
                xx=[float(r[coord[0]]) for r in use]
                yy0=[float(r[coord[1]]) for r in use]
                if yes=='1':ax.scatter(xx,yy0,marker='o',s=15,c=TRUE,edgecolors='white',lw=.4,zorder=4)
                else:ax.scatter(xx,yy0,marker='x',s=11,c=CONST,lw=.8,zorder=3)
        title(f,cx,.10,'Hits  %g vs %g  of %s'%(float(v['map_hits_fullAA']),float(v['map_hits_constant']),v['slots']),8.1,'center')
        title(f,cx,.039,'Mean B  %s pp'%signed(float(v['mean_B']),1),7.9,'center','normal',STEEL)
    return f

def figS1(root):
    flow=data(root/'screen','flow')
    assert int(flow[-3]['n'])==299 and int(flow[-2]['n'])==116
    def n(index):return '{:,}'.format(int(flow[index]['n']))
    f=plt.figure(figsize=(6.54,4.46))
    a=f.add_axes((0,0,1,1))
    a.set_xlim(0,1);a.set_ylim(0,1);a.axis('off')
    title(f,.017,.961,'Selection of the evaluation chains',10.2)
    title(f,.56,.961,'Exclusions and changes of unit',9.2,'left','normal',STEEL)
    rows=[
        (n(0),'catalog chains',n(1)+' entries outside the entry and exact-sequence exclusions'),
        (n(2),'different sequences',n(3)+' in protected sequence components'),
        (n(4),'sequences retained',n(5)+' entry and sequence combinations'),
        (n(10),'ordered entities',n(6)+' inconsistent, '+n(7)+' low complexity, '+n(8)+' shared labels, '+n(9)+' fragment matches'),
        (n(13),'reviewed entities',n(12)+' entries reviewed, '+n(14)+' entities beyond the stopping batch'),
        (n(19),'eligible entities',n(15)+' nonstandard, '+n(16)+' coordinate or chain failures, '+n(17)+' local, '+n(18)+' linked exclusions'),
        (n(20),'connected groups',n(21)+' above target. '+n(22)+' groups initially reserved.'),
        (n(24),'evaluation chains',n(23)+' removed before scoring. '+n(25)+' with Pfam or CATH.')]
    import textwrap
    for i,(number,desc,block) in enumerate(rows):
        y=.866-i*.113
        col=TRUE if i==len(rows)-1 else INK
        a.add_patch(Rectangle((.013,y-.041),.473,.082,fc=SHADE if i==7 else LIGHT,lw=0))
        title(f,.134,y,number,10.2,'right','bold',col)
        title(f,.153,y,desc,8.3,'left','normal',col)
        a.plot([.49,.538],[y,y],lw=.65,color=MID)
        title(f,.556,y,textwrap.fill(block,45),7.85,'left','normal',INK)
        if i<7:
            a.annotate('',(.249,y-.072),(.249,y-.041),arrowprops=dict(arrowstyle='-|>',lw=.8,color=MID,shrinkA=0,shrinkB=0,mutation_scale=7))
    return f

def figS2(home):
    vals=data(home,'fitting')
    f=plt.figure(figsize=(6.54,6.39))
    key(f,('fullAA','constant'),.971)
    for j,name in enumerate(alabel):
        title(f,.276+j*.289,.917,name,9.2,'center')
    for row,(measure,group) in enumerate([('train','n1024'),('train','n4096'),('dev','n1024'),('dev','n4096')]):
        y=.727-.211*row
        for j,arch in enumerate(archs):
            x=.151+j*.289
            ax=f.add_axes((x,y,.25,.157))
            q=[d for d in vals if d['architecture']==arch and d[measure]!='']
            limits=np.array([float(u[measure+s]) for u in q for s in ('_low','_high')])
            margin=.05*np.ptp(limits)+.005
            ax.set_ylim(limits.min()-margin,limits.max()+margin)
            axis(ax,'y')
            ax.set_xlim(0,41)
            ax.set_xticks([5,10,20,30,40])
            ticks(ax,'y',3)
            ax.tick_params(labelsize=7.4)
            if j==0:
                desc='Training' if measure=='train' else 'Development'
                ax.set_ylabel(desc+'\n'+lname[group][4:],labelpad=5,fontsize=8)
            for m in ('fullAA','constant'):
                rr=sorted(layer(q,mode=m,origin=group),key=lambda v:int(v['epoch']))
                time=[int(v['epoch']) for v in rr]
                mid,lo,hi=[[float(w[measure+k]) for w in rr] for k in ('','_low','_high')]
                ax.fill_between(time,lo,hi,lw=0,color=color[m],alpha=.14)
                simple(ax,time,mid,color[m],marker[m] if measure=='dev' else '',ls='--' if m=='constant' else '-',ms=2.5)
    title(f,.55,.026,'Training epoch',8.5,'center','normal')
    return f

def figS3(home):
    vals=layer(data(home,'reliability'),visit='40')
    f=plt.figure(figsize=(6.54,5.98))
    key(f,('fullAA','constant'),.972)
    for j,name in enumerate(alabel):
        title(f,.26+j*.278,.921,name,9.2,'center')
    for i,cat in enumerate(sizes):
        bottom=.644-.274*i
        for j,arch in enumerate(archs):
            x=.148+j*.278
            a=f.add_axes([x,bottom,.224,.224*6.54/5.98])
            a.set_xlim(-.03,1.03);a.set_ylim(-.03,1.03)
            a.set_xticks([0,.5,1.]);a.set_yticks([0,.5,1.])
            if i<2:a.tick_params(labelbottom=False)
            if j>0:a.tick_params(labelleft=False)
            axis(a,'both')
            a.plot([0,1],[0,1],ls=':',lw=1.1,color=STEEL)
            if j==0:a.set_ylabel(lname[cat],fontsize=8.1,labelpad=3)
            for mode in ('fullAA','constant'):
                sub=layer(vals,architecture=arch,origin=cat,mode=mode)
                u,t,q=[[float(w[k]) for w in sub] for k in ('score','observed','mean_pairs')]
                a.scatter(u,t,s=9+5*np.log10(np.maximum(q,1)),c=color[mode],edgecolors='white',lw=.42,
                          marker=marker[mode],alpha=.88,zorder=2)
    title(f,.536,.019,'Mean predicted contact probability',8.4,'center','normal')
    f.text(.014,.509,'Observed proportion',ha='center',va='center',size=8.4,rotation=90)
    return f

FIGURES={'Figure_1':fig1,'Figure_2':fig2,'Figure_3':fig3,'Figure_4':fig4,'Figure_S1':figS1,'Figure_S2':figS2,'Figure_S3':figS3}
def render(root,source,out,dpi=600):
    out.mkdir(exist_ok=False,parents=True)
    with mpl.rc_context(style):
        for name,factory in FIGURES.items():
            save(factory(root if name=='Figure_S1' else source),out/(name+'.png'),dpi)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for n in ('root','source','output'):p.add_argument(n,type=Path)
    p.add_argument('--dpi',type=int,default=600)
    a=p.parse_args()
    render(a.root,a.source,a.output,a.dpi)