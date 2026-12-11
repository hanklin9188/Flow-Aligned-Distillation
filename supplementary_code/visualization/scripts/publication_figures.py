"""Publication-size FAD figures from unchanged archived data; no model execution.

Run with --output DIR to render three genuinely different candidates per main
experimental figure. The preserved heatmap field is never decoded into costs.
"""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data';FIG=ROOT/'figures';W=6.55
INK='#202A35';GRAY='#7A808A';LIGHT='#E1E7ED';FAD='#0077BB';ISO='#228833'
COLORS=[GRAY,'#CC6677','#AA4499','#44AABB',ISO,FAD]
MARKERS=['o','s','^','v','D','o']
GROUPS=['#00A5A0','#E3B21A']
NAMES=['CE only','Logit KL','Hidden-state MSE','Ambient update MSE','Projected isotropic','FAD']
SHORT=['CE','KL','Hidden','Ambient','Isotropic','FAD']
plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.serif':['Times'],
    'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8.5,
    'legend.fontsize':8,'axes.linewidth':.65,'xtick.major.width':.65,'ytick.major.width':.65,
    'xtick.major.size':2.7,'ytick.major.size':2.7,'lines.linewidth':1.1,
    'axes.edgecolor':'#737E89','axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
    'text.color':INK,'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
RESULTS=json.loads((DATA/'verified_results.json').read_text(encoding='utf8'))['results']
OBJECTIVES=np.asarray([r[1:] for r in RESULTS['objectives']['rows']],dtype=float)

def export(fig,out,name,record):
    assert abs(fig.get_figwidth()-W)<1e-8
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer();bounds=fig.bbox
    overflow=[]
    for artist in fig.findobj(match=matplotlib.text.Text):
        if not artist.get_visible() or not artist.get_text():continue
        box=artist.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > bounds.width+1 or box.y1 > bounds.height+1:
            overflow.append(artist.get_text())
    fig.savefig(out/(name+'.pdf'),metadata={'Title':name,'Author':'','Creator':'FAD scientific visualization'})
    fig.savefig(out/(name+'.png'),dpi=200)
    fig.savefig(out/(name+'-print.png'),dpi=96)
    plt.close(fig)
    record.update(figure=name,width_inches=W,height_inches=float(fig.get_figheight()),text_outside_canvas=overflow,
                  uncertainty=('Mean +/- one sample SD (n=3)' if name.startswith('objectives') else
                               'Descriptive teacher-scale field; no statistical interval' if name.startswith('scale_') else
                               'Single run; no uncertainty interval estimated'),
                  data_source=('Preserved original graphical field and scale' if name.startswith('scale_') else
                               'Original graphical bar geometry, not inferred raw values' if name=='diagnostics_full' else
                               'verified_results.json; preserved original graphical field for structural heatmap'))
    (out/(name+'.json')).write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')

def panel(fig,x,y,letter,title):
    fig.text(x,y,r'\textbf{('+letter+r')} '+title,ha='left',va='top',fontsize=9.4)

def grid(ax,axis='x'):
    ax.grid(axis=axis,color=LIGHT,lw=.65,zorder=0)
    ax.set_axisbelow(True);ax.tick_params(axis='y',length=0)

def objective_axes(ax,col,labels=True):
    ax.set_ylim(-.6,5.6)
    ax.set_yticks(np.arange(6),list(reversed(NAMES)) if labels else [])
    limits=(84,86) if col==0 else (26,57)
    ticks=[84,85,86] if col==0 else [30,40,50]
    ax.set_xlim(*limits);ax.set_xticks(ticks)
    ax.spines['left'].set_visible(False);grid(ax)

def objective_points(ax,col,colors=True):
    for i in range(6):
        c=COLORS[i] if colors else (FAD if i==5 else GRAY)
        ax.errorbar(OBJECTIVES[i,col],5-i,xerr=OBJECTIVES[i,col+1],fmt=MARKERS[i],
                    color=c,ecolor=c,ms=4.2 if i!=5 else 5,elinewidth=.95,
                    capsize=2.2,capthick=.8,zorder=3)

def objectives_a(out):
    fig=plt.figure(figsize=(W,2.05))
    for j,(col,title) in enumerate([(0,'Commonsense (\\%)'),(2,'MMLU 0-shot (\\%)'),(4,'MMLU 5-shot (\\%)')]):
        x=.245+j*.25;ax=fig.add_axes([x,.18,.215,.60]);objective_axes(ax,col,j==0);objective_points(ax,col)
        panel(fig,x,.985,chr(97+j),title)
        text=['Mean range: 0.33 pp','FAD vs. isotropic: +2.53 pp','Range: 18.01 pp; FAD +3.49 pp'][j]
        fig.text(x,.85,text,fontsize=8.0,color=FAD if j else INK)
    fig.text(.98,.025,r'Points: mean; bars: $\pm$1 sample SD over 3 training seeds',ha='right',fontsize=8)
    export(fig,out,'objectives-A',{'encoding':'Three aligned uncertainty-aware dot plots','values':OBJECTIVES.tolist(),
                                 'mean_ranges':[.33,14.18,18.01],'FAD_minus_isotropic':[2.53,3.49]})

def objectives_b(out):
    fig=plt.figure(figsize=(W,2.05));bottom=.17;height=.575
    label_ax=fig.add_axes([.005,bottom,.22,height]);label_ax.set_xlim(0,1);label_ax.set_ylim(-.6,5.6);label_ax.axis('off')
    for i,name in enumerate(NAMES):
        label_ax.text(.98,5-i,r'\textbf{FAD}' if i==5 else name,ha='right',va='center',fontsize=8.7,color=FAD if i==5 else INK)
    for j,(col,title) in enumerate([(0,'Commonsense (\\%)'),(2,'MMLU 0-shot (\\%)'),(4,'MMLU 5-shot (\\%)')]):
        left=.25+j*.24;ax=fig.add_axes([left,bottom,.14,height]);objective_axes(ax,col,False);objective_points(ax,col,True)
        ax.spines['left'].set_visible(False)
        nums=fig.add_axes([left+.15,bottom,.085,height]);nums.set_ylim(-.6,5.6);nums.set_xlim(0,1);nums.axis('off')
        for i in range(6):
            value=rf'${OBJECTIVES[i,col]:.2f}\!\pm\!{OBJECTIVES[i,col+1]:.2f}$'
            if i==5:value=rf'$\mathbf{{{OBJECTIVES[i,col]:.2f}\!\pm\!{OBJECTIVES[i,col+1]:.2f}}}$'
            nums.text(0,5-i,value,ha='left',va='center',fontsize=7.9,color=FAD if i==5 else ISO if i==4 else INK)
        panel(fig,left,.985,chr(97+j),title)
        if j==0:
            fig.text(left,.85,r'Mean range: \textbf{0.33 pp}',fontsize=8.4)
        elif j==1:
            fig.text(left,.85,r'FAD--isotropic: \textbf{+2.53 pp}',fontsize=8.1,color=FAD)
        else:
            fig.text(left,.875,r'Mean range: \textbf{18.01 pp}',fontsize=8.4)
            fig.text(left,.805,r'FAD--isotropic: \textbf{+3.49 pp}',fontsize=8.1,color=FAD)
    fig.text(.005,.033,r'Accuracy; panel scales differ',fontsize=8)
    fig.text(.99,.033,r'Mean $\pm$ sample SD; $n=3$',fontsize=8,ha='right')
    export(fig,out,'objectives-B',{'encoding':'Aligned dot-interval table with exact mean/SD and explicit mean comparisons',
                                  'values':OBJECTIVES.tolist(),'mean_ranges':[.33,14.18,18.01],'FAD_minus_isotropic':[2.53,3.49]})

def objectives_c(out):
    fig=plt.figure(figsize=(W,2.05))
    ax=fig.add_axes([.235,.22,.22,.60]);objective_axes(ax,0,True);objective_points(ax,0)
    panel(fig,.235,.98,'a','Commonsense (\\%)')
    fig.text(.235,.865,r'Mean range: \textbf{0.33 pp}',fontsize=8.3)
    plane=fig.add_axes([.60,.22,.365,.60]);grid(plane,'both')
    offsets=[(2,-12),(-13,10),(-18,6),(-34,-12),(7,-8),(0,9)]
    for i in range(6):
        plane.errorbar(OBJECTIVES[i,2],OBJECTIVES[i,4],xerr=OBJECTIVES[i,3],yerr=OBJECTIVES[i,5],fmt=MARKERS[i],
                       color=COLORS[i],ms=4.5,capsize=2,elinewidth=.85,zorder=3)
        plane.annotate(SHORT[i],(OBJECTIVES[i,2],OBJECTIVES[i,4]),xytext=offsets[i],textcoords='offset points',fontsize=8,color=COLORS[i])
    plane.set_xlim(26,56);plane.set_ylim(27,58);plane.set_xticks([30,40,50]);plane.set_yticks([30,40,50])
    plane.set_xlabel('MMLU zero-shot (\\%)',labelpad=2);plane.set_ylabel('MMLU five-shot (\\%)',labelpad=2)
    panel(fig,.60,.98,'b','Cross-task recovery')
    fig.text(.60,.865,r'5-shot range: 18.01 pp; FAD gain: +2.53 / +3.49 pp',fontsize=7.7,color=FAD)
    fig.text(.015,.025,r'Bars: $\pm$1 sample SD; six objectives; no significance claim',fontsize=8)
    export(fig,out,'objectives-C',{'encoding':'Commonsense dot plot plus 0/5-shot outcome plane with two-dimensional SD',
                                  'values':OBJECTIVES.tolist(),'mean_ranges':[.33,14.18,18.01],'FAD_minus_isotropic':[2.53,3.49]})

def heatmap(fig,rect,bar_rect,groups=True):
    ax=fig.add_axes(rect);image=np.asarray(Image.open(FIG/'replacement_source_matrix.png').convert('RGB'))
    meta=json.loads((DATA/'replacement_graphic_manifest.json').read_text(encoding='utf8'))
    assert hashlib.sha256(image.tobytes()).hexdigest()==meta['image_rgb_sha256']
    ax.imshow(image,extent=(-.5,27.5,27.5,-.5),interpolation='nearest')
    ax.set_xticks([0,8,16,27]);ax.set_yticks([0,8,16,27]);ax.set_xlabel('Target layer',labelpad=2);ax.set_ylabel('Source layer',labelpad=2)
    ax.tick_params(length=2,labelsize=8);ax.spines[['top','right']].set_visible(True)
    if groups:
        for start,size,color in [(16,3,GROUPS[0]),(19,8,GROUPS[1])]:
            ax.add_patch(Rectangle((start-.5,start-.5),size,size,fill=False,edgecolor=color,lw=1.35,zorder=4))
    cb=fig.add_axes(bar_rect);bar=np.asarray(Image.open(FIG/'replacement_source_colorbar.png').convert('RGB'))
    source_rect=meta['colorbar_source_rect'];cb.imshow(bar,extent=(0,1,source_rect[3],source_rect[1]),aspect='auto',interpolation='nearest')
    cb.set_xticks([]);cb.set_yticks([x['source_pdf_y'] for x in meta['colorbar_ticks']],[str(x['value']) for x in meta['colorbar_ticks']])
    cb.yaxis.tick_right();cb.tick_params(labelsize=7.5,length=2);cb.spines[:].set_visible(False)
    return ax,cb

def sharing_policy(fig,rect,mode='points',deltas=False):
    ax=fig.add_axes(rect);rows=RESULTS['assignment']['rows'];ys=np.arange(5)[::-1]
    ax.set_ylim(-.6,4.6);ax.set_xlim(60,92);ax.set_xticks([60,70,80,90]);grid(ax)
    ax.set_yticks(ys,[r[0].replace(' CL',' complete-link') for r in rows],fontsize=8.3)
    ax.spines['left'].set_visible(False);ax.set_xlabel('Commonsense accuracy (\\%)',labelpad=3)
    for i,(y,row) in enumerate(zip(ys,rows)):
        c=FAD if i==0 else GRAY
        if mode=='bars':ax.barh(y,row[1]-60,left=60,height=.42,color=c,alpha=.9,zorder=2)
        else:ax.plot(row[1],y,'o' if i==0 else 's',color=c,ms=5 if i==0 else 3.8,zorder=3)
        ax.text(row[1]+.7,y,f'{row[1]:.2f}',va='center',fontsize=8.3,color=c)
    if deltas:
        ax.axvline(rows[0][1],color=FAD,lw=.7,ls=(0,(2,2)),alpha=.6,zorder=0)
    return ax

def structural_a(out):
    fig=plt.figure(figsize=(W,2.10));heatmap(fig,[.065,.24,.235,.65],[.31,.24,.012,.65])
    sharing_policy(fig,[.665,.24,.315,.65])
    panel(fig,.04,.98,'a','Bidirectional replacement costs');panel(fig,.57,.98,'b','Sharing policy, $K=19$')
    fig.text(.03,.025,r'Groups: 16--18 ($m=3$); 19--26 ($m=8$)',fontsize=8)
    fig.text(.99,.025,'Single-run assignment control',ha='right',fontsize=8)
    export(fig,out,'structural-A',{'encoding':'Canonical heatmap and labeled policy point comparison','assignment':RESULTS['assignment']['rows'],
                                  'groups':[[16,17,18],list(range(19,27))],'matrix_colors_and_scale_unchanged':True})

def structural_b(out):
    fig=plt.figure(figsize=(W,2.10));heatmap(fig,[.06,.24,.235,.65],[.305,.24,.012,.65])
    ax=sharing_policy(fig,[.665,.24,.315,.65],deltas=True)
    panel(fig,.035,.98,'a','Functional replacement');panel(fig,.57,.98,'b','Fixed-bank allocation control')
    fig.text(.38,.81,'Cost',fontsize=8,rotation=90)
    fig.text(.35,.60,r'$m=3$',color=GROUPS[0],fontsize=9)
    fig.text(.35,.49,'16--18',fontsize=8)
    fig.text(.35,.34,r'$m=8$',color='#A88100',fontsize=9)
    fig.text(.35,.23,'19--26',fontsize=8)
    fig.text(.03,.025,'Zero-based layer indices; original cost scale',fontsize=8)
    fig.text(.99,.025,r'$K=19$ throughout; single-run results',ha='right',fontsize=8)
    export(fig,out,'structural-B',{'encoding':'Heatmap with group rail; aligned policy scores and selected-policy reference',
                                  'assignment':RESULTS['assignment']['rows'],'groups':[[16,17,18],list(range(19,27))],
                                  'matrix_colors_and_scale_unchanged':True})

def structural_c(out):
    fig=plt.figure(figsize=(W,2.10));heatmap(fig,[.06,.32,.215,.57],[.285,.32,.012,.57])
    sharing_policy(fig,[.665,.24,.315,.65],deltas=True)
    panel(fig,.03,.98,'a','Replacement costs and tied layers');panel(fig,.57,.98,'b','Task recovery at $K=19$')
    rail=fig.add_axes([.065,.10,.30,.07]);rail.set_xlim(-.5,27.5);rail.set_ylim(0,1);rail.axis('off')
    for i in range(28):
        c=GROUPS[0] if 16<=i<=18 else GROUPS[1] if 19<=i<=26 else '#CBD3DB'
        rail.add_patch(Rectangle((i-.48,.08),.96,.8,facecolor=c,edgecolor='white',lw=.3))
    fig.text(.065,.025,r'17 private layers + shared groups of 3 and 8',fontsize=7.8)
    fig.text(.33,.74,r'$m=3$: 16--18',color=GROUPS[0],fontsize=8)
    fig.text(.33,.64,r'$m=8$: 19--26',color='#A88100',fontsize=8)
    fig.text(.99,.025,'Structural grouping; single-run scores',ha='right',fontsize=7.8)
    export(fig,out,'structural-C',{'encoding':'Heatmap, logical-layer bank strip and policy comparison',
                                  'assignment':RESULTS['assignment']['rows'],'groups':[[16,17,18],list(range(19,27))],
                                  'matrix_colors_and_scale_unchanged':True,'theoretical_bound_measured':False})

def shot_legend(fig,x=.985,y=.97):
    handles=[Line2D([],[],marker='o',mfc='white',mec=INK,color='none',ms=4.5,label='0-shot'),
             Line2D([],[],marker='D',mfc=INK,mec=INK,color='none',ms=4,label='5-shot')]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(x,y),ncol=2,frameon=False,handletextpad=.3,columnspacing=.8,borderaxespad=0)

def geometry_a(out):
    fig=plt.figure(figsize=(W,1.85))
    for j,key in enumerate(['basis','metric']):
        rr=RESULTS[key]['rows'];ax=fig.add_axes([.075+j*.50,.23,.405,.61]);x=np.arange(len(rr));colors=[GRAY]*(len(rr)-1)+[FAD]
        for i,row in enumerate(rr):
            ax.bar(i-.15,row[2],width=.27,color='white',edgecolor=colors[i],lw=.85)
            ax.bar(i+.15,row[3],width=.27,color=colors[i],edgecolor=colors[i],lw=.85)
        labs=['Random\nsubspace','Hidden-state\nPCA','Residual-update\nPCA'] if key=='basis' else ['Isotropic','Global','Shrinkage','Layer-\nconditioned']
        ax.set_xticks(x,labs,fontsize=8);ax.set_ylim(0,60);ax.set_yticks([0,20,40,60]);ax.set_ylabel('MMLU accuracy (\\%)',labelpad=2);grid(ax,'y')
        panel(fig,.075+j*.50,.985,chr(97+j),'Projection basis' if j==0 else 'Teacher precision')
    fig.text(.075,.025,'Open bars: 0-shot; solid bars: 5-shot; seed 44, single runs',fontsize=8)
    export(fig,out,'geometry-A',{'encoding':'Zero-baseline grouped bars for categorical basis and precision choices','basis':RESULTS['basis']['rows'],'metric':RESULTS['metric']['rows']})

def geometry_b(out):
    fig=plt.figure(figsize=(W,1.85));shot_legend(fig,.985,.995)
    for j,key in enumerate(['basis','metric']):
        rr=RESULTS[key]['rows'];left=.22+j*.50;ax=fig.add_axes([left,.23,.255,.58]);grid(ax)
        for i,row in enumerate(rr):
            y=3-i;c=FAD if i==len(rr)-1 else ISO if key=='metric' and i==0 else GRAY
            ax.plot([row[2],row[3]],[y,y],color=c,lw=1.0,alpha=.8,zorder=2)
            ax.plot(row[2],y,marker='o',mfc='white',mec=c,mew=1,ms=4.8,zorder=3)
            ax.plot(row[3],y,marker='D',mfc=c,mec=c,ms=4.1,zorder=3)
            if i==len(rr)-1:
                ax.annotate(f'{row[2]:.2f}',(row[2],y),xytext=(-3,7),textcoords='offset points',ha='right',fontsize=7.8,color=FAD)
                ax.annotate(f'{row[3]:.2f}',(row[3],y),xytext=(3,-10),textcoords='offset points',ha='left',fontsize=7.8,color=FAD)
        labs=['Random subspace','Hidden-state PCA','Residual-update PCA'] if key=='basis' else ['Isotropic','Global','Shrinkage','Layer-conditioned']
        ax.set_yticks([3-i for i in range(len(rr))],labs,fontsize=8.3)
        ax.set_ylim(-.9,3.6);ax.set_xlim(39,57);ax.set_xticks([40,45,50,55]);ax.spines['left'].set_visible(False)
        ax.set_xlabel('MMLU accuracy (\\%)',labelpad=2)
        panel(fig,.02+j*.50,.985,chr(97+j),'Projection basis' if j==0 else 'Teacher precision')
    fig.text(.985,.87,'Seed 44; single runs',ha='right',fontsize=7.8)
    export(fig,out,'geometry-B',{'encoding':'Paired-shot categorical dot plots; within-row connectors only','basis':RESULTS['basis']['rows'],'metric':RESULTS['metric']['rows']})

def geometry_c(out):
    fig=plt.figure(figsize=(W,1.85))
    for j,key in enumerate(['basis','metric']):
        ax=fig.add_axes([.09+j*.50,.23,.37,.61]);grid(ax,'both');rr=RESULTS[key]['rows']
        for i,row in enumerate(rr):
            c=FAD if i==len(rr)-1 else ISO if key=='metric' and i==0 else GRAY
            ax.plot(row[2],row[3],marker=['o','s','D','^'][i%4],color=c,ms=5)
            label=(['Random','Hidden PCA','Update PCA'] if key=='basis' else ['Isotropic','Global','Shrinkage','Layer-cond.'])[i]
            delta=[(4,3),(4,-10),(-4,6)] if key=='basis' else [(4,-10),(-30,-11),(-35,6),(-4,7)]
            ax.annotate(label,(row[2],row[3]),xytext=delta[i],textcoords='offset points',ha='right' if i==len(rr)-1 else 'left',fontsize=8,color=c)
        ax.set_xlim(39,55);ax.set_ylim(44,56);ax.set_xticks([40,45,50,55]);ax.set_yticks([45,50,55])
        ax.set_xlabel('MMLU zero-shot (\\%)',labelpad=2);ax.set_ylabel('MMLU five-shot (\\%)',labelpad=2)
        panel(fig,.09+j*.50,.985,chr(97+j),'Projection basis' if j==0 else 'Teacher precision')
    fig.text(.985,.025,'Unconnected categorical settings; seed 44, single runs',ha='right',fontsize=8)
    export(fig,out,'geometry-C',{'encoding':'Direct-labeled quantitative 0/5-shot planes; no categorical trajectories','basis':RESULTS['basis']['rows'],'metric':RESULTS['metric']['rows']})

def comparison_sheet(out,prefix):
    paths=[out/f'{prefix}-{c}-print.png' for c in 'ABC'];images=[Image.open(p).convert('RGB') for p in paths]
    width=max(i.width for i in images);height=sum(i.height+34 for i in images)
    sheet=Image.new('RGB',(width+24,height+12),'white');draw=ImageDraw.Draw(sheet);y=8
    for c,im in zip('ABC',images):draw.text((12,y),f'Candidate {c} | publication width 6.55in at 96dpi',fill='black');y+=25;sheet.paste(im,(12,y));y+=im.height+9
    sheet.save(out/f'{prefix}-comparison.png')

def appendix_diagnostics(out):
    source=json.loads((DATA/'diagnostic_graphic_manifest.json').read_text(encoding='utf8'))
    fig=plt.figure(figsize=(W,2.10))
    titles=[r'Standardized error $\downarrow$',r'Update cosine $\uparrow$',r'Norm ratio $\rightarrow 1$']
    for j,item in enumerate(source):
        left=.075+j*.33;ax=fig.add_axes([left,.25,.245,.59]);grid(ax,'y')
        heights=np.asarray(item['bar_heights_normalized']);assert len(heights)==6 and np.all((heights>=0)&(heights<=1))
        ax.bar(np.arange(6),heights,color=COLORS,width=.60,zorder=3)
        ax.set_ylim(0,1);ax.set_xticks(range(6),['CE','KL','Hidden','Ambient','Isotropic','FAD'],rotation=38,ha='right',fontsize=7.7)
        ax.set_yticks([t['position'] for t in item['ticks']],[t['label'] for t in item['ticks']]);ax.tick_params(axis='y',length=2.5)
        if 'reference_position' in item:ax.axhline(item['reference_position'],color=INK,ls=(0,(3,2)),lw=.7,zorder=2)
        panel(fig,left,.98,chr(97+j),titles[j])
    fig.text(.075,.025,'Original six-objective diagnostic geometry; single-run comparisons',fontsize=8)
    export(fig,out,'diagnostics_full',{'encoding':'Aligned six-objective bars with original plot-coordinate heights/ticks',
                                     'original_graphic_geometry':source,'raw_metric_values_inferred':False})

def appendix_transport(out):
    fig=plt.figure(figsize=(W,1.70));rows=RESULTS['transport']['rows'];cs=[COLORS[2],COLORS[3],FAD]
    for j,(col,title,lim,ticks) in enumerate([(3,r'Standardized error $\downarrow$',(0,25),[0,10,20]),
                                           (4,r'Update cosine $\uparrow$',(.40,.65),[.4,.5,.6]),
                                           (5,r'Norm ratio $\rightarrow1$',(0,1.1),[0,.5,1.0])]):
        left=.20+j*.27;ax=fig.add_axes([left,.23,.22,.57]);grid(ax)
        for i,row in enumerate(rows):
            ax.plot(row[col],2-i,marker=['^','v','o'][i],color=cs[i],ms=5,zorder=3)
            label=f'{row[col]:.2f}' if j==0 else f'{row[col]:.3f}'
            ax.annotate(label,(row[col],2-i),xytext=(4,5),textcoords='offset points',fontsize=8,color=cs[i])
        if j==2:ax.axvline(1,color=INK,ls=(0,(3,2)),lw=.75)
        ax.set_xlim(*lim);ax.set_xticks(ticks);ax.set_ylim(-.6,2.6)
        ax.set_yticks([2,1,0],['Hidden-state MSE','Ambient update MSE','FAD'] if j==0 else []);ax.spines['left'].set_visible(False)
        panel(fig,left,.98,chr(97+j),title)
    fig.text(.99,.025,'Exact tabulated diagnostics; seed 44, single runs',ha='right',fontsize=8)
    export(fig,out,'transport',{'encoding':'Exact three-objective diagnostic dot plots','values':rows})

def appendix_nested(out):
    fig=plt.figure(figsize=(W,2.15));d=RESULTS['nested'];x=np.asarray(d['reported_reduction'])
    for j,(values,title,ylabel) in enumerate([(d['fad_loss_approx'],'Projected recovery distortion','Observed FAD loss'),
                                             (d['commonsense_approx'],'Task performance','Commonsense accuracy (\\%)')]):
        left=.085+j*.50;ax=fig.add_axes([left,.25,.375,.57]);grid(ax,'y')
        ax.plot(x,values,'o-',color=FAD,lw=1.25,ms=4.6)
        ax.set_xticks(x,[rf'{a:.2f}\%\n$K={k}$' for a,k in zip(x,d['K'])],fontsize=8)
        # Matplotlib treats a real newline independently of TeX.
        ax.set_xticklabels([f'{a:.2f}'+r'\%'+'\n'+rf'$K={k}$' for a,k in zip(x,d['K'])])
        ax.set_ylabel(ylabel,labelpad=2);ax.set_xlim(x[0]-1.5,x[-1]+1.5)
        lo,hi=min(values),max(values);pad=(hi-lo)*.30;ax.set_ylim(lo-pad*.6,hi+pad)
        ax.set_yticks([.10,.125,.15,.175] if j==0 else [83,84,85,86])
        for xx,yy in zip(x,values):ax.annotate(f'{yy:.3f}' if j==0 else f'{yy:.2f}',(xx,yy),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
        panel(fig,left,.98,chr(97+j),title)
    fig.text(.99,.025,'Fixed-geometry nested partitions; approximate source-plot values',ha='right',fontsize=8)
    export(fig,out,'nested',{'encoding':'Ordered nested-budget small multiples; source-plot precision retained','values':d})

def appendix_scales(out):
    source=json.loads((DATA/'scale_graphic_manifest.json').read_text(encoding='utf8'))
    for item in source:
        name=item['asset'];fig=plt.figure(figsize=(W,2.45));ax=fig.add_axes([.075,.19,.81,.69])
        field=np.asarray(Image.open(FIG/(name+'_field.png')).convert('RGB'))
        bar=np.asarray(Image.open(FIG/(name+'_colorbar.png')).convert('RGB'))
        assert hashlib.sha256(field.tobytes()).hexdigest()==item['field_rgb_sha256']
        assert hashlib.sha256(bar.tobytes()).hexdigest()==item['colorbar_rgb_sha256']
        ax.imshow(field,extent=(-.5,255.5,27.5,-.5),aspect='auto',interpolation='nearest')
        ax.set_xticks([0,50,100,150,200,250]);ax.set_yticks([0,5,10,15,20,25]);ax.set_xlabel('Subspace coordinate',labelpad=2);ax.set_ylabel('Teacher layer',labelpad=2)
        ax.spines[['top','right']].set_visible(True)
        cb=fig.add_axes([.915,.19,.018,.69]);cb.imshow(bar,extent=(0,1,1,0),aspect='auto',interpolation='nearest')
        cb.set_xticks([]);cb.set_yticks(item['tick_positions'],[str(v) for v in item['tick_labels']]);cb.yaxis.tick_right();cb.tick_params(length=2);cb.spines[:].set_visible(False)
        title=r'Layer-coordinate scale: $\log_{10}D^{(\ell)}$' if name=='scale_log' else r'Teacher standardization weights: $D^{-1/2}$'
        fig.text(.075,.98,title,va='top',fontsize=9.4)
        fig.text(.99,.025,'Original coordinate ordering and color scale',ha='right',fontsize=8)
        export(fig,out,name,{'encoding':'Preserved original color fields with vector academic axes','source':item,'original_pixel_values_unchanged':True})

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT.parent/'revision/figure_design/candidates')
    parser.add_argument('--mode',choices=['candidates','final','appendix','all'],default='candidates');args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.mode in ['candidates','all']:
        for function in [objectives_a,objectives_b,objectives_c,structural_a,structural_b,structural_c,geometry_a,geometry_b,geometry_c]:function(args.output)
        for name in ['objectives','structural','geometry']:comparison_sheet(args.output,name)
    if args.mode in ['final','all']:
        for function in [objectives_b,structural_c,geometry_b]:function(args.output)
        for name,letter in [('objectives','B'),('structural','C'),('geometry','B')]:
            for suffix in ['.pdf','.png']:shutil.copyfile(args.output/(name+'-'+letter+suffix),FIG/(name+suffix))
    if args.mode in ['appendix','all']:
        for function in [appendix_diagnostics,appendix_transport,appendix_nested,appendix_scales]:function(FIG)
    print('Rendered publication figures from unchanged numerical or explicitly preserved graphical evidence; no model execution.')

if __name__=='__main__':main()
