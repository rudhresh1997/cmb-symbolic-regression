import argparse
from pathlib import Path
import json, hashlib, zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser = argparse.ArgumentParser(
    description="Verify independent-evaluation results and generate figures."
)
parser.add_argument("input_dir", type=Path)
parser.add_argument("output_dir", type=Path)
args = parser.parse_args()
B = args.input_dir.resolve()
O = args.output_dir.resolve()
O.mkdir(parents=True, exist_ok=True)
def read(p): return json.loads((B/p).read_text())
def load(p): return np.load(B/p,allow_pickle=False)
def close(a,b): np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-14)
s=read('evaluation_specification.json'); p=load('prediction_stage/predictions.npz'); r=load('reference_stage/reference_spectra.npz'); j=load('joint_SR_stage/joint_SR_reconstruction.npz'); d=load('diagnostic_stage/diagnostic_reconstructions.npz')
y=p['truth']; ref=r['spectra']; gen=j['regenerated']; ell=r['ell']; names=s['parameter_order']; widths=np.subtract(s['upper_bounds'],s['lower_bounds'])
assert np.array_equal(y,r['parameters']) and np.array_equal(y,np.load(B/'evaluation_parameters.npy'))
assert np.array_equal(r['X'],ref.reshape(200,3000)) and np.array_equal(ell,np.arange(2,1002))
assert np.array_equal(j['predicted_parameters'],p['SR']) and np.array_equal(j['truth_parameters'],y)
assert j['success'].all() and d['success'].all()
metrics=[]
for row in read('prediction_stage/parameter_metrics.json'):
 f=row['model']; col=names.index(row['parameter']); v=p[f][:,col]; e=v-y[:,col]
 vals={'R2':1-np.sum(e*e)/np.sum((y[:,col]-y[:,col].mean())**2),'MAE':np.mean(abs(e)),'RMSE':np.linalg.norm(e)/np.sqrt(200),'maximum_absolute_error':np.max(abs(e))}
 for k,vv in vals.items(): close(vv,row[k])
 assert row['n_nonfinite']==int((~np.isfinite(v)).sum())
 for tag,bound,mask in [('below',s['lower_bounds'][col],v<s['lower_bounds'][col]),('above',s['upper_bounds'][col],v>s['upper_bounds'][col])]:
  assert row[f'n_{tag}_training_range']==int(mask.sum())
  close(row[f'max_{tag}_range_distance'],max(abs(v[mask]-bound),default=0))
 metrics.append({**row,**{k:float(v) for k,v in vals.items()}})
den=np.stack([ref[:,0],np.sqrt(ref[:,0]*ref[:,2]),ref[:,2]],axis=1)
res=(gen-ref)/den;close(res,j['normalized_residuals'])
score=np.linalg.norm((p['SR']-y)/widths,axis=1)/np.sqrt(5); order=np.lexsort((np.arange(200),score));sel=order[s['representative_cases']['sorted_positions_zero_based']]
assert np.array_equal(sel,p['selected_case_ids']);close(score,p['SR_joint_parameter_scores'])
for i in range(200):
 assert np.array_equal(np.load(B/f'reference_stage/case_{i:03d}.npy'),ref[i])
 assert np.array_equal(np.load(B/f'joint_SR_stage/case_{i:03d}.npy'),gen[i])
 assert np.array_equal(read(f'joint_SR_stage/case_{i:03d}.input.json')['parameters'],p['SR'][i])
tasks=read('diagnostic_stage/tasks.json'); diagnostics=[]
assert len(tasks)==42
for i,t in enumerate(tasks):
 c=t['case_id']; expected=p[t['model']][c].copy() if t['kind']=='joint' else y[c].copy()
 if t['kind']=='conditional':
  k=names.index(t['replaced_parameter']);expected[k]=p['SR'][c,k]
 assert np.array_equal(expected,t['parameters']) and np.array_equal(expected,d['parameters'][i])
 assert d['case_ids'][i]==c
 assert np.array_equal(np.load(B/f'diagnostic_stage/task_{i:02d}.npy'),d['regenerated'][i])
 dr=(d['regenerated'][i]-ref[c])/den[c];close(dr,d['normalized_residuals'][i])
 diagnostics.append({'case':c,'kind':t['kind'],'model':t['model'],'parameter':t.get('replaced_parameter'), 'RMS':np.sqrt(np.mean(dr**2,axis=1)).tolist()})
summary={};worst={}
for k,ch in enumerate(['TT','TE','EE']):
 rms=np.sqrt(np.mean(res[:,k]**2,axis=1));mx=np.max(abs(res[:,k]),axis=1)
 summary[ch]={}
 for label,arr in [('RMS',rms),('maximum_absolute',mx)]:
  summary[ch][label]=dict(zip(['median','p90','p95','maximum'],map(float,[*np.quantile(arr,[.5,.9,.95]),arr.max()])))
  for q,v in summary[ch][label].items():close(v,read('joint_SR_stage/joint_report.json')['summary'][ch][label][q])
 c,l=np.unravel_index(np.argmax(abs(res[:,k])),res[:,k].shape)
 worst[ch]={'case_id':int(c),'ell':int(ell[l]),'signed_normalized_residual':float(res[c,k,l]),'reference_Cl':float(ref[c,k,l]),'regenerated_Cl':float(gen[c,k,l]),'truth':y[c].tolist(),'SR_prediction':p['SR'][c].tolist(),'is_preselected':bool(c in sel)}
report={'status':'PASS','scope':'Independent arithmetic and internal provenance checks of supplied arrays; no new solver calls or native model inference.','parameter_metrics':metrics,'spectrum_summary':summary,'worst_pointwise_cases':worst,'selected_cases':sel.tolist(),'diagnostics':diagnostics}
(O/'verification_results.json').write_text(json.dumps(report,indent=2))
print(json.dumps(worst,indent=2))
plt.rcParams.update({'font.size':10,'axes.labelsize':11,'savefig.bbox':'tight','pdf.fonttype':42})
colors=['#0072B2','#D55E00','#009E73']; factor=ell*(ell+1)/(2*np.pi)
# Frozen six cases: spectrum and signed residual, three channels.
fig,axes=plt.subplots(6,3,figsize=(12,15),sharex=True)
for row,c in enumerate(sel):
 for k,ch in enumerate(['TT','TE','EE']):
  ax=axes[row,k];ax.plot(ell,100*res[c,k],color=colors[k],lw=1);ax.axhline(0,color='0.5',lw=.5)
  ax.set_title(f'Case {c}: {ch}',fontsize=10);ax.set_ylabel('Normalized residual (%)');ax.grid(alpha=.2)
for ax in axes[-1]:ax.set_xlabel(r'Multipole $\ell$')
fig.suptitle('Joint symbolic reconstruction: six cases selected by frozen parameter-error ranks',y=1.002)
fig.tight_layout();fig.savefig(O/'01_frozen_case_residuals.pdf');fig.savefig(O/'01_frozen_case_residuals.png',dpi=120);plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(12,6.4))
for k,ch in enumerate(['TT','TE','EE']):
 for f,color in [('SR','#0072B2'),('RandomForest','#D55E00'),('MLP','#009E73')]:
  c=109
  spectrum=gen[c,k] if f=='SR' else d['regenerated'][next(i for i,t in enumerate(tasks) if t['case_id']==c and t['kind']=='joint' and t['model']==f),k]
  axes[0,k].plot(ell,factor*spectrum,label=f,color=color,lw=1,ls={'SR':'-','RandomForest':'--','MLP':':'}[f])
  axes[1,k].plot(ell,100*(spectrum-ref[c,k])/den[c,k],color=color,lw=1)
 axes[0,k].plot(ell,factor*ref[c,k],color='black',lw=.8,label='Reference',ls='-.');axes[0,k].set_title(ch)
 axes[0,k].set_ylabel(r'$D_\ell\ (\mu K^2)$');axes[1,k].set_ylabel('Normalized residual (%)');axes[1,k].set_xlabel(r'Multipole $\ell$');axes[1,k].axhline(0,color='0.5',lw=.5)
axes[0,0].legend(fontsize=8);fig.suptitle('Case 109: frozen median-rank example, joint predictions');fig.tight_layout();fig.savefig(O/'02_representative_spectra.pdf');fig.savefig(O/'02_representative_spectra.png',dpi=140);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.5))
for k,ch in enumerate(['TT','TE','EE']):
 vals=np.sort(np.sqrt(np.mean(res[:,k]**2,axis=1))*100);ax.step(vals,np.arange(1,201)/200,where='post',label=ch,color=colors[k])
ax.set(xlabel='Per-case RMS normalized residual (%)',ylabel='Fraction of 200 cosmologies');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(O/'03_population_RMS_distribution.pdf');fig.savefig(O/'03_population_RMS_distribution.png',dpi=140);plt.close(fig)
c=worst['EE']['case_id'];fig,ax=plt.subplots(2,1,figsize=(8,6),sharex=True)
ax[0].plot(ell,factor*ref[c,2],label='Reference',color='black');ax[0].plot(ell,factor*gen[c,2],label='Joint SR',ls='--',color=colors[0]);ax[0].set_ylabel(r'$D_\ell^{EE}\ (\mu K^2)$');ax[0].legend()
ax[1].set_xscale('log');ax[1].plot(ell,100*res[c,2],color=colors[0]);ax[1].axhline(0,color='0.5',lw=.5);ax[1].set(xlabel=r'Multipole $\ell$',ylabel='EE residual (%)');fig.suptitle(f'Case {c}: largest pointwise EE residual (post-evaluation diagnostic)');fig.tight_layout();fig.savefig(O/'04_worst_EE_diagnostic.pdf');fig.savefig(O/'04_worst_EE_diagnostic.png',dpi=140);plt.close(fig)
print('All arithmetic checks passed; figures written.')
