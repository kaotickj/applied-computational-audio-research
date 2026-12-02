import hashlib,json,zipfile,traceback,sys,os
from pathlib import Path
import numpy as np
from inert_parser import parse,array_from_storage,Storage,Tensor,storage_descriptor,Symbol
OUT=Path.cwd();A=Path(os.environ['GNB_3A_EVIDENCE'])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def expected(rnn,head):
 d={'cnn_layers.0.weight':(32,1,3,3),'cnn_layers.0.bias':(32,),'fully_connected.weight':(rnn,2048),'fully_connected.bias':(rnn,),'classifier.0.weight':(head,2*rnn),'classifier.0.bias':(head,)}
 for s in ('cnn1','cnn2'):
  d[f'rescnn_layers.0.{s}.weight']=(32,32,3,3);d[f'rescnn_layers.0.{s}.bias']=(32,)
 for s in ('layer_norm1','layer_norm2'):
  for t in ('weight','bias'):d[f'rescnn_layers.0.{s}.layer_norm.{t}']=(128,)
 stem='bilstm_layers' if head==1 else 'bilstm'
 for layer in range(3):
  for suffix in ('','_reverse'):
   for typ in ('weight_ih','weight_hh','bias_ih','bias_hh'):
    if typ=='weight_ih':shape=(4*rnn,rnn if layer==0 else 2*rnn)
    elif typ=='weight_hh':shape=(4*rnn,rnn)
    else:shape=(4*rnn,)
    d[f'{stem}.{layer}.BiLSTM.{typ}_l0{suffix}']=shape
 assert len(d)==38
 return d
def main():
 idx=json.loads((A/'private-asset-index.json').read_text());assert sha(A/'private-asset-index.json')=='368b06f1f205ae56e82d51fa83650502cd7ec882e92edd6ae0ee009eb3acdec1'
 source=A/'private-upstream-source/model.py';assert sha(source)=='592dc532a3e26bad9aa3bec699b78dd0da54072f185478a16b496ecf85352e79'
 code=source.read_text();assert 'class AcousticModel(nn.Module):' in code and 'class BoundaryDetection(nn.Module):' in code and 'nn.Linear(n_feats * 64, rnn_dim)' in code and 'nn.Linear(rnn_dim * 2, target_dim)' in code
 tests=[]
 for descriptor in [('storage',Symbol('torch FloatStorage'),'9'*21,'cpu',10),('storage',Symbol('torch FloatStorage'),'12345678901234','cuda:bad',10),('storage',Symbol('torch FloatStorage'),'12345678901234','cpu',100000001)]:
  try:storage_descriptor(descriptor);tests.append(False)
  except RuntimeError:tests.append(True)
 assert all(tests)
 inventory=[];folder=OUT/'private-extracted-models';folder.mkdir(exist_ok=True)
 for name,rnn,head in [('checkpoint_Baseline',256,41),('checkpoint_MTL',256,1927),('checkpoint_BDR',32,1)]:
  item=idx[name];path=Path(item['path']);assert sha(path)==item['sha256']
  with zipfile.ZipFile(path) as z:
   names=z.namelist();assert len(names)==95 and len(set(names))==95 and all(not z.getinfo(n).flag_bits&1 for n in names)
   key=next(n for n in names if n.endswith('/data.pkl'));prefix=key[:-len('data.pkl')];assert prefix+'byteorder' not in names
   # Exploratory format inference: all pinned storage values are finite and bounded only as little-endian.
   little=[0,0,0];big=[0,0,0]
   for member in names:
    if not member.startswith(prefix+'data/'):continue
    raw=z.read(member);assert len(raw)%4==0
    for endian,totals in [('<',little),('>',big)]:
     values=np.frombuffer(raw,dtype=endian+'f4');finite=np.isfinite(values);totals[0]+=values.size;totals[1]+=int(finite.sum());totals[2]+=int((finite&(np.abs(values)<100)).sum())
   assert little[0]>0 and little[0]==little[1]==little[2] and big[1]<big[0] and big[2]<big[0]//2+big[0]//10
   byteorder='little'
   metadata=z.read(key);root,count=parse(metadata);assert set(root)=={'model_state_dict','optimizer_state_dict','state'}
   state=root['model_state_dict'];want=expected(rnn,head);assert set(state)==set(want)
   arrays={};tensor_info=[]
   for k,descriptor in state.items():
    assert isinstance(descriptor,Tensor) and tuple(descriptor.shape)==want[k]
    storage=descriptor.storage;assert storage.kind=='torch FloatStorage' and storage.location==('cuda:0' if name=='checkpoint_BDR' else 'cpu')
    member=prefix+'data/'+storage.key;assert member in names
    raw=z.read(member);arr=array_from_storage(descriptor,raw,byteorder);assert arr.shape==want[k] and arr.dtype==np.float32 and np.isfinite(arr).all()
    arrays[k]=arr;tensor_info.append({'name':k,'shape':list(arr.shape),'sha256':hashlib.sha256(arr.tobytes()).hexdigest()})
   output=folder/(name+'.npz');np.savez_compressed(output,**arrays)
   with np.load(output,allow_pickle=False) as reread:
    assert set(reread.files)==set(arrays)
    for k,a in arrays.items():assert np.array_equal(reread[k],a)
   inventory.append({'checkpoint':name,'source_sha256':item['sha256'],'metadata_sha256':hashlib.sha256(metadata).hexdigest(),'opcodes':count,'recorded_storage_location':('cuda:0' if name=='checkpoint_BDR' else 'cpu'),'tensor_count':len(arrays),'tensor_elements':sum(a.size for a in arrays.values()),'private_artifact_sha256':sha(output),'private_tensors':tensor_info})
  save('private-tensor-inventory.json',inventory)
 assert len(inventory)==3
 save('results.json',{'experiment':'GNB-SING-19F-3B','revision':3,'complete':True,'inert_extraction':True,'byteorder_inferred_from_all_storage_values':True,'arbitrary_pickle_execution':False,'model_loaded':False,'new_inference':False,'weights_publication':False,'checkpoints':[{'name':x['checkpoint'],'source_sha256':x['source_sha256'],'tensor_count':x['tensor_count'],'tensor_elements':x['tensor_elements'],'private_artifact_sha256':x['private_artifact_sha256']} for x in inventory],'private_inventory_sha256':sha('private-tensor-inventory.json'),'limitations':['Source-derived static shapes and finite roundtrip do not establish executable model parity, output clocks, rights or singing-domain accuracy.','Only observed serialized subset and pinned checkpoints qualified.'],'ai_assistance':'ChatGPT'});save('status.json',{'scientific_status':'executed'})
if __name__=='__main__':
 try:main()
 except BaseException:
  save('status.json',{'scientific_status':'failed'});(OUT/'private-error.log').write_text(traceback.format_exc());raise
