"""Cuts public/models/spots/onnx/model.onnx into the five parts in public/models/spots-parts/onnx (see spotAiInParts in outlineWorker.ts).
Run from the repo folder: python3 tools/cut-spots-model.py. Needs the onnx package. Node names are those of that very file."""
import onnx,numpy as np
from onnx import helper,numpy_helper,TensorProto as T,shape_inference
from onnx.utils import Extractor
P=56; F=4   # spots and pictures at once in "start" and "match"; "blend" stays at 28 spots x 32 pictures
import os,tempfile
SOURCE='public/models/spots/onnx/model.onnx'; OUT='public/models/spots-parts/onnx/'; os.makedirs(OUT,exist_ok=True)
whole=shape_inference.infer_shapes(onnx.load(SOURCE))
def half(ins,outs):
    """One group of 8 pictures or 28 spots: the whole file repeats the same steps for four of them"""
    x=Extractor(whole).extract_model(list(ins),list(outs)); ren=ins|outs
    for n in x.graph.node: n.input[:]=[ren.get(i,i) for i in n.input]; n.output[:]=[ren.get(i,i) for i in n.output]
    for v in list(x.graph.input)+list(x.graph.output): v.name=ren.get(v.name,v.name)
    del x.graph.value_info[:]
    return shape_inference.infer_shapes(x)
loo=half({'/Split_output_0':'pictures'},{'/Div_output_0':'low','/Div_1_output_0':'mid','/Div_2_output_0':'high'})
fol=half({'/Concat_output_0':'low','/Concat_1_output_0':'mid','/Concat_2_output_0':'high','/Split_1_output_0':'spots'},{'/Add_53_output_0':'places','/Gather_67_output_0':'hidden','/Gather_68_output_0':'unsure'})
def fix(a):
    a=a.copy()
    if a.dtype!=np.int64 or a.ndim!=1: return a
    l=a.tolist()
    if l[:2]==[28,32]: l[:2]=[P,F]
    elif l[:2]==[32,28]: l[:2]=[F,P]
    elif l[:1]==[896]: l[0]=P*F
    elif l in ([32,256,1024],[32,128,4096]): l[0]=F
    elif len(l)==4 and l[0]==8 and l[1] in (64,128,256): l[0]=F
    return np.array(l,np.int64)
def cut(m,ins,outs,path,half_in=(),half_out=(),patch=True,dims=None):
    x=Extractor(m).extract_model([i for i,_ in ins],[o for o,_ in outs]); g=x.graph
    del g.value_info[:]
    ren=dict(ins)|dict(outs)
    for n in g.node: n.input[:]=[ren.get(i,i) for i in n.input]; n.output[:]=[ren.get(i,i) for i in n.output]
    if patch:
        for i in g.initializer:
            a=numpy_helper.to_array(i); b=fix(a)
            if a.dtype==np.int64 and a.ndim==1 and a.tolist()!=b.tolist(): print('  shape',a.tolist(),'->',b.tolist()); i.CopyFrom(numpy_helper.from_array(b,i.name))
    for v in list(g.input)+list(g.output):
        v.name=ren.get(v.name,v.name); d=v.type.tensor_type.shape.dim
        if dims:
            for k,s in enumerate(dims[v.name]): d[k].dim_value=s
    for name in half_in:
        for n in g.node: n.input[:]=[name+'_f' if i==name else i for i in n.input]
        g.node.insert(0,helper.make_node('Cast',[name],[name+'_f'],to=T.FLOAT)); [v for v in g.input if v.name==name][0].type.tensor_type.elem_type=T.FLOAT16
    for name in half_out:
        for n in g.node: n.output[:]=[name+'_f' if i==name else i for i in n.output]; n.input[:]=[name+'_f' if i==name else i for i in n.input]
        g.node.append(helper.make_node('Cast',[name+'_f'],[name],to=T.FLOAT16)); [v for v in g.output if v.name==name][0].type.tensor_type.elem_type=T.FLOAT16
    x=shape_inference.infer_shapes(x,strict_mode=True); del x.graph.value_info[:]; onnx.save(x,path); import os; print(path,os.path.getsize(path)//1000,'KB',len(g.node))
L={'low':[256,32,32],'mid':[128,64,64],'high':[64,128,128]}
at=lambda n:{k:[n]+v for k,v in L.items()}
cut(loo,[('pictures','pictures')],[(k,k) for k in L],OUT+'look.onnx',half_out=L,dims={'pictures':[F,3,256,256]}|at(F))
O=lambda s:'/%s_output_0'%s
cut(fol,[(O('Gather_4'),'low'),(O('Gather_14'),'mid'),(O('Gather_24'),'high'),(O('Slice'),'spots')],[(O('Add_7'),'near_low'),(O('Add_15'),'near_mid'),(O('Add_23'),'near_high')],OUT+'query.onnx',half_in=L,dims=at(1)|{'spots':[P,2],'near_low':[P,49,256],'near_mid':[P,49,128],'near_high':[P,49,64]})
cut(fol,[('low','low'),('mid','mid'),(O('Add_7'),'near_low'),(O('Add_15'),'near_mid')],[(O('Concat_17'),'places'),(O('Reshape_11'),'seen')],OUT+'start.onnx',half_in=['low','mid'],dims={k:at(F)[k] for k in('low','mid')}|{'near_low':[P,49,256],'near_mid':[P,49,128],'places':[F,P,2],'seen':[F,P,2]})
cut(fol,[('low','low'),('mid','mid'),('high','high'),(O('Add_7'),'near_low'),(O('Add_15'),'near_mid'),(O('Add_23'),'near_high'),(O('Add_27'),'places')],[(O('Reshape_15'),'a'),(O('Reshape_19'),'b'),(O('Reshape_23'),'c')],OUT+'match.onnx',half_in=L,dims=at(F)|{'near_low':[P,49,256],'near_mid':[P,49,128],'near_high':[P,49,64],'places':[P,F,2],'a':[P,F,256],'b':[P,F,256],'c':[P,F,256]})
cut(fol,[(O('Add_27'),'places'),(O('Slice_4'),'hidden'),(O('Slice_5'),'unsure'),(O('Reshape_15'),'a'),(O('Reshape_19'),'b'),(O('Reshape_23'),'c')],[('/mix/output_proj/Add_output_0','change')],OUT+'blend.onnx',patch=False)

# "blend" takes any number of pictures at once, so that two moments can be compared in a shorter run
m=onnx.load(OUT+'blend.onnx'); g=m.graph; A={i.name:numpy_helper.to_array(i) for i in g.initializer}
for i in g.initializer:
    a=A[i.name]
    if a.dtype==np.int64 and a.ndim==1:
        l=a.tolist()
        if l[:2]==[28,32]: l[1]=-1
        elif l[:1]==[896]: l[0]=-1
        if l!=a.tolist(): i.CopyFrom(numpy_helper.from_array(np.array(l,np.int64),i.name))
# How much each picture listens to each other one only depends on how far apart they are, so a shorter run takes a corner of it
bias=[n for n,v in A.items() if v.shape==(4,32,32)]; assert len(bias)==3
g.initializer.extend([numpy_helper.from_array(np.array(v,np.int64),n) for n,v in (('_zero',[0,0]),('_ax',[1,2]))])
pre=[helper.make_node('Shape',['places'],['_t'],start=1,end=2),helper.make_node('Concat',['_t','_t'],['_tt'],axis=0)]+[helper.make_node('Slice',[b,'_zero','_tt','_ax'],[b+'_cut']) for b in bias]
for n in g.node: n.input[:]=[x+'_cut' if x in bias else x for x in n.input]
for k,n in enumerate(pre): g.node.insert(k,n)
for v in list(g.input)+list(g.output): v.type.tensor_type.shape.dim[1].dim_param='T'
onnx.save(m,OUT+'blend.onnx')
