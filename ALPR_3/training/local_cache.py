from features import *
def local_cut():
    # Оставляем только исходные узлы с 0 по 10 включительно.
    src=P.parent/'models'/'english_g2.onnx'
    m=onnx.load(str(src));g=m.graph
    assert g.node[17].op_type=='Relu' and g.node[18].op_type=='Transpose'
    del g.value_info[:]
    g.input[0].type.tensor_type.shape.dim[2].dim_value=48
    g.input[0].type.tensor_type.shape.dim[3].dim_value=192
    del g.node[11:]
    used={k for node in g.node for k in node.input}
    for t in list(g.initializer):
        if t.name not in used: g.initializer.remove(t)
    del g.output[:]
    g.node.append(helper.make_node('MaxPool',[g.node[-1].output[0]],['local'],kernel_shape=[2,1],strides=[2,1]))
    g.output.append(helper.make_tensor_value_info('local',TensorProto.FLOAT,['N',128,3,48]))
    onnx.checker.check_model(m)
    onnx.save(m,str(P/'local.onnx'))
def swap(im,label,rng):
    # Перестановка полосок с буквами одной и той же таблички.
    span=20
    a,b=19,106 if rng.random()<.5 else 126
    ix=4 if b==106 else 5
    m=im.copy()
    m[:,a:a+span]=im[:,b:b+span]
    m[:,b:b+span]=im[:,a:a+span]
    l=list(label)
    l[0],l[ix]=l[ix],l[0]
    return m,''.join(l)
def generate():
    cv2.setNumThreads(1)
    local_cut()
    opt=ort.SessionOptions();opt.intra_op_num_threads=6
    ss=ort.InferenceSession(str(P/'local.onnx'),opt,providers=['CPUExecutionProvider'])
    z=np.load(P/'train.npz');x=z['x'];y=z['labels']
    start=time.monotonic()
    rng=np.random.default_rng(413)
    for job in range(3):
        labels=[]
        n=11000 if job else 12000
        out=np.lib.format.open_memmap(P/f'local{job}.npy',mode='w+',dtype='float16',shape=(n,48,384))
        for j in range(0,n,32):
            a=[]
            for im,l in zip(x[j:min(n,j+32)],y[j:min(n,j+32)]):
                if job==2 and rng.random()<.6:im,l=swap(im,l,rng)
                if job>0:im=distort(im,rng)
                if job==2 and rng.random()<.6:
                    im=cv2.GaussianBlur(im,(5,5),rng.uniform(.5,1.5))
                a.append(norm(im))
                labels.append(l)
            f=ss.run(None,{'input':np.stack(a)[:,None]})[0]
            out[j:j+len(a)]=f.transpose(0,3,2,1).reshape(len(a),48,384)
        out.flush()
        np.save(P/f'local_labels{job}.npy',np.array(labels))
        print(job,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':generate()
