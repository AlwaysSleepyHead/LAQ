# Archived functions, extracted without numerical edits for parity testing.
import numpy as np

def bf16(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)

BLOCK=32

def moments(x,v,k):
    # State and expanded row scales have [capture,head,value,key] layout.
    sv=np.repeat(v,BLOCK,axis=-1)
    step=sv*k[:,None,:]
    z=x/step
    clamped=np.clip(z,-8,7)
    low=np.floor(clamped)
    p=(np.ceil((clamped-low).astype(np.float64)*2**24)/2**24).astype(np.float32)
    high=np.minimum(low+1,7)
    a=bf16(low*sv*k[:,None,:])
    b=bf16(high*sv*k[:,None,:])
    gap=b-a
    return a+p*gap-x,p*(1-p)*gap**2,z,step

def stable_columns(x,v,k,docs):
    _,_,z,step=moments(x,v,k)
    clip=(x-np.clip(z,-8,7)*step)**2
    percentages=[]
    recurrence=[]
    for doc in np.unique(docs):
        inds=docs==doc
        percentages.append(clip[inds].sum(axis=(0,2),dtype=np.float64)/np.maximum(
            (x[inds]**2).sum(axis=(0,2,3),dtype=np.float64)[:,None],1e-30))
        recurrence.append(np.any(clip[inds]>0,axis=2).mean(axis=0))
    return np.min(percentages,axis=0),np.stack(percentages),np.stack(recurrence)

def folded(v,k,a,b):return (v*np.exp(a)[:,None,:]).astype('float32'),(k*np.exp(b)).astype('float32')

def per_sample(data,v,k):
    x=data['x'];mu,var,_,_=moments(x,v,k)
    if data.get('state_objective',False):
        err=(mu*mu+var).sum((-2,-1),dtype='float64');energy=(x*x).sum((-2,-1),dtype='float64')
    else:
        u=data['u'];err=((mu@u)**2).sum((-2,-1),dtype='float64')+(var*(u*u).sum(-1)[:,:,None,:]).sum((-2,-1),dtype='float64')
        energy=((x@u)**2).sum((-2,-1),dtype='float64')
    return err/np.maximum(energy,np.maximum(np.median(energy,axis=0)*1e-6,1e-30)[None])

def document_losses(data,loss,eta=.5):
    values=[]
    for doc in np.unique(data['doc']):
        # Balance early/middle/late before balancing documents.
        mask=data['doc']==doc;branches=[]
        for branch in np.unique(data['branch'][mask]):
            stages=[]
            for stage in np.unique(data['stage'][mask]):
                take=mask & (data['branch']==branch) & (data['stage']==stage)
                if take.any():stages.append(loss[take].mean(0))
            branches.append((branch,np.mean(stages,axis=0)))
        if len(branches)==2:values.append((1-eta)*branches[0][1]+eta*branches[1][1])
        else:values.append(branches[0][1])
    return np.stack(values)

def objective(data,v,k,a,b,risk,eta=.5):
    vv,kk=folded(v,k,a,b);docs=document_losses(data,per_sample(data,vv,kk),eta)
    loss=docs.mean(0)
    if risk=='document_cvar':loss+=.5*np.sort(docs,axis=0)[-max(1,int(np.ceil(.5*len(docs)))):].mean(0)
    # This is the effective log-step penalty, gauge invariant.
    shift=a[:,:,None]+b.reshape(32,4,32)
    return loss+.01*(shift*shift).mean((1,2))

def fit(data,v,k,risk='mean',eta=.5):
    a=np.zeros((32,4),'float32');b=np.zeros((32,128),'float32')
    priority,_,freq=stable_columns(data['x'],v,k,data['doc'])
    eligible=(priority>0)&(freq.min(0)>=.25)
    if risk=='document_cvar':
        stable=np.ones_like(eligible)
        for doc in np.unique(data['doc']):
            count=np.zeros_like(priority,dtype=int)
            for stage in np.unique(data['stage'][data['doc']==doc]):
                take=(data['doc']==doc)&(data['stage']==stage)
                rank,_,_=stable_columns(data['x'][take],v,k,data['doc'][take]);count+=rank>0
            stable &= count>=2
        eligible &= stable
    ranks=np.argsort(-np.where(eligible,priority,-np.inf),axis=1,kind='stable')[:,:8];heads=np.arange(32)
    def attempt(aa,bb):
        nonlocal a,b
        shift=aa[:,:,None]+bb.reshape(32,4,32)
        valid=np.max(np.abs(shift),axis=(1,2))<=np.log(1.5)+1e-7
        good=valid&(objective(data,v,k,aa,bb,risk,eta)<objective(data,v,k,a,b,risk,eta)-1e-12)
        a=np.where(good[:,None],aa,a).astype('float32');b=np.where(good[:,None],bb,b).astype('float32')
    for step in (np.log(1.1),np.log(1.05)):
        for g in range(4):
            for sign in (1,-1):
                aa=a.copy();aa[:,g]+=sign*step;attempt(aa,b)
        for rank in range(8):
            cols=ranks[:,rank];active=eligible[heads,cols]
            for sign in (1,-1):
                bb=b.copy();bb[heads,cols]+=active*sign*step
                bb=bb.reshape(32,4,32);bb-=bb.mean(-1,keepdims=True);attempt(a,bb.reshape(32,128).astype('float32'))
    return folded(v,k,a,b),dict(a=a.tolist(),b=b.tolist(),eligible_columns=int(eligible.sum()))

def score(data,scales):
    loss=per_sample(data,*scales);docs=document_losses(data,loss)
    out=dict(mean=float(docs.mean()),documents={str(d):float(docs[i].mean()) for i,d in enumerate(np.unique(data['doc']))})
    late=data['stage']=='late'
    out['late']=float(loss[late].mean()) if late.any() else out['mean']
    m,var,z,step=moments(data['x'],*scales);energy=(data['x']**2).sum(dtype='float64')
    out.update(state_nmse=float((m*m+var).sum(dtype='float64')/max(energy,1e-30)),sr_variance=float(var.sum(dtype='float64')/max(energy,1e-30)),clipping=float(((data['x']-np.clip(z,-8,7)*step)**2).sum(dtype='float64')/max(energy,1e-30)))
    return out
