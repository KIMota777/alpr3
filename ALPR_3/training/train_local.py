from train import *
class LocalHead(nn.Module):
    def __init__(self):
        super().__init__()
        centers=[6,11,16,21,26,31,37,40,43]
        ind=torch.tensor(centers)[:,None]+torch.arange(-6,7)
        self.register_buffer('roi',ind.clamp(0,47).flatten())
        self.inp=nn.Sequential(nn.BatchNorm1d(384),nn.Linear(384,96,bias=False),nn.BatchNorm1d(96),nn.SiLU(),nn.Dropout(.12))
        self.mix=nn.Sequential(nn.Linear(96*3,80,bias=False),nn.BatchNorm1d(80),nn.SiLU(),nn.Dropout(.12))
        self.hidden=nn.Sequential(nn.Linear(1040,208,bias=False),nn.BatchNorm1d(208),nn.SiLU(),nn.Dropout(.25))
        self.out=nn.Linear(208,len(ABC))
        self.register_buffer('mask',PlateHead().mask)
    def forward(self,x):
        z=self.inp(x.reshape(-1,384)).reshape(-1,48,96)
        z=torch.cat((torch.cat((z[:,:1],z[:,:-1]),1),z,torch.cat((z[:,1:],z[:,-1:]),1)),dim=-1)
        z=self.mix(z.reshape(-1,288)).reshape(-1,48,80)
        z=z.index_select(1,self.roi).reshape(-1,1040)
        return self.out(self.hidden(z)).reshape(-1,9,len(ABC))+self.mask
def main():
    torch.set_num_threads(6)
    torch.manual_seed(427)
    z=[torch.from_numpy(np.load(P/f'local{j}.npy')) for j in range(3)]
    y=[encode(np.load(P/f'local_labels{j}.npy')) for j in range(3)]
    xval=z[0][11000:].float();yval=y[0][11000:]
    x=torch.cat([k[:11000] for k in z])
    y=torch.cat([k[:11000] for k in y])
    del z
    net=LocalHead()
    loss_fn=nn.CrossEntropyLoss()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.012,fused=True)
    bs=256
    epochs=17
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.003,epochs=epochs,steps_per_epoch=(len(y)+bs-1)//bs,pct_start=.1)
    best=-1
    t=time.monotonic()
    for epoch in range(epochs):
        net.train()
        running=0.
        for ix in torch.randperm(len(y)).split(bs):
            logits=net(x[ix].float())
            loss=loss_fn(logits.flatten(0,1),y[ix].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step();schedule.step()
            running+=loss.item()
        net.eval()
        with torch.no_grad():
            pred=net(xval);info=score(pred,yval)
            print(epoch+1,round(time.monotonic()-t,1),round(running,2),info,flush=True)
            if info[0]>best:
                best=info[0]
                torch.save(net.state_dict(),P/'bestlocal.pt')
    net.load_state_dict(torch.load(P/'bestlocal.pt',map_location='cpu',weights_only=True))
    export_local(net)
def export_local(net):
    net.eval()
    torch.onnx.export(net,torch.randn(3,48,384),str(P/'local_head.onnx'),opset_version=14,input_names=['features'],output_names=['logits'],dynamic_axes={'features':{0:'N'},'logits':{0:'N'}})
if __name__=='__main__':main()
