"""NumPy logistic image classifier."""
from pathlib import Path
import numpy as np
import h5py, json
BASE=Path(__file__).resolve().parent

def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-500,500)))

def fit(x,y,iterations=2000,learning_rate=0.005):
    weights=np.zeros((x.shape[0],1));bias=0.;costs=[]
    for i in range(iterations):
        scores=weights.T@x+bias;prob=sigmoid(scores)
        if i%100==0:costs.append(float(np.mean(np.logaddexp(0,scores)-y*scores)))
        error=prob-y
        weights-=learning_rate*(x@error.T/x.shape[1]);bias-=learning_rate*float(error.mean())
    return weights,bias,costs

def main():
    arrays=[]
    for split in ['train','test']:
        with h5py.File(BASE/f'datasets/{split}_catvnoncat.h5','r') as f:
            x=f[f'{split}_set_x'][:];y=f[f'{split}_set_y'][:].reshape(1,-1)
            arrays.append((x.reshape(len(x),-1).T.astype(np.float64)/255,y))
    (train_x,train_y),(test_x,test_y)=arrays
    w,b,costs=fit(train_x,train_y)
    pred=(sigmoid(w.T@test_x+b)>0.5).astype(int)
    metrics={'model':'logistic regression with sigmoid and binary cross-entropy, implemented in NumPy',
             'train_samples':train_x.shape[1],'test_samples':test_x.shape[1],
             'iterations':2000,'learning_rate':0.005,'seed':'zero initialisation; deterministic full-batch gradient descent',
             'train_accuracy':float(((sigmoid(w.T@train_x+b)>0.5)==train_y).mean()),
             'test_accuracy':float((pred==test_y).mean()),'test_majority_baseline':float(max(test_y.mean(),1-test_y.mean())),
             'limitations':'Small educational split, no external validation; not a general-purpose image recogniser.'}
    out=BASE/'outputs';out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    np.savez_compressed(out/'model.npz',weights=w,bias=b)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(np.arange(len(costs))*100,costs,color='#0e766e')
    ax.set(xlabel='Iteration',ylabel='Binary cross-entropy',title='NumPy classifier · training loss');fig.tight_layout()
    fig.savefig(out/'learning_curve.png',dpi=150);plt.close(fig);print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()
