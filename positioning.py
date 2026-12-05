"""WGS84 multi-epoch weighted Doppler solver. No POD or truth inputs/imports."""
import numpy as np
from scipy.optimize import least_squares
from common import C,FC,HEIGHT,LON_BOUNDS,LAT_BOUNDS,point

LOW=np.array([LON_BOUNDS[0],LAT_BOUNDS[0],-6000.])
HIGH=np.array([LON_BOUNDS[1],LAT_BOUNDS[1],6000.])

def point_jac(lon,lat,height=HEIGHT):
    l,p=np.deg2rad([lon,lat]);s,c=np.sin(p),np.cos(p);sl,cl=np.sin(l),np.cos(l)
    e2=(1/298.257223563)*(2-1/298.257223563)
    n=6378137/np.sqrt(1-e2*s*s);dn=n*e2*s*c/(1-e2*s*s)
    position=point(lon,lat,height)
    jac=np.array([[-(n+height)*c*sl,(dn*c-(n+height)*s)*cl],
                  [(n+height)*c*cl,(dn*c-(n+height)*s)*sl],
                  [0,(1-e2)*dn*s+(n*(1-e2)+height)*c]])*np.pi/180
    return position,jac

def predict(x,p,v):
    receiver,j=point_jac(x[0],x[1]);delta=p-receiver
    r=np.linalg.norm(delta,axis=1);dv=np.sum(delta*v,axis=1);rate=dv/r
    gradient=-v/r[:,None]+dv[:,None]*delta/r[:,None]**3
    model=-FC/C*rate+x[2]
    jac=np.column_stack((-FC/C*gradient@j,np.ones(len(p))))
    return model,jac

def grid_candidates(y,var,p,v):
    weights=1/var;total=weights.sum();best=[]
    for lon in np.arange(LOW[0],HIGH[0]+.01,.25):
        for lat in np.arange(LOW[1],HIGH[1]+.01,.25):
            model,_=predict([lon,lat,0],p,v)
            bias=np.clip(np.sum(weights*(y-model))/total,-6000,6000)
            cost=float(np.sum(weights*(y-model-bias)**2))
            best.append((cost,np.array([lon,lat,bias])))
    return [x for _,x in sorted(best,key=lambda item:item[0])[:5]]

def solve(y,var,p,v,previous=None,regrid=False):
    y,var,p,v=map(np.asarray,(y,var,p,v));sigma=np.sqrt(var)
    starts=[] if previous is None else [previous]
    if regrid or previous is None:starts+=grid_candidates(y,var,p,v)
    solutions=[]
    for x in starts:
        result=least_squares(lambda a:(predict(a,p,v)[0]-y)/sigma,
                             np.clip(x,LOW+1e-9,HIGH-1e-9),
                             jac=lambda a:predict(a,p,v)[1]/sigma[:,None],bounds=(LOW,HIGH),
                             method='trf',x_scale=[1,1,1000],max_nfev=500,
                             ftol=1e-10,xtol=1e-10,gtol=1e-10)
        if result.success and np.isfinite(result.x).all():solutions.append(result)
    if not solutions:return None,dict(status='solver_failed')
    best=min(solutions,key=lambda a:a.cost)
    scaled=best.jac*np.array([1,1,1000])[None,:]
    singular=np.linalg.svd(scaled,compute_uv=False)
    cond=float(singular[0]/max(singular[-1],1e-300))
    boundary=bool(np.any(np.minimum(best.x-LOW,HIGH-best.x)<1e-5))
    return best.x,dict(status='ok',cost=float(2*best.cost),condition_number=cond,
                       ill_conditioned=cond>1e8,boundary_hit=boundary,nfev=best.nfev,
                       optimality=float(best.optimality),candidate_count=len(starts))
